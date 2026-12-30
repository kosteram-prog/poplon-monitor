"""Codzienna aktualizacja obszarów terenu: nowe sceny Sentinel-1 -> mapy -> prognoza -> alerty.

Dla każdego policzonego obszaru (status "done"):
  1. katalog CDSE od dnia po ostatniej scenie do wczoraj, ta sama orbita względna i kierunek co archiwum,
  2. pobranie nowych scen, flagi mrozu/śniegu, dopisanie do catalog.json,
  3. gdy przybyła użyteczna scena: ponowne analyse() (referencje z całego archiwum, mapa ostatniej sceny; gleba,
     NMT i drogi z dysku),
  4. zawsze: mapy na 10 dni (daily.build) z nową prognozą pogody,
  5. alert, gdy odsetek NO-GO terenu otwartego dla którejś kategorii wzrośnie o ALERT_RISE_PP punktów
     procentowych względem poprzedniej aktualizacji (dziś albo w najbliższych ALERT_DAYS dniach) albo gdy w
     prognozie pojawią się roztopy. Alerty trafiają do meta.json obszaru (ostatnie MAX_ALERTS) i, gdy ustawione są
     OPERATOR_EMAIL i SMTP_*, mailem do operatora.
Uruchamiane z scheduler.py (codziennie) albo ręcznie: POST /api/teren/obszary/{id}/aktualizuj.
"""
from __future__ import annotations

import html
import json
import logging
import os
import threading
from datetime import date, datetime, timedelta

import numpy as np

log = logging.getLogger("trafficability.update")

ALERT_RISE_PP = 20
ALERT_DAYS = 3
MAX_ALERTS = 20
_lock = threading.Lock()


def _enc(a):
    from trafficability import s1_archive as s1
    return np.where(np.isfinite(a), np.round((a + s1.DB_OFFSET) * s1.DB_SCALE), 0).astype(np.uint16)


def new_scenes(area_id: str, today: date | None = None, token=None, catalog_fn=None, fetch_fn=None, flags_fn=None) -> list:
    """Pobiera sceny nowsze niż ostatnia w catalog.json; zwraca dopisane wpisy katalogu."""
    from trafficability import area, s1_archive as s1
    m = area.load(area_id)
    d = area._dir(area_id)
    today = today or date.today()
    cp = os.path.join(d, "catalog.json")
    with open(cp, encoding="utf-8") as fh:
        cat = json.load(fh)
    last = max(date.fromisoformat(c["datetime"][:10]) for c in cat)
    t0, t1 = last + timedelta(days=1), today - timedelta(days=1)
    if t0 > t1:
        return []
    token = token or area._token()
    found = (catalog_fn or s1.catalog)(m["bbox_wgs"], t0.isoformat(), t1.isoformat(), token)
    if catalog_fn is None:                           # dodatkowe orbity: nowe sceny z tego samego katalogu
        try:
            from trafficability import orbits
            orbits.sync(area_id, token, found, budget_s=300)
        except Exception as e:
            log.warning("obszar %s: dodatkowe orbity: %s", area_id, e)
    orbit = m.get("relative_orbit")
    state = cat[-1].get("orbit_state")
    chosen = [s for s in found if (orbit is None or s["relative_orbit"] == orbit)
              and (state is None or s["orbit_state"] == state)]
    if not chosen:
        return []
    lat, lon = m["center"]
    flags = (flags_fn or s1.scene_flags)(lat, lon, [s["datetime"] for s in chosen])
    sd = os.path.join(d, "scenes")
    added = []
    for s, f in zip(chosen, flags):
        out = os.path.join(sd, f"{s['datetime'].date().isoformat()}.npz")
        if not os.path.exists(out):
            try:
                vv, vh, mask = (fetch_fn or s1.fetch_scene)(m["bbox"], m["epsg"], s["datetime"], s["orbit_state"], token)
                tmp = out[:-4] + ".part.npz"          # przez plik tymczasowy: przerwanie nie zostawi uszkodzonej sceny
                np.savez_compressed(tmp, vv=_enc(vv), vh=_enc(vh), mask=mask)
                os.replace(tmp, out)
            except Exception as e:
                log.warning("obszar %s scena %s: %s", area_id, s["datetime"], e)
                continue
        added.append({"datetime": s["datetime"].isoformat(), "orbit_state": s["orbit_state"], **f})
    if added:
        known = {c["datetime"][:10] for c in cat}
        cat += [a for a in added if a["datetime"][:10] not in known]
        cat.sort(key=lambda c: c["datetime"])
        with open(cp, "w", encoding="utf-8") as fh:
            json.dump(cat, fh)
        area.update(area_id, n_scenes=len(cat))
    return added


def compare(prev: dict | None, new: dict) -> list:
    """Alerty z porównania dwóch przeliczeń map dziennych."""
    from trafficability import mobility
    out = []
    if not new or not new.get("days"):
        return out
    old = {x["date"]: x for x in (prev or {}).get("days", [])}
    for x in new["days"][: ALERT_DAYS + 1]:
        o = old.get(x["date"])                   # ten sam dzień w poprzednim przeliczeniu (wtedy jako prognoza)
        for cat in mobility.CATEGORIES:
            now = (x["stats"].get(cat) or {}).get("NO-GO")
            before = ((o or {}).get("stats", {}).get(cat) or {}).get("NO-GO") if o else None
            if now is not None and before is not None and now - before >= ALERT_RISE_PP:
                out.append({"dzien": x["date"], "pojazd": cat, "typ": "wzrost_nogo", "przed": before, "teraz": now})
        if x.get("frost") == "roztopy" and (not o or o.get("frost") != "roztopy"):
            out.append({"dzien": x["date"], "typ": "roztopy"})
    return out


def _email(area_name: str, alerts: list) -> bool:
    import smtplib
    from email.mime.text import MIMEText
    from trafficability import mobility
    to, user = os.environ.get("OPERATOR_EMAIL"), os.environ.get("SMTP_USER")
    if not to or not user or not alerts:
        return False
    rows = []
    for a in alerts:
        if a["typ"] == "roztopy":
            rows.append(f"<li>{html.escape(a['dzien'])}: roztopy — rozmarznięty wierzch na zmarzlinie</li>")
        else:
            lab = mobility.CATEGORIES[a["pojazd"]]["label"]
            rows.append(f"<li>{html.escape(a['dzien'])}: {html.escape(lab)} — NO-GO {a['przed']}% → {a['teraz']}% terenu otwartego</li>")
    url = os.environ.get("APP_BASE_URL", "")
    body = (f"<html><body style='font-family:Arial,sans-serif'><h3>Teren: {html.escape(area_name)}</h3><ul>{''.join(rows)}</ul>"
            + (f"<p><a href='{html.escape(url)}/teren'>Otwórz mapy</a></p>" if url else "") + "</body></html>")
    msg = MIMEText(body, "html", "utf-8")
    msg["Subject"] = f"[Teren] {area_name}: zmiana przejezdności"
    msg["From"], msg["To"] = user, to
    try:
        with smtplib.SMTP(os.environ.get("SMTP_HOST", "smtp.gmail.com"), int(os.environ.get("SMTP_PORT", 587))) as s:
            s.ehlo(); s.starttls(); s.login(user, os.environ.get("SMTP_PASSWORD", ""))
            s.sendmail(user, to, msg.as_string())
        return True
    except Exception as e:
        log.error("mail alertu terenu: %s", e)
        return False


def precompute(area_id: str, meta: dict) -> list:
    """Strefy, wjazd i ryzyko na dziś dla wszystkich pojazdów liczone w nocnym przebiegu, a nie przy pierwszym
    otwarciu mapy (ryzyko ok. 6 s, wjazd ok. 11 s na pojazd)."""
    from trafficability import access, mobility, risk, zones
    days = [d["date"] for d in meta.get("days", []) if not d.get("is_forecast")] or [d["date"] for d in meta.get("days", [])]
    if not days:
        return []
    day, done = days[0], []
    for cat in mobility.CATEGORIES:
        for nm, fn in (("strefy", lambda: zones.build(area_id, day, cat)), ("wjazd", lambda: access.reachable(area_id, day, cat)),
                       ("ryzyko", lambda: risk.prob_map(area_id, day, cat))):
            try:
                fn()
                done.append(f"{nm}:{cat}")
            except Exception as e:
                log.warning("obszar %s: %s %s: %s", area_id, nm, cat, e)
    return done


def update_area(area_id: str, today: date | None = None, **kw) -> dict:
    """Jedna aktualizacja obszaru. Zwraca podsumowanie (nowe sceny, czy przeliczono, alerty)."""
    from trafficability import area, daily
    m = area.load(area_id)
    if not m or m.get("status") != "done":
        return {"pominiety": True}
    res = {"obszar": area_id, "nowe_sceny": 0, "przeliczono_archiwum": False, "alerty": []}
    try:
        added = new_scenes(area_id, today, **kw)
        res["nowe_sceny"] = len(added)
        if any(a.get("usable") for a in added):
            with open(os.path.join(area._dir(area_id), "catalog.json"), encoding="utf-8") as fh:
                cat = json.load(fh)
            summary = area.analyse(area_id, cat, today)
            area.update(area_id, summary=summary)
            res["przeliczono_archiwum"] = True
    except Exception as e:
        log.warning("obszar %s: nowe sceny niedostępne: %s", area_id, e)
        res["blad_scen"] = str(e)[:200]
    try:                                             # woda gruntowa: doliczenie dni (pełne przeliczenie raz w tygodniu
        from trafficability import groundwater       # albo po nowych scenach), dopisuje też stan rzeki z IMGW
        groundwater.update(area_id, today=today) if today else groundwater.update(area_id)
    except Exception as e:
        log.warning("obszar %s: woda gruntowa: %s", area_id, e)
    prev = daily.load_meta(area_id)
    try:
        meta = daily.build(area_id, today=today) if today else daily.build(area_id)
    except Exception as e:
        log.warning("obszar %s: mapy dzienne: %s", area_id, e)
        res["blad_map"] = str(e)[:200]
        meta = None
    alerts = compare(prev, meta) if meta else []
    if meta:
        res["przeliczone_z_gory"] = precompute(area_id, meta)
    if meta:
        try:                                         # monitor barier: nowe luki, osłabienia, zmarzlina, wysychanie
            from trafficability import barriers
            alerts += barriers.alerts_new(area_id)
        except Exception as e:
            log.warning("obszar %s: bariery: %s", area_id, e)
    stamp = datetime.now().isoformat(timespec="seconds")
    for a in alerts:
        a["utworzono"] = stamp
    m = area.load(area_id)
    hist = (alerts + (m.get("alerty") or []))[:MAX_ALERTS]
    area.update(area_id, alerty=hist, ostatnia_aktualizacja={"czas": stamp, **{k: v for k, v in res.items() if k != "alerty"}})
    res["alerty"] = alerts
    if alerts:
        res["mail"] = _email(m.get("name", area_id), alerts)
    return res


def update_all(today: date | None = None) -> list:
    """Wszystkie policzone obszary po kolei (zadanie harmonogramu)."""
    from trafficability import area
    if not _lock.acquire(blocking=False):
        log.info("aktualizacja terenu już trwa")
        return []
    try:
        out = []
        try:
            area.resume_groups()                     # kafle przerwane restartem: dalej po kolei w tle
        except Exception:
            log.exception("wznawianie kafli")
        for a in area.list_areas():
            if a.get("status") == "done" and a["id"] not in area._running:
                try:
                    out.append(update_area(a["id"], today))
                except Exception as e:
                    log.exception("aktualizacja obszaru %s", a["id"])
                    out.append({"obszar": a["id"], "blad": str(e)[:200]})
        return out
    finally:
        _lock.release()


def start_one(area_id: str) -> bool:
    """Ręczna aktualizacja w tle (API)."""
    from trafficability import area
    if area_id in area._running:
        return False

    def go():
        try:
            update_area(area_id)
        finally:
            area._running.pop(area_id, None)
    t = threading.Thread(target=go, daemon=True, name=f"teren-akt-{area_id}")
    area._running[area_id] = t
    t.start()
    return True
