"""Pomiary w terenie (penetrometr, próbne przejazdy) i kalibracja nośności map obszaru.

Pomiar to punkt GPS z dniem i jednym z rodzajów:
  penetrometr  odczyt stożka (CI) w warstwie 0-15 cm; kPa, MPa albo psi; kilka odczytów -> średnia
  przejazd     kategoria pojazdu i wynik: "przejechal" (GO), "z_trudem" (CAUTION), "zakopal" (NO-GO);
               opcjonalnie głębokość koleiny
  las          oględziny drzewostanu do sprawdzenia reguł roślinności (vegetation.VEG_RULE): wysokość drzew,
               pierśnica, odstęp między pniami i ocena, czy przejedzie ciężki gąsienicowy; nie wchodzi do kalibracji
               nośności, zapisujemy obok, co mówiła mapa (klasa, wysokość koron, źródło)
Przy zapisie liczymy, co mapa przewidywała w tym miejscu i dniu: mapa dzienna (dzienne/rci_<dzień>.npy), a gdy jej
nie ma, scena radaru do ±3 dni z archiwum obszaru. Wszystko w <obszar>/pomiary.json, zdjęcia w pomiary_zdjecia/.

Kalibracja szuka jednego mnożnika nośności s (RCI_mapy * s), bo to najsłabiej znana część łańcucha
(tekstura z kompleksu, przeliczenie wilgotności, regresje WES):
  z penetrometru  s = exp(mediana(ln(CI_pomiar * RI / RCI_mapy))), RI = wskaźnik przerobienia (domyślnie 0,85),
  z przejazdów    s minimalizujący liczbę źle przewidzianych statusów (siatka 0,3-3,0; przy remisie bliżej 1).
Propozycja pojawia się od MIN_PROPOSAL pomiarów; mnożnik zapisany w meta.json obszaru ("kalibracja") działa we
wszystkich mapach, trasach i prognozie. Penetrometr ma pierwszeństwo, bo mierzy nośność wprost.
"""
from __future__ import annotations

import json
import math
import os
import threading
import uuid
from datetime import date, datetime

import numpy as np

KINDS = ("penetrometr", "przejazd", "las", "dukt")
FOREST_VERDICTS = ("ciezki_przejedzie", "ciezki_z_trudem", "nieprzejezdny")
TRACK_VERDICTS = ("droga_gruntowa", "przesieka_terenowym", "zarosniety", "brak_duktu")
TRACK_SURFACES = ("grunt", "szuter", "trawa", "bloto", "piasek")
OUTCOMES = {"przejechal": 0, "z_trudem": 1, "zakopal": 2}
UNITS_TO_PSI = {"kPa": 1 / 6.895, "MPa": 1000 / 6.895, "psi": 1.0}
REMOLDING_INDEX = 0.85
SCENE_WINDOW_D = 3
MIN_PROPOSAL = 10
MIN_EACH = 3
SCALE_GRID = np.round(np.exp(np.linspace(np.log(0.3), np.log(3.0), 47)), 3)
PHOTO_MAX_B = 8 * 1024 * 1024
_lock = threading.Lock()


def _path(area_id: str) -> str:
    from trafficability import area
    return os.path.join(area._dir(area_id), "pomiary.json")


def load(area_id: str) -> list:
    p = _path(area_id)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def _save(area_id: str, rows: list):
    p = _path(area_id)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


# ------------------------------------------------------------------------------------------------ przewidywanie
def _rc(m: dict, shape, lat: float, lon: float):
    from pyproj import Transformer
    x, y = Transformer.from_crs(4326, m["epsg"], always_xy=True).transform(lon, lat)
    x0, y0, x1, y1 = m["bbox"]
    h, w = shape
    r, c = int((y1 - y) / (y1 - y0) * h), int((x - x0) / (x1 - x0) * w)
    return (r, c) if 0 <= r < h and 0 <= c < w else None


def _props_at(d: str, shape, rc):
    from trafficability import daily, mobility
    with open(os.path.join(d, "soil.json"), encoding="utf-8") as fh:
        grid = daily._soil_grid(d, shape, json.load(fh))
    r, c = rc
    return mobility.soil_props(float(grid["sand_pct"][r, c]), float(grid["clay_pct"][r, c]), float(grid["om_pct"][r, c]))


def raw_rci_at(area_id: str, day: date, lat: float, lon: float) -> dict | None:
    """Nośność mapy BEZ kalibracji w punkcie i dniu: {rci, zrodlo, dzien_mapy, las} albo None."""
    from trafficability import area, daily, mobility, s1_archive as s1
    from trafficability import params as prm
    m = area.load(area_id)
    d = area._dir(area_id)
    forest = np.load(os.path.join(d, "forest.npy"))
    rc = _rc(m, forest.shape, lat, lon)
    if rc is None:
        return None
    scale = calibration_scale(area_id)
    try:
        p = os.path.join(daily.locate(area_id, day.isoformat())[0], f"rci_{day.isoformat()}.npy")
    except FileNotFoundError:
        p = ""
    if p and os.path.exists(p):
        v = float(np.load(p, mmap_mode="r")[rc]) / scale           # mapy dzienne są już skalibrowane
        return {"rci": v, "zrodlo": "mapa dzienna", "dzien_mapy": day.isoformat(), "las": bool(forest[rc])}
    cp = os.path.join(d, "catalog.json")
    if os.path.exists(cp):
        with open(cp, encoding="utf-8") as fh:
            cat = json.load(fh)
    else:                                         # brak katalogu: każda pobrana scena traktowana jako użyteczna
        sd = os.path.join(d, "scenes")
        cat = [{"datetime": f[:10] + "T00:00:00", "usable": True} for f in sorted(os.listdir(sd))] if os.path.isdir(sd) else []
    best = None
    for sc in cat:
        t = date.fromisoformat(sc["datetime"][:10])
        dd = abs((t - day).days)
        if sc.get("usable") and dd <= SCENE_WINDOW_D and os.path.exists(os.path.join(d, "scenes", f"{t}.npz")):
            if best is None or dd < best[0]:
                best = (dd, t)
    if best is None or forest[rc]:
        return None
    t = best[1]
    mi_map = s1.scene_mi(d, t)
    mi = mi_map[rc]
    mi_mean = float(np.nanmean(mi_map[~forest])) if np.isfinite(mi_map[~forest]).any() else 0.0
    with open(os.path.join(d, "fit.json"), encoding="utf-8") as fh:
        fit = json.load(fh)
    a0 = __import__("trafficability.area", fromlist=["x"]).load_a0(fit)
    tlo, bg_w = area.load_background(d)
    rwc = float(area.radar_rwc(mi, t.month, a0, fit["a1"], mi_mean=mi_mean))
    rwc += float(np.asarray(area.background_offset(tlo, bg_w, t.month))[rc]) if tlo else 0.0
    props = _props_at(d, forest.shape, rc)
    th = mobility.theta_from_rwc(rwc, props, prm.BUCKET["transient_k"].value)
    v = float(mobility.rci(th, props))
    return {"rci": v if math.isfinite(v) else None, "zrodlo": f"scena radaru {t.isoformat()}",
            "dzien_mapy": t.isoformat(), "las": False}


def _status(rci: float, category: str, scale: float = 1.0) -> int:
    from trafficability import mobility
    return int(mobility.classify(np.array([rci * scale]), category)[0])


# ------------------------------------------------------------------------------------------------ zapis
def add(area_id: str, rec: dict, photo: bytes | None = None, photo_ext: str | None = None) -> dict:
    """Waliduje i zapisuje pomiar razem z przewidywaniem mapy w tym miejscu i dniu."""
    from trafficability import area, mobility
    m = area.load(area_id)
    if m is None:
        raise ValueError("nie ma takiego obszaru")
    kind = rec.get("rodzaj")
    if kind not in KINDS:
        raise ValueError("rodzaj: penetrometr, przejazd, las albo dukt")
    lat, lon = float(rec["lat"]), float(rec["lon"])
    lo, la, hi, ha = m["bbox_wgs"]
    if not (la <= lat <= ha and lo <= lon <= hi):
        raise ValueError("punkt poza obszarem")
    day = date.fromisoformat(str(rec.get("dzien") or date.today().isoformat())[:10])
    if day > date.today():
        raise ValueError("dzień pomiaru z przyszłości")
    out = {"id": uuid.uuid4().hex[:10], "utworzono": datetime.now().isoformat(timespec="seconds"), "rodzaj": kind,
           "dzien": day.isoformat(), "lat": round(lat, 6), "lon": round(lon, 6),
           "uwagi": str(rec.get("uwagi") or "")[:500], "woda_na_powierzchni": bool(rec.get("woda_na_powierzchni")),
           "zamarzniete": bool(rec.get("zamarzniete"))}
    if kind == "penetrometr":
        unit = rec.get("jednostka", "kPa")
        if unit not in UNITS_TO_PSI:
            raise ValueError("jednostka: kPa, MPa albo psi")
        vals = rec.get("odczyty")
        vals = [float(x) for x in (vals if isinstance(vals, list) else str(vals).replace(";", " ").replace(",", ".").split())]
        if not vals or any(v <= 0 for v in vals):
            raise ValueError("podaj co najmniej jeden dodatni odczyt penetrometru")
        out.update({"jednostka": unit, "odczyty": vals, "ci_psi": round(float(np.mean(vals)) * UNITS_TO_PSI[unit], 1),
                    "glebokosc_cm": str(rec.get("glebokosc_cm") or "0-15")[:10]})
    elif kind == "las":
        if rec.get("ocena") not in FOREST_VERDICTS:
            raise ValueError("ocena: ciezki_przejedzie, ciezki_z_trudem albo nieprzejezdny")

        def num(k, lo, hi):
            v = rec.get(k)
            if v in (None, ""):
                return None
            v = float(str(v).replace(",", "."))
            if not lo <= v <= hi:
                raise ValueError(f"{k}: poza zakresem {lo}-{hi}")
            return v
        out.update({"ocena": rec["ocena"], "wysokosc_m": num("wysokosc_m", 0, 60), "piersnica_cm": num("piersnica_cm", 0, 200),
                    "odstep_m": num("odstep_m", 0, 50)})
    elif kind == "dukt":
        if rec.get("ocena") not in TRACK_VERDICTS:
            raise ValueError("ocena: " + ", ".join(TRACK_VERDICTS))
        nav = rec.get("nawierzchnia") or None
        if nav is not None and nav not in TRACK_SURFACES:
            raise ValueError("nawierzchnia: " + ", ".join(TRACK_SURFACES))
        sz = rec.get("szerokosc_m")
        sz = None if sz in (None, "") else float(str(sz).replace(",", "."))
        if sz is not None and not 0 <= sz <= 30:
            raise ValueError("szerokosc_m: poza zakresem 0-30")
        out.update({"ocena": rec["ocena"], "nawierzchnia": nav, "szerokosc_m": sz})
    else:
        cat = rec.get("pojazd")
        if cat not in mobility.CATEGORIES:
            raise ValueError("nieznana kategoria pojazdu")
        if rec.get("wynik") not in OUTCOMES:
            raise ValueError("wynik: przejechal, z_trudem albo zakopal")
        out.update({"pojazd": cat, "wynik": rec["wynik"], "przejazdy": max(1, int(rec.get("przejazdy") or 1)),
                    "koleina_cm": float(rec["koleina_cm"]) if rec.get("koleina_cm") not in (None, "") else None})
    pred = raw_rci_at(area_id, day, lat, lon) if kind not in ("las", "dukt") else None
    out["mapa"] = pred
    if kind == "las":
        from trafficability import vegetation
        rc = _rc(m, np.load(os.path.join(area._dir(area_id), "forest.npy")).shape, lat, lon)
        out["mapa_las"] = vegetation.describe(area_id, rc, "gasienicowy_ciezki") if rc is not None else None
    if photo:
        if len(photo) > PHOTO_MAX_B:
            raise ValueError("zdjęcie większe niż 8 MB")
        ext = (photo_ext or "jpg").lower().lstrip(".")
        if ext not in ("jpg", "jpeg", "png", "webp"):
            raise ValueError("zdjęcie: jpg, png albo webp")
        pd = os.path.join(area._dir(area_id), "pomiary_zdjecia")
        os.makedirs(pd, exist_ok=True)
        name = f"{out['id']}.{ext}"
        with open(os.path.join(pd, name), "wb") as fh:
            fh.write(photo)
        out["zdjecie"] = name
    with _lock:
        rows = load(area_id)
        rows.append(out)
        _save(area_id, rows)
    return out


def delete(area_id: str, pid: str) -> bool:
    from trafficability import area
    with _lock:
        rows = load(area_id)
        keep = [r for r in rows if r["id"] != pid]
        if len(keep) == len(rows):
            return False
        gone = next(r for r in rows if r["id"] == pid)
        if gone.get("zdjecie"):
            try:
                os.remove(os.path.join(area._dir(area_id), "pomiary_zdjecia", gone["zdjecie"]))
            except OSError:
                pass
        _save(area_id, keep)
    return True


def refresh_predictions(area_id: str) -> int:
    """Przelicza "mapa" w zapisanych pomiarach (np. po dociągnięciu scen albo przebudowie map)."""
    with _lock:
        rows = load(area_id)
        for r in rows:
            if r.get("rodzaj") in ("las", "dukt"):
                continue
            r["mapa"] = raw_rci_at(area_id, date.fromisoformat(r["dzien"]), r["lat"], r["lon"])
        _save(area_id, rows)
    return len(rows)


# ------------------------------------------------------------------------------------------------ kalibracja
def calibration_scale(area_id_or_meta) -> float:
    from trafficability import area
    m = area.load(area_id_or_meta) if isinstance(area_id_or_meta, str) else area_id_or_meta
    k = (m or {}).get("kalibracja") or {}
    return float(k.get("mnoznik_rci") or 1.0)


def _usable(r) -> bool:
    mp = r.get("mapa") or {}
    return bool(mp.get("rci")) and not mp.get("las") and not r.get("zamarzniete")


def _drive_rows(rows):
    return [r for r in rows if r["rodzaj"] == "przejazd" and _usable(r)]


def _pen_rows(rows):
    """Penetrometr: bez punktów, gdzie mapa jest na górnej granicy RCI (porównanie ilorazem nic by nie znaczyło)."""
    from trafficability import mobility
    return [r for r in rows if r["rodzaj"] == "penetrometr" and _usable(r) and r["mapa"]["rci"] < mobility.RCI_MAX * 0.98]


def drive_agreement(drives: list, scale: float) -> dict:
    """Zgodność statusu mapy (z mnożnikiem) z wynikiem przejazdu."""
    from trafficability import mobility
    if not drives:
        return {"n": 0}
    ok = near = 0
    conf = {}
    for r in drives:
        pred = int(mobility.classify(np.array([r["mapa"]["rci"] * scale]), r["pojazd"], r.get("przejazdy", 1))[0])
        obs = OUTCOMES[r["wynik"]]
        ok += pred == obs
        near += abs(pred - obs) <= 1
        key = f"{['GO', 'CAUTION', 'NO-GO'][obs]}->{['GO', 'CAUTION', 'NO-GO'][pred]}"
        conf[key] = conf.get(key, 0) + 1
    return {"n": len(drives), "zgodne_pct": round(ok / len(drives) * 100), "o_jeden_pct": round(near / len(drives) * 100),
            "obserwacja->mapa": conf}


def pen_agreement(pens: list, scale: float) -> dict:
    if not pens:
        return {"n": 0}
    lr = np.array([math.log(r["ci_psi"] * REMOLDING_INDEX / (r["mapa"]["rci"] * scale)) for r in pens])
    return {"n": len(pens), "mediana_bledu_x": round(float(np.exp(np.median(np.abs(lr)))), 2),
            "w_granicach_x1_5_pct": round(float(np.mean(np.abs(lr) <= math.log(1.5))) * 100),
            "mapa_zawyza_pct": round(float(np.mean(lr < 0)) * 100)}


def scale_from_pen(pens: list):
    if len(pens) < MIN_EACH:
        return None
    lr = np.array([math.log(r["ci_psi"] * REMOLDING_INDEX / r["mapa"]["rci"]) for r in pens])
    rng = np.random.default_rng(0)
    boot = [np.median(rng.choice(lr, lr.size)) for _ in range(500)]
    return {"mnoznik": round(float(np.exp(np.median(lr))), 3),
            "przedzial_80": [round(float(np.exp(np.percentile(boot, 10))), 3), round(float(np.exp(np.percentile(boot, 90))), 3)]}


def scale_from_drives(drives: list):
    if len(drives) < MIN_EACH:
        return None
    from trafficability import mobility
    errs = []
    for s in SCALE_GRID:
        e = sum(int(mobility.classify(np.array([r["mapa"]["rci"] * s]), r["pojazd"], r.get("przejazdy", 1))[0])
                != OUTCOMES[r["wynik"]] for r in drives)
        errs.append(e)
    errs = np.array(errs)
    best = np.flatnonzero(errs == errs.min())
    s = SCALE_GRID[best[np.argmin(np.abs(np.log(SCALE_GRID[best])))]]
    return {"mnoznik": float(s), "zakres_rownie_dobrych": [float(SCALE_GRID[best].min()), float(SCALE_GRID[best].max())],
            "bledy": int(errs.min())}


def proposal(area_id: str) -> dict:
    from trafficability import area
    m = area.load(area_id)
    rows = load(area_id)
    pens, drives = _pen_rows(rows), _drive_rows(rows)
    current = calibration_scale(m)
    sp, sd = scale_from_pen(pens), scale_from_drives(drives)
    chosen, why = None, None
    if sp and len(pens) >= MIN_EACH:
        chosen, why = sp["mnoznik"], "z penetrometru (pomiar nośności wprost)"
    elif sd:
        chosen, why = sd["mnoznik"], "z próbnych przejazdów (najmniej błędnych statusów)"
    n_ok = len(pens) + len(drives)
    out = {"pomiarow": len(rows), "uzytecznych": n_ok, "penetrometr": len(pens), "przejazdy": len(drives),
           "pominiete": len(rows) - n_ok, "obecny_mnoznik": current, "z_penetrometru": sp, "z_przejazdow": sd,
           "proponowany_mnoznik": chosen, "uzasadnienie": why, "gotowe": chosen is not None and n_ok >= MIN_PROPOSAL,
           "minimum": MIN_PROPOSAL, "przed": {"przejazdy": drive_agreement(drives, 1.0), "penetrometr": pen_agreement(pens, 1.0)},
           "uwaga": "Pomiary w lesie, na zmarzniętym gruncie i bez mapy w tym dniu są pomijane; penetrometr także tam, "
                    "gdzie mapa jest na górnej granicy nośności (bardzo sucho). Penetrometr: przyjęty "
                    f"wskaźnik przerobienia RI = {REMOLDING_INDEX}."}
    if chosen:
        out["po"] = {"przejazdy": drive_agreement(drives, chosen), "penetrometr": pen_agreement(pens, chosen)}
    if current != 1.0:
        out["obecnie"] = {"przejazdy": drive_agreement(drives, current), "penetrometr": pen_agreement(pens, current)}
    return out


def apply(area_id: str, scale: float | None) -> dict:
    """Zapisuje mnożnik (None = wyłącz kalibrację) i przebudowuje mapy dzienne."""
    from trafficability import area, daily
    if scale is not None and not (0.2 <= float(scale) <= 5.0):
        raise ValueError("mnożnik poza zakresem 0,2-5")
    k = None if scale is None else {"mnoznik_rci": round(float(scale), 3), "zastosowano": datetime.now().isoformat(timespec="seconds"),
                                    "pomiarow": len(load(area_id))}
    area.update(area_id, kalibracja=k)
    try:
        daily.build(area_id)
    except Exception:
        pass
    return area.load(area_id).get("kalibracja") or {}


def csv_rows(area_id: str) -> str:
    import csv
    import io
    rows = load(area_id)
    cols = ["id", "dzien", "rodzaj", "lat", "lon", "pojazd", "wynik", "przejazdy", "koleina_cm", "jednostka", "ci_psi",
            "woda_na_powierzchni", "zamarzniete", "rci_mapy", "zrodlo_mapy", "ocena", "wysokosc_m", "piersnica_cm",
            "odstep_m", "klasa_mapy", "wysokosc_mapy_m", "nawierzchnia", "szerokosc_m", "uwagi"]
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";")
    w.writerow(cols)
    for r in rows:
        mp = r.get("mapa") or {}
        ml = r.get("mapa_las") or {}
        extra = {"rci_mapy": mp.get("rci"), "zrodlo_mapy": mp.get("zrodlo") or ml.get("zrodlo"),
                 "klasa_mapy": ml.get("klasa"), "wysokosc_mapy_m": ml.get("wysokosc_m")}
        w.writerow([extra[c] if c in extra else r.get(c) for c in cols])
    return buf.getvalue()
