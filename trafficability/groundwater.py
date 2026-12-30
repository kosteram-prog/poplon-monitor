"""Płytka woda gruntowa w dolinach: dzienny model zwierciadła i podsiąku (moduł przekraczalności).

Po co: bilans 0-30 cm (bucket.py) nie ma wody gruntowej. Wiosną parowanie szybko go osusza, więc dna dolin
i bariery wodne wychodziły wiosną suche, choć radar i teren mówią co innego (monitor barier, 17.12.2026).

Model (na klasę piksela: przedział HAND x gleba organiczna/mineralna):
  śnieg      opad przy t_śr <= 0,5 °C to śnieg, topnienie metodą stopniodni (2,5 mm/°C/d);
  korzenie   deficyt warstwy korzeniowej (60 mm gleba mineralna, 110 mm organiczna), parowanie ET0;
  zwierciadło  głębokość d [m]; zasila je przesiąk spod korzeni (na dnie doliny razy 1 + L*exp(-HAND/1 m),
             dopływ ze stoków), ubywa przez drenaż do cieku (liniowo do bazy HAND + 0,7 m, stała 30 dni),
             parowanie z wody gruntowej i podsiąk do korzeni (do 0,8 m głębokości), woda nad powierzchnią
             spływa ze stałą 3 dni; odsączalność 0,12 (mineralna) i 0,35 (torf, Baird i in. 2024: 0,16-0,62);
  rzeka      gdy w obszarze jest wodowskaz IMGW, a jego stan poprawia zgodność z wodą z radaru, wysoki stan
             rzeki podnosi bazę drenażu (zalew doliny, jak w Biebrzy: woda z radaru ~ stan rzeki r = 0,67).
Wynik: wilgotność wierzchu 0-1 (powyżej 1 przy wodzie na powierzchni) tam, gdzie zwierciadło jest płytsze niż
0,8 m; ta wartość podnosi RWC z bilansu i radaru od dołu (maksimum), nigdy go nie obniża.

Kalibracja (grudzień 2026, 4 obszary, 3 lata scen): parametry wybrane na zgodności zmian kontrastu dolina-wysoczyzna
z radarem (anomalie miesięczne) i na wodzie z radaru; wybór na 3 obszarach dawał na czwartym podobny wynik.
Notatka: claude/woda-gruntowa-2026-12-17.md.
"""
from __future__ import annotations

import io
import json
import math
import os
import time
import urllib.request
import zipfile
from datetime import date, datetime, timedelta

import numpy as np

from trafficability.params import MODEL as _MODEL

VERSION = 1
FILE = "woda_gruntowa.npz"
META = "woda_gruntowa.json"
SPINUP_DAYS = 400

PARAMS = dict(_MODEL["woda_gruntowa"].value)   # rejestr: params.MODEL
HAND_BINS = (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 1e9)
ORGANIC_OM = _MODEL["organic_om_pct"].value          # % materii organicznej: od tego gleba liczona jak torf/mursz
POND_BONUS = 0.2           # tyle dodaje woda stojąca (>= 10 cm) do wilgotności wierzchu
# Poprawka "mokry/suchy rok": RWC + YEAR_K * z, z = (bilans P-ET0 z 365 dni - średnia 1991-2020) / odch. std.
# Test 17.12.2026 (4 obszary, prognoza wstecz 6-40 dni od sceny, dopasowanie na 3 obszarach, ocena na 4.):
# 0,028 indeksu radaru na 1 odch. std (a1 ~1,05 -> ~0,03 RWC); błąd prognozy spada o ~1% (0,1040 -> 0,1031).
YEAR_K = _MODEL["rok_k"].value
YEAR_CLIP = 2.5

IMGW_API = "https://danepubliczne.imgw.pl/api/data/hydro/"
IMGW_ARCH = "https://danepubliczne.imgw.pl/data/dane_pomiarowo_obserwacyjne/dane_hydrologiczne/dobowe"
STATION_BUFFER_KM = 3.0    # wodowskaz najdalej tyle poza obszarem
RIVER_MIN_GAIN = _MODEL["river_min_gain"].value      # o tyle rzeka musi poprawić zgodność z wodą z radaru, żeby ją włączyć
# Poziom rzeki odpowiadający HAND = 0: próbujemy od mediany w dół i bierzemy pierwszy, który poprawia zgodność.
# Biebrza: q10 i q50 dają tę samą zgodność (0,49), ale q10 zalewał w grudniu 40% terenu (radar 0,8%), q50 0,7%.
RIVER_REF_Q = (50, 25, 10)


# ---------------------------------------------------------------- model

def run(wx: list, hand, org, p: dict | None = None, stage=None, state: dict | None = None) -> dict:
    """wx: dni {precip_mm, et0_mm, tmean_c albo tmax_c}; hand, org: (N,). stage: stan rzeki ponad niskie stany [m]
    na każdy dzień (albo None). state: stan początkowy (swe, Dr, d). Zwraca tablice (dni, N): d, wet, plus 'state'
    na koniec okresu."""
    g = dict(PARAMS)
    g.update(p or {})
    hand = np.asarray(hand, float)
    org = np.asarray(org, bool)
    shp = hand.shape
    taw = np.where(org, g["taw_org"], g["taw_min"])
    if g.get("taw") is not None:                     # pojemność z tekstury gleby klasy (model jednolity)
        taw = np.broadcast_to(np.asarray(g["taw"], float), shp).copy()
    kcm = g.get("kc_month")                          # kc z miesiąca (fenologia łąki); None = stałe kc
    frozen_on = bool(g.get("frozen_runoff"))         # grunt zamarznięty: woda nie wsiąka, spływa do dolin
    tbuf = []
    sy = np.where(org, g["sy_org"], g["sy_min"])
    dbase = np.minimum(np.maximum(hand, 0) + g["base_extra"], g["d_max"])
    lat = 1.0 + g["L"] * np.exp(-np.maximum(hand, 0) / g["h0"])
    if state:
        swe, Dr, d = (np.array(state[k], float).reshape(shp) for k in ("swe", "Dr", "d"))
    else:
        swe, Dr, d = np.zeros(shp), np.zeros(shp), dbase.copy()
    st = np.zeros(len(wx)) if stage is None else np.nan_to_num(np.asarray(stage, float))
    river = stage is not None and g["kr"] > 0
    n = len(wx)
    out_d = np.empty((n,) + shp, np.float32)
    out_w = np.empty((n,) + shp, np.float32)
    for t, r in enumerate(wx):
        P, E0 = float(r["precip_mm"]), float(r["et0_mm"])
        T = r.get("tmean_c")
        if T is None:
            T = (r["tmax_c"] - 4.0) if r.get("tmax_c") is not None else 5.0
        # rzeka tylko podnosi bazę (wezbranie, zalew); niski stan nie ściąga zwierciadła niżej niż bez rzeki
        # (z ujemnym stanem torf Biebrzy schodził w suchym 2025 do 1,5 m - za głęboko dla torfowiska)
        dbt = np.maximum(dbase - g["kr"] * max(st[t], 0.0), -g["pond"]) if river else dbase
        snow = P if T <= g["t_snow"] else 0.0
        swe = swe + snow
        melt = np.minimum(swe, g["ddf"] * max(T, 0.0))
        swe = swe - melt
        inp = (P - snow) + melt
        tbuf = (tbuf + [T])[-5:]
        surf = 0.0
        if frozen_on and np.mean(tbuf) <= -1.0:      # spływ po zamarzniętym gruncie
            surf, inp = inp, inp * 0.0
        kc = kcm[r["date"].month - 1] if kcm is not None and hasattr(r["date"], "month") else g["kc"]
        etc = E0 * kc * (swe <= 1.0)
        f_gw = np.clip(1.0 - d / g["d_ext"], 0.0, 1.0)
        et_gw = etc * f_gw
        et_rz = (etc - et_gw) * np.clip((taw - Dr) / (0.5 * taw), 0.0, 1.0)
        Dr = Dr + et_rz - inp
        perc = np.maximum(-Dr, 0.0)
        Dr = np.clip(Dr, 0.0, taw)
        cap = Dr * f_gw
        Dr = Dr - cap
        drain = sy * 1000.0 * np.maximum(dbt - d, 0.0) / g["tau"]
        if river and st[t] > 0:
            drain = drain - sy * 1000.0 * np.maximum(d - dbt, 0.0) / g["tau_r"]
        runoff = np.maximum(-d, 0.0) * 1000.0 / g["tau_s"]
        net = (perc + surf * (hand < 1.5)) * lat - et_gw - cap - drain - runoff
        d = d - net / (1000.0 * np.where(d < 0, 1.0, sy))
        d = np.clip(d, -g["pond"], np.maximum(dbase, g["d_max"]))
        rwc = 1.0 - Dr / taw
        out_d[t] = d
        out_w[t] = rwc + POND_BONUS * np.clip(-d / 0.1, 0.0, 1.0)
    return {"d": out_d, "wet": out_w, "state": {"swe": swe.tolist(), "Dr": Dr.tolist(), "d": d.tolist()}}


def floor_value(d, wet, d_ext: float | None = None):
    """Wilgotność wierzchu podtrzymywana przez wodę gruntową; -inf tam, gdzie zwierciadło jest za głęboko."""
    de = PARAMS["d_ext"] if d_ext is None else d_ext
    return np.where(np.asarray(d) < de, np.asarray(wet, np.float32), -np.inf).astype(np.float32)


# ---------------------------------------------------------------- klasy pikseli

def classes(hand: np.ndarray, om: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mapa klas int16, HAND klasy [m], organiczna klasy). Klasa = przedział HAND x organiczna; brak HAND -> -1."""
    h = np.asarray(hand, float)
    ok = np.isfinite(h)
    hb = np.clip(np.digitize(np.where(ok, h, 0.0), HAND_BINS) - 1, 0, len(HAND_BINS) - 2)
    orgm = np.nan_to_num(np.asarray(om, float)) >= ORGANIC_OM
    cls = np.where(ok, hb * 2 + orgm, -1).astype(np.int16)
    n = (len(HAND_BINS) - 1) * 2
    ch = np.zeros(n)
    for c in range(n):
        sel = cls == c
        lo, hi = HAND_BINS[c // 2], HAND_BINS[c // 2 + 1]
        ch[c] = float(np.median(h[sel])) if sel.any() else (lo + min(hi, lo + 2.0)) / 2
    return cls, ch, np.array([c % 2 == 1 for c in range(n)])


# ---------------------------------------------------------------- IMGW: stany wody

def _get(url: str, timeout: int = 60) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def _km(lat1, lon1, lat2, lon2) -> float:
    return 6371.0 * math.hypot(math.radians(lat2 - lat1), math.radians(lon2 - lon1) * math.cos(math.radians(lat1)))


def find_station(bbox_wgs, stations: list | None = None) -> dict | None:
    """Najbliższy wodowskaz IMGW leżący w obszarze albo do STATION_BUFFER_KM od niego (None, gdy brak)."""
    if stations is None:
        stations = json.loads(_get(IMGW_API, 30))
    x0, y0, x1, y1 = bbox_wgs
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    best = None
    for s in stations:
        try:
            la, lo = float(s["lat"]), float(s["lon"])
        except (TypeError, ValueError, KeyError):
            continue
        dx = _km(cy, max(x0, min(lo, x1)), cy, lo)
        dy = _km(max(y0, min(la, y1)), cx, la, cx)
        out = math.hypot(dx, dy)
        if out <= STATION_BUFFER_KM:
            dist = _km(cy, cx, la, lo)
            if best is None or dist < best[0]:
                best = (dist, s)
    if best is None:
        return None
    s = best[1]
    return {"id": str(s["id_stacji"]).strip(), "nazwa": s.get("stacja"), "rzeka": s.get("rzeka"),
            "lat": float(s["lat"]), "lon": float(s["lon"]), "km_od_srodka": round(best[0], 1)}


def parse_codz(raw: bytes, station_id: str) -> dict:
    """Dobowe stany [cm] jednej stacji z pliku codz IMGW (formaty zmieniają się co rok: ; albo , i cudzysłowy)."""
    try:
        txt = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        txt = raw.decode("cp1250")
    out = {}
    sid = station_id.lstrip("0")
    for line in txt.splitlines():
        row = [x.strip() for x in line.replace('"', "").split(";" if ";" in line else ",")]
        if len(row) < 10 or row[0].lstrip("0") != sid:
            continue
        try:
            y, d, mk = int(row[3]), int(row[5]), int(row[9])
        except ValueError:
            continue
        v = row[6]
        if v in ("", "NULL", "9999"):
            continue
        yr = y - 1 if mk >= 11 else y
        out[f"{yr:04d}-{mk:02d}-{d:02d}"] = float(v)
    return out


def _archive_years(today: date) -> list:
    last = today.year - 1 if today.month < 11 else today.year     # rok hydrologiczny kończy się 31 X
    return [y for y in range(today.year - 5, last + 1)]


def stage_history(cache_dir: str, station_id: str, today: date | None = None, get=_get) -> dict:
    """Stany dobowe stacji: archiwum IMGW (lata hydrologiczne, pliki roczne albo miesięczne) + zapisane odczyty
    bieżące. Zapis w cache_dir/imgw_<id>.json; archiwum pobierane raz na rok hydrologiczny."""
    today = today or date.today()
    path = os.path.join(cache_dir, f"imgw_{station_id}.json")
    data = {"lata": [], "stany": {}}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    for y in _archive_years(today):
        if y in data["lata"]:
            continue
        got = {}
        try:
            got = parse_codz(_read_zip(get(f"{IMGW_ARCH}/{y}/codz_{y}.zip", 120)), station_id)
        except Exception:
            for m in range(1, 13):
                try:
                    got.update(parse_codz(_read_zip(get(f"{IMGW_ARCH}/{y}/codz_{y}_{m:02d}.zip", 60)), station_id))
                except Exception:
                    pass
        if got:
            data["stany"].update(got)
            data["lata"].append(y)
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    return data["stany"]


def _read_zip(raw: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return b"".join(z.read(n) for n in z.namelist() if n.lower().startswith("codz"))


def log_current(cache_dir: str, station_id: str, get=_get) -> float | None:
    """Dopisuje dzisiejszy stan z API IMGW (archiwum ma ponad rok opóźnienia, więc bieżące dni zbieramy sami)."""
    try:
        s = json.loads(get(f"{IMGW_API}id/{station_id}", 30))
        s = s[0] if isinstance(s, list) else s
        v, when = float(s["stan_wody"]), str(s["stan_wody_data_pomiaru"])[:10]
    except Exception:
        return None
    path = os.path.join(cache_dir, f"imgw_{station_id}.json")
    data = {"lata": [], "stany": {}}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    data["stany"][when] = v
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    return v


def stage_series(stany: dict, days: list, q: float = 10) -> np.ndarray | None:
    """Stan ponad poziom odniesienia (percentyl q stanów: tyle odpowiada HAND = 0) w metrach na każdy dzień;
    brak odczytu -> średnia z miesiąca."""
    vals = [v for v in stany.values() if v is not None]
    if len(vals) < 300:
        return None
    q10 = float(np.percentile(vals, q))
    mon = {}
    for k, v in stany.items():
        mon.setdefault(int(k[5:7]), []).append(v)
    clim = {m: float(np.mean(v)) for m, v in mon.items()}
    out = []
    for d in days:
        k = d.isoformat() if hasattr(d, "isoformat") else str(d)[:10]
        v = stany.get(k)
        if v is None:
            v = clim.get(int(k[5:7]), q10)
        out.append((v - q10) / 100.0)
    return np.array(out)


# ---------------------------------------------------------------- obszar

def _weather(meta: dict, first: date, last: date) -> list:
    from shapely.geometry import Point
    import weather
    lat, lon = meta["center"]
    rows = weather.fetch_weather_series(Point(float(lon), float(lat)), first, last)
    rows = [r for r in rows if r.get("precip_mm") is not None and r.get("et0_mm") is not None]
    return [{"date": r["date"] if isinstance(r["date"], date) else date.fromisoformat(str(r["date"])[:10]),
             "precip_mm": r["precip_mm"], "et0_mm": r["et0_mm"], "tmean_c": r.get("tmean_c"),
             "tmax_c": r.get("tmax_c")} for r in rows]


def river_skill(area_id: str, cls, ch, org, wx, stages: dict, scenes: list | None = None, taw=None) -> dict:
    """Zgodność zalewu z modelu z wodą z radaru (korelacja po klasach i scenach III-XI) bez rzeki i z rzeką."""
    from trafficability import area, flood
    d_ = area._dir(area_id)
    if scenes is None:
        with open(os.path.join(d_, "catalog.json"), encoding="utf-8") as fh:
            scenes = [s["datetime"][:10] for s in json.load(fh) if s.get("usable")]
    idx = {r["date"].isoformat(): i for i, r in enumerate(wx)}
    sc = [s for s in scenes if s in idx and 3 <= int(s[5:7]) <= 11
          and os.path.exists(os.path.join(d_, "scenes", f"{s}.npz"))]
    if len(sc) < 10:
        return {"scen": len(sc)}
    nc = len(ch)
    y = []
    for s in sc:
        w = flood.scene_water(area_id, s)
        y.append([float(w[cls == c].mean()) if (cls == c).any() else 0.0 for c in range(nc)])
    y = np.array(y).ravel()
    res = {"scen": len(sc)}
    for nm, st, kr in [("bez_rzeki", None, 0.0)] + [(f"z_rzeka_q{q}", s_, 1.0) for q, s_ in stages.items()]:
        o = run(wx, ch, org, {"kr": kr, "tau_r": 5.0, "taw": taw}, stage=st)
        x = np.clip(-o["d"][[idx[s] for s in sc]], 0, None).ravel()
        res[nm] = round(float(np.corrcoef(x, y)[0, 1]), 3) if x.std() > 0 and y.std() > 0 else 0.0
    return res


def build(area_id: str, today: date | None = None, check_river: bool = True) -> dict:
    """Liczy model dla obszaru od najstarszej sceny - SPINUP_DAYS do dziś (archiwum pogody) i zapisuje stan klas
    na każdy dzień (woda_gruntowa.npz) oraz opis (woda_gruntowa.json). Wodowskaz IMGW włączany tylko wtedy,
    gdy poprawia zgodność z wodą z radaru o RIVER_MIN_GAIN."""
    from trafficability import area
    today = today or date.today()
    m = area.load(area_id)
    d_ = area._dir(area_id)
    hand = np.load(os.path.join(d_, "teren_dem.npz"))["hand"]
    om = np.load(os.path.join(d_, "soil_used.npz"))["om_pct"] if os.path.exists(os.path.join(d_, "soil_used.npz")) \
        else np.zeros_like(hand)
    cls, ch, org, taw = soil_classes(d_, hand)
    with open(os.path.join(d_, "catalog.json"), encoding="utf-8") as fh:
        cat = json.load(fh)
    first_scene = min((date.fromisoformat(s["datetime"][:10]) for s in cat), default=today - timedelta(days=365))
    wx = _weather(m, first_scene - timedelta(days=SPINUP_DAYS), today)
    days = [r["date"] for r in wx]
    info = {"wersja": VERSION, "obliczono": datetime.now().isoformat(timespec="seconds"),
            "od": days[0].isoformat(), "do": days[-1].isoformat(), "parametry": PARAMS, "rzeka": None}
    stage, p = None, {}
    cache = os.path.join(os.path.dirname(d_), "_imgw")
    try:
        stn = find_station(m["bbox_wgs"])
    except Exception:
        stn = None
    if stn:
        try:
            stany = stage_history(cache, stn["id"], today)
            log_current(cache, stn["id"])
            stages = {q: stage_series(stany, days, q) for q in RIVER_REF_Q}
            stages = {q: v for q, v in stages.items() if v is not None}
        except Exception:
            stages = {}
        if stages:
            sk = river_skill(area_id, cls, ch, org, wx, stages, taw=taw) if check_river else \
                {"bez_rzeki": 0, f"z_rzeka_q{RIVER_REF_Q[0]}": 1}
            qsel = next((q for q in RIVER_REF_Q if q in stages and
                         sk.get(f"z_rzeka_q{q}", 0) - sk.get("bez_rzeki", 0) >= RIVER_MIN_GAIN), None)
            info["rzeka"] = {**stn, "zgodnosc_z_woda_radaru": sk, "wlaczona": qsel is not None, "odniesienie_q": qsel}
            if qsel is not None:
                stage, p = stages[qsel], {"kr": 1.0, "tau_r": 5.0}
    p = {**p, "taw": taw}
    o = run(wx, ch, org, p, stage=stage)
    rok_z, info["bilans_365"] = year_z(m, wx)
    info["stan_koncowy"] = o["state"]
    info["parametry_uzyte"] = {**PARAMS, **{k: v for k, v in p.items() if k != "taw"}}
    info["model"] = "jednolity"                       # gleba 0-30 cm z tekstury + zwierciadło, klasy gleba x HAND
    info["katalog_tag"] = _catalog_tag(d_)
    _save(d_, {"cls": cls, "taw": taw.astype(np.float32), "rok_z": rok_z.astype(np.float16), "hand_klasy": ch.astype(np.float32), "org": org,
               "dates": np.array([x.isoformat() for x in days]), "d": o["d"].astype(np.float16),
               "wet": o["wet"].astype(np.float16),
               "pe": np.array([float(r["precip_mm"]) - float(r["et0_mm"]) for r in wx], np.float32),
               "p": np.array([float(r["precip_mm"]) for r in wx], np.float32)}, info)
    return info


def _catalog_tag(area_dir: str) -> int:
    p = os.path.join(area_dir, "catalog.json")
    return int(os.path.getmtime(p)) if os.path.exists(p) else 0


def _save(area_dir: str, arrays: dict, info: dict):
    """Zapis przez pliki tymczasowe i podmianę (przerwany zapis nie psuje poprzedniego stanu)."""
    tmp = os.path.join(area_dir, FILE + ".part")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    tmpj = os.path.join(area_dir, META + ".part")
    with open(tmpj, "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False)
    os.replace(tmp, os.path.join(area_dir, FILE))
    os.replace(tmpj, os.path.join(area_dir, META))
    _CACHE.pop(area_dir, None)


FULL_REBUILD_DAYS = 7


def _full(area_id: str, today: date | None = None) -> dict:
    """Pełne przeliczenie i ponowne dopasowanie poziomu radaru do modelu (a0, a1, beta)."""
    info = build(area_id, today)
    try:
        recalibrate(area_id)
    except Exception:
        pass
    return info


def update(area_id: str, today: date | None = None) -> dict:
    """Dzienna aktualizacja: dolicza dni od zapisanego stanu końcowego (sekunda zamiast pełnego przebiegu).
    Pełne przeliczenie (z doborem wodowskazu) gdy brak pliku, minęło FULL_REBUILD_DAYS albo przyszły nowe sceny."""
    from trafficability import area
    today = today or date.today()
    d_ = area._dir(area_id)
    dat = _load(d_)
    if dat is None or "pe" not in dat or dat["info"].get("model") != "jednolity":
        return _full(area_id, today)
    info = dat["info"]
    try:
        age = (today - date.fromisoformat(info["obliczono"][:10])).days
    except (KeyError, ValueError):
        age = FULL_REBUILD_DAYS
    if age >= FULL_REBUILD_DAYS or info.get("katalog_tag") != _catalog_tag(d_):
        return _full(area_id, today)
    last = date.fromisoformat(str(dat["dates"][-1]))
    if last >= today:
        return info
    new = [r for r in _weather(area.load(area_id), last + timedelta(days=1), today) if r["date"] > last]
    if not new:
        return info
    p = {k: v for k, v in info.get("parametry_uzyte", {}).items() if k in PARAMS}
    if "taw" in dat:
        p["taw"] = dat["taw"]
    stage = None
    rz = info.get("rzeka")
    if rz and rz.get("wlaczona"):
        cache = os.path.join(os.path.dirname(d_), "_imgw")
        log_current(cache, rz["id"])
        path = os.path.join(cache, f"imgw_{rz['id']}.json")
        stany = json.load(open(path, encoding="utf-8")).get("stany", {}) if os.path.exists(path) else {}
        stage = stage_series(stany, [r["date"] for r in new], rz.get("odniesienie_q") or 10)
    o = run(new, dat["hand_klasy"], dat["org"], p, stage=stage, state=info["stan_koncowy"])
    pe = np.concatenate([dat["pe"], [float(r["precip_mm"]) - float(r["et0_mm"]) for r in new]]).astype(np.float32)
    b = info.get("bilans_365", {})
    mu, sd = b.get("srednia_okresu_mm"), b.get("odch_mm")
    cs = np.concatenate([[0.0], np.cumsum(pe.astype(float))])
    n0 = len(dat["pe"])
    zn = []
    for i in range(n0, len(pe)):
        if i < 365 or mu is None or not sd:
            zn.append(0.0)
        else:
            zn.append(float(np.clip((cs[i + 1] - cs[i + 1 - 365] - mu) / max(sd, 1.0), -YEAR_CLIP, YEAR_CLIP)))
    info = dict(info, stan_koncowy=o["state"], do=new[-1]["date"].isoformat(),
                doliczono=datetime.now().isoformat(timespec="seconds"))
    if zn:
        info["bilans_365"] = dict(b, z_ostatni=round(zn[-1], 2))
    _save(d_, {**({"taw": dat["taw"]} if "taw" in dat else {}), "cls": dat["cls"], "hand_klasy": dat["hand_klasy"], "org": dat["org"],
               "dates": np.concatenate([dat["dates"], [r["date"].isoformat() for r in new]]),
               "d": np.concatenate([dat["d"], o["d"].astype(np.float16)]),
               "wet": np.concatenate([dat["wet"], o["wet"].astype(np.float16)]),
               "rok_z": np.concatenate([dat["rok_z"], np.array(zn, np.float16)]), "pe": pe,
               **({"p": np.concatenate([dat["p"], [float(r["precip_mm"]) for r in new]]).astype(np.float32)}
                  if "p" in dat else {})}, info)
    return info


def year_z(meta: dict, wx: list) -> tuple[np.ndarray, dict]:
    """Odchylenie bilansu P-ET0 z ostatnich 365 dni od klimatu 1991-2020 (w odch. std) na każdy dzień wx."""
    pe = np.array([float(r["precip_mm"]) - float(r["et0_mm"]) for r in wx])
    cs = np.concatenate([[0.0], np.cumsum(pe)])
    s365 = np.full(len(pe), np.nan)
    if len(pe) > 365:
        s365[365:] = cs[366:] - cs[1:-365]
    src = "1991-2020 (ERA5, Open-Meteo)"
    try:
        import weather
        lat, lon = meta["center"]
        clim = weather.fetch_climatology(lat, lon)
        v = np.array([clim[k] for k in sorted(clim)])
        cc = np.concatenate([[0.0], np.cumsum(v)])
        ref = cc[365:] - cc[:-365]
        mu_clim, sd = float(np.mean(ref)), float(np.std(ref))
        ok = np.isfinite(s365)
        # odniesienie: średnia z okresu archiwum obszaru (na nim dopasowano poziom radaru a0 i test poprawki);
        # klimat 1991-2020 daje skalę (odch. std) i informację, o ile ostatnie lata są suchsze od wielolecia
        mu = float(np.mean(s365[ok])) if ok.sum() > 30 else mu_clim
        src = f"skala 1991-2020 (ERA5, Open-Meteo), średnia z archiwum obszaru; średnia 1991-2020: {round(mu_clim)} mm"
    except Exception:
        ok = np.isfinite(s365)
        mu, sd = (float(np.mean(s365[ok])), float(np.std(s365[ok]))) if ok.sum() > 30 else (0.0, 1.0)
        src = "lata z archiwum obszaru (brak klimatu 1991-2020)"
    z = np.nan_to_num((s365 - mu) / max(sd, 1.0), nan=0.0)
    return np.clip(z, -YEAR_CLIP, YEAR_CLIP), {"srednia_mm": round(mu), "srednia_okresu_mm": mu, "odch_mm": sd, "zrodlo": src,
                                               "z_ostatni": round(float(z[-1]), 2) if len(z) else None}


def year_offset(area_id: str, day) -> float:
    """Poprawka RWC za mokry/suchy rok na dzień (dni po końcu przebiegu: ostatnia znana wartość)."""
    from trafficability import area
    dat = _load(area._dir(area_id))
    if dat is None or "rok_z" not in dat:
        return 0.0
    k = day.isoformat() if hasattr(day, "isoformat") else str(day)[:10]
    i = dat["idx"].get(k, len(dat["dates"]) - 1 if k > dat["dates"][-1] else None)
    return 0.0 if i is None else YEAR_K * float(dat["rok_z"][i])


_CACHE: dict = {}


def _load(area_dir: str):
    p = os.path.join(area_dir, FILE)
    if not os.path.exists(p):
        return None
    mt = os.path.getmtime(p)
    c = _CACHE.get(area_dir)
    if c and c[0] == mt:
        return c[1]
    z = np.load(p)
    with open(os.path.join(area_dir, META), encoding="utf-8") as fh:
        info = json.load(fh)
    dat = {k: z[k] for k in z.files}
    dat["idx"] = {s: i for i, s in enumerate(dat["dates"].tolist())}
    dat["info"] = info
    _CACHE[area_dir] = (mt, dat)
    return dat


def extend(dat: dict, rows: list) -> dict:
    """Dni po końcu zapisanego przebiegu (prognoza): model z zapisanym stanem końcowym. Zwraca {dzień: (d, wet)}."""
    last = dat["dates"][-1]
    new = [r for r in rows if str(r["date"])[:10] > last]
    if not new:
        return {}
    p = {k: v for k, v in dat["info"].get("parametry_uzyte", {}).items() if k in PARAMS}
    p["kr"] = 0.0                                   # w prognozie bez stanów rzeki
    if "taw" in dat:
        p["taw"] = dat["taw"]
    o = run(new, dat["hand_klasy"], dat["org"], p, state=dat["info"]["stan_koncowy"])
    return {str(r["date"])[:10]: (o["d"][i], o["wet"][i]) for i, r in enumerate(new)}


def day_state(area_id: str, day, rows: list | None = None):
    """(głębokość zwierciadła klas [m], wilgotność klas) na dzień albo None. rows: pogoda dla dni prognozy."""
    from trafficability import area
    dat = _load(area._dir(area_id))
    if dat is None:
        return None
    k = day.isoformat() if hasattr(day, "isoformat") else str(day)[:10]
    if k in dat["idx"]:
        i = dat["idx"][k]
        return dat["d"][i].astype(np.float32), dat["wet"][i].astype(np.float32)
    if rows:
        key = (k, len(rows), str(rows[-1]["date"])[:10])
        ext = dat.setdefault("_ext", {})
        if key not in ext:
            ext.clear()
            for kk, v in extend(dat, rows).items():
                ext[(kk, len(rows), str(rows[-1]["date"])[:10])] = v
        return ext.get(key)
    return None


def class_map(area_id: str):
    from trafficability import area
    dat = _load(area._dir(area_id))
    return None if dat is None else dat["cls"]


def floor(area_id: str, day, shape=None, rows: list | None = None):
    """Mapa (H, W) wilgotności wierzchu podtrzymywanej przez wodę gruntową na dany dzień (-inf: brak wpływu),
    albo None, gdy model nie był liczony. rows: pogoda prognozy do dni po końcu przebiegu."""
    from trafficability import area
    dat = _load(area._dir(area_id))
    stt = day_state(area_id, day, rows)
    if dat is None or stt is None:
        return None
    dc, wc = stt
    cls = dat["cls"]
    if shape is not None and cls.shape != tuple(shape):
        return None
    fl = floor_value(dc, wc)
    return np.where(cls >= 0, fl[np.maximum(cls, 0)], -np.inf).astype(np.float32)


def depth_map(area_id: str, day):
    """Głębokość zwierciadła [m] na dzień z zapisanego przebiegu (do mapy i opisu punktu)."""
    from trafficability import area
    dat = _load(area._dir(area_id))
    k = day.isoformat() if hasattr(day, "isoformat") else str(day)[:10]
    if dat is None or k not in dat["idx"]:
        return None
    dc = dat["d"][dat["idx"][k]].astype(np.float32)
    return np.where(dat["cls"] >= 0, dc[np.maximum(dat["cls"], 0)], np.nan)


def stale(area_id: str, max_age_h: float = 20.0) -> bool:
    from trafficability import area
    p = os.path.join(area._dir(area_id), FILE)
    return not os.path.exists(p) or (time.time() - os.path.getmtime(p)) > max_age_h * 3600


# ---------------------------------------------------------------- do mapy, linii dnia i opisu punktu

DEPTH_STOPS = ((-0.3, (8, 48, 107, 220)), (0.0, (33, 113, 181, 210)), (0.3, (107, 174, 214, 190)),
               (0.8, (198, 219, 239, 120)))


def depth_rgba(dm: np.ndarray) -> np.ndarray:
    """Głębokość zwierciadła: granat (woda na powierzchni) -> jasnoniebieski (0,8 m); głębiej przezroczyste."""
    h, w = dm.shape
    out = np.zeros((h, w, 4), np.uint8)
    v = np.nan_to_num(dm, nan=9.0)
    xs = [s_[0] for s_ in DEPTH_STOPS]
    for ch in range(4):
        out[..., ch] = np.interp(np.clip(v, xs[0], xs[-1]), xs, [s_[1][ch] for s_ in DEPTH_STOPS]).astype(np.uint8)
    out[..., 3] = np.where(v < PARAMS["d_ext"], out[..., 3], 0)
    return out


def class_depths_to_map(cls: np.ndarray, dcls) -> np.ndarray:
    dc = np.asarray(dcls, np.float32)
    return np.where(cls >= 0, dc[np.clip(cls, 0, len(dc) - 1)], np.nan)


def summary(area_id: str, dcls, open_mask) -> dict:
    """Do linii dnia: zwierciadło na dnie doliny (HAND < 0,5 m, mediana), płytko (< 0,3 m) i zalew (% terenu otw.)."""
    from trafficability import area
    dat = _load(area._dir(area_id))
    if dat is None or dcls is None:
        return {}
    cls = dat["cls"]
    dm = class_depths_to_map(cls, dcls)
    op = np.asarray(open_mask, bool) & np.isfinite(dm)
    valley = op & np.isin(cls, [c for c, h in enumerate(dat["hand_klasy"]) if h < 0.5])
    out = {}
    if valley.any():
        out["zwierciadlo_dno_m"] = round(float(np.median(dm[valley])), 2)
    if op.any():
        out["plytka_woda_pct"] = round(float(np.mean(dm[op] < 0.3)) * 100)
        out["zalew_model_ha"] = round(float(np.sum(dm[op] < 0.0)) * 0.04, 1)
    return out


def river_now(area_id: str, day) -> dict | None:
    """Ostatni znany stan wodowskazu (do 10 dni przed dniem), gdy obszar go ma."""
    from trafficability import area
    dat = _load(area._dir(area_id))
    rz = dat["info"].get("rzeka") if dat else None
    if not rz:
        return None
    path = os.path.join(os.path.dirname(area._dir(area_id)), "_imgw", f"imgw_{rz['id']}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        st = json.load(fh).get("stany", {})
    t = day if hasattr(day, "isoformat") else date.fromisoformat(str(day)[:10])
    for i in range(11):
        k = (t - timedelta(days=i)).isoformat()
        if st.get(k) is not None:
            vals = [v for v in st.values() if v is not None]
            return {"nazwa": rz.get("nazwa"), "rzeka": rz.get("rzeka"), "stan_cm": round(st[k]), "data": k,
                    "q10_cm": round(float(np.percentile(vals, 10))), "odniesienie_cm": round(float(np.percentile(vals, rz.get("odniesienie_q") or 10))), "q90_cm": round(float(np.percentile(vals, 90))),
                    "w_modelu": bool(rz.get("wlaczona"))}
    return None


def point_text(depth_m: float | None, hand_m: float | None) -> str | None:
    if depth_m is None or not np.isfinite(depth_m) or depth_m >= PARAMS["d_ext"]:
        return None
    if depth_m < 0:
        return f"model wody gruntowej: woda na powierzchni (ok. {round(-depth_m * 100)} cm)"
    pl = lambda x: f"{x:.1f}".replace(".", ",")
    return (f"płytka woda gruntowa: zwierciadło ok. {pl(depth_m)} m"
            + (f" (dno doliny, {pl(hand_m)} m nad ciekiem)" if hand_m is not None and hand_m < 1.0 else ""))


# ---------------------------------------------------------------- model jednolity (etap 3 audytu)

def soil_classes(area_dir: str, hand: np.ndarray):
    """Klasy gleba x HAND: (mapa klas, HAND klasy, organiczna klasy, pojemność wodna 0-30 cm klasy [mm]).
    Gleba z siatki obszaru (te same unikalne tekstury co bilans w daily), pojemność z hydraulics (Saxton & Rawls);
    gleby organiczne: taw_org."""
    from trafficability import daily, hydraulics, mobility
    forest = np.load(os.path.join(area_dir, "forest.npy"))
    with open(os.path.join(area_dir, "soil.json"), encoding="utf-8") as fh:
        grid = daily._soil_grid(area_dir, forest.shape, json.load(fh))
    uniq, inv = daily._q(grid)
    h = np.asarray(hand, float)
    ok = np.isfinite(h)
    nb = len(HAND_BINS) - 1
    hb = np.clip(np.digitize(np.where(ok, h, 0.0), HAND_BINS) - 1, 0, nb - 1)
    cls = np.where(ok, np.asarray(inv) * nb + hb, -1).astype(np.int32)
    nc = len(uniq) * nb
    flat_c, flat_h = cls.ravel(), h.ravel()
    sel = flat_c >= 0
    sums = np.bincount(flat_c[sel], weights=flat_h[sel], minlength=nc)
    cnt = np.bincount(flat_c[sel], minlength=nc)
    mid = np.array([(HAND_BINS[c % nb] + min(HAND_BINS[c % nb + 1], HAND_BINS[c % nb] + 2.0)) / 2 for c in range(nc)])
    ch = np.where(cnt > 0, sums / np.maximum(cnt, 1), mid)
    us = np.asarray(uniq)[np.arange(nc) // nb]
    org = us[:, 2] >= ORGANIC_OM
    hy = hydraulics.layer(us[:, 0], us[:, 1], np.minimum(us[:, 2], mobility.OM_MAX_SR))
    taw = np.clip(np.nan_to_num(np.asarray(hy["fc_mm"]) - np.asarray(hy["wp_mm"]), nan=PARAMS["taw_min"]), 20.0, 150.0)
    taw = np.where(org, PARAMS["taw_org"], taw)
    return cls, ch, org, taw


def base_map(area_id: str, day, shape, rows: list | None = None, p48_mm: float = 0.0):
    """Tło RWC z modelu jednolitego na dzień (H, W) + nadmiar wody po deszczu (jak w bilansie), albo None."""
    from trafficability import area
    from trafficability import params as prm
    dat = _load(area._dir(area_id))
    if dat is None or dat["info"].get("model") != "jednolity":
        return None
    stt = day_state(area_id, day, rows)
    cls = dat["cls"]
    if stt is None or cls.shape != tuple(shape):
        return None
    wc = stt[1]
    k, ref = prm.BUCKET["transient_k"].value, prm.BUCKET["transient_ref_mm"].value
    out = np.where(cls >= 0, wc[np.clip(cls, 0, len(wc) - 1)], np.nan)
    beta = dat["info"].get("beta_model")
    if beta is not None:                             # kontrast przestrzenny modelu zmniejszony do tego, co widzi radar
        op = dat.get("_open")
        if op is None:
            op = dat["_open"] = ~np.load(os.path.join(area._dir(area_id), "forest.npy")) & (cls >= 0)
        mu = float(np.nanmean(out[op])) if op.any() else 0.0
        out = mu + beta * (out - mu)
    return (out + k * min(1.0, p48_mm / ref)).astype(np.float32)


def recalibrate(area_id: str) -> dict | None:
    """Poziom radaru (a0 na porę roku, a1) dopasowany do modelu jednolitego zamiast do bilansu jednej gleby, tak jak
    w area.analyse: mediana indeksu radaru terenu otwartego ~ mediana tła modelu. Bez tego prognoza ciągnęła mapy do
    innego poziomu niż radar (test 18.12.2026: Biebrza, błąd prognozy 6-14 dni 0,195 -> 0,250). Beta tła skalowana
    stosunkiem a1."""
    from trafficability import area, daily, s1_archive as s1
    d_ = area._dir(area_id)
    dat = _load(d_)
    if dat is None or dat["info"].get("model") != "jednolity":
        return None
    forest = np.load(os.path.join(d_, "forest.npy"))
    op = ~forest
    P = {}
    X, Y, S = [], [], []
    for t in daily.usable_scenes(area_id):
        k = t.isoformat()
        if k not in dat["idx"]:
            continue
        mi = s1.scene_mi(d_, t)
        if not np.isfinite(mi[op]).any():
            continue
        i = dat["idx"][k]
        p48 = float(dat["p"][i] + (dat["p"][i - 1] if i > 0 else 0.0)) if "p" in dat else 0.0
        bm = base_map(area_id, t, forest.shape, p48_mm=p48)
        if bm is None:
            continue
        X.append(float(np.nanmedian(mi[op])))
        Y.append(float(np.nanmedian(bm[op])))
        S.append(area.SEASON[t.month])
    if len(Y) < 12:
        return None
    X, Y, S = np.array(X), np.array(Y), np.array(S)
    present = [k for k in range(4) if (S == k).any()]
    A = np.column_stack([X] + [(S == k).astype(float) for k in present])
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    p = os.path.join(d_, "fit.json")
    with open(p, encoding="utf-8") as fh:
        old = json.load(fh)
    prev = old.get("kubel", {k: old.get(k) for k in ("a1", "a0_season", "r", "n")})
    fit = {"a1": float(coef[0]), "a0_season": {k: float(c) for k, c in zip(present, coef[1:])},
           "r": float(np.corrcoef(A @ coef, Y)[0, 1]), "n": int(len(Y)), "cel": "model jednolity", "kubel": prev}
    with open(p + ".part", "w", encoding="utf-8") as fh:
        json.dump(fit, fh)
    os.replace(p + ".part", p)
    # kontrast przestrzenny: nachylenie odchyleń radaru od średniej sceny względem odchyleń modelu (III-XI). Test 18.12:
    # model i radar prawie się nie zgadzają przestrzennie (r ok. 0,05), a pełny kontrast modelu psuł prognozę
    # (Biebrza 0,243 -> 0,189 po zmniejszeniu; AUC z BDOT też spadało przy pełnym kontraście doliny).
    from trafficability import area as _a
    info = dict(dat["info"])
    info.pop("beta_model", None)
    num = den = 0.0
    a0 = _a.load_a0(fit)
    for t in daily.usable_scenes(area_id):
        if not 3 <= t.month <= 11 or t.isoformat() not in dat["idx"]:
            continue
        x = base_map_raw(dat, t)
        y = _a.radar_rwc(s1.scene_mi(d_, t), t.month, a0, fit["a1"], op)
        ok = op & np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 100:
            continue
        xd, yd = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
        num += float((xd * yd).sum())
        den += float((xd * xd).sum())
    info["beta_model"] = round(float(np.clip(num / den, 0.0, 1.0)), 3) if den > 0 else 0.0
    fit["beta_model"] = info["beta_model"]
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(fit, fh)
    with open(os.path.join(d_, META), "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False)
    _CACHE.pop(d_, None)
    tp = os.path.join(d_, "tlo.json")
    if os.path.exists(tp) and prev.get("a1"):
        with open(tp, encoding="utf-8") as fh:
            tlo = json.load(fh)
        base_beta = tlo.get("beta_kubel", tlo.get("beta", {}))
        tlo["beta_kubel"] = base_beta
        tlo["beta"] = {k: round(v * fit["a1"] / prev["a1"], 3) for k, v in base_beta.items()}
        with open(tp + ".part", "w", encoding="utf-8") as fh:
            json.dump(tlo, fh)
        os.replace(tp + ".part", tp)
    return fit


def base_map_raw(dat: dict, t) -> np.ndarray:
    """Tło modelu jednolitego bez zmniejszenia kontrastu i bez nadmiaru po deszczu (do dopasowania beta)."""
    wc = dat["wet"][dat["idx"][t.isoformat()]].astype(np.float32)
    cls = dat["cls"]
    return np.where(cls >= 0, wc[np.clip(cls, 0, len(wc) - 1)], np.nan)
