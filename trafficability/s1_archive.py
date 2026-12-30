"""Archiwum Sentinel-1 dla kafla i wilgotność powierzchni metodą detekcji zmian (change detection).

Krok 3 planu modułu przekraczalności (pilotaż: Puszcza Białowieska). Funkcje:
  tile_bbox(lat, lon, size_m, epsg)   -> kafel w UTM, wyrównany do siatki RES_M
  catalog(bbox_wgs, t0, t1)           -> przeloty IW/DV z Katalogu CDSE: [{"datetime", "relative_orbit", "orbit_state",
                                         "platform"}], jeden wpis na przelot (ramki sklejone)
  pick_orbit(scenes)                  -> orbita względna z największą liczbą przelotów
  fetch_scene(bbox, epsg, when, ...)  -> (vv_db, vh_db, mask) jako tablice float32 (Process API, GeoTIFF UINT16)
  scene_flags(lat, lon, datetimes)    -> mróz / śnieg w chwili przelotu (Open-Meteo, ERA5)
  references(vv_stack, usable)        -> sucha i mokra referencja per piksel (percentyle) i czułość (mokra - sucha)
  moisture_index(vv, refs)            -> 0 (najsuchszy stan w archiwum) .. 1 (najmokrzejszy), NaN tam, gdzie
                                         radar nie widzi zmian (czułość < SENSITIVITY_MIN_DB, np. zwarty las)
  open_water(vv_db, vh_db)            -> maska wody otwartej (progi robocze)

Metoda: Wagner i in. (1999), Bauer-Marschallinger i in. (2018): wilgotność względna = położenie bieżącego
VV między najsuchszym a najmokrzejszym stanem tego samego piksela, z jednej orbity względnej (ten sam kąt
padania). Dni z mrozem albo śniegiem są wyłączone z referencji, bo zamarznięta gleba wygląda w radarze jak sucha.
Wszystkie progi robocze, niekalibrowane.
"""
from __future__ import annotations

import io
import math
import os
from datetime import datetime, timedelta

import numpy as np
import requests

CATALOG_URL = "https://sh.dataspace.copernicus.eu/api/v1/catalog/1.0.0/search"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"

RES_M = 20                      # piksel archiwum (S1 GRD IW HIGH ma ok. 20 x 22 m rozdzielczości)
DB_OFFSET, DB_SCALE = 50.0, 1000.0   # zapis dB jako UINT16: (dB + 50) * 1000 -> zakres -50..15,5 dB
DRY_PCT, WET_PCT = 5, 95        # percentyle referencji (odporne na pojedyncze odstające sceny)
SENSITIVITY_MIN_DB = 2.0        # roboczo: mniejszy zakres zmian = radar nie widzi wilgotności gleby
MIN_SCENES_REF = 20             # poniżej tej liczby użytecznych scen referencje nie są liczone
SOIL_FROZEN_C = 0.5             # gleba 0-7 cm przy zamarzaniu: radar widzi lód, nie wilgotność
WATER_VV_MAX_DB = -18.0         # roboczo: gładka woda otwarta (VV)
WATER_VH_MAX_DB = -24.0         # roboczo: i VH
FROST_TEMP_C = 0.0              # temperatura powietrza w godzinie przelotu <= 0 °C -> scena wyłączona
SNOW_DEPTH_MAX_M = 0.01         # pokrywa śnieżna > 1 cm -> scena wyłączona

EVALSCRIPT = """
//VERSION=3
function setup() {
  return {input: [{bands: ["VV", "VH", "dataMask"]}],
          output: {bands: 3, sampleType: "UINT16"}};
}
function enc(lin) {
  if (!(lin > 0)) return 0;
  var db = 10 * Math.log(lin) / Math.LN10;
  return Math.max(1, Math.min(65535, Math.round((db + 50) * 1000)));
}
function evaluatePixel(s) {
  return [enc(s.VV), enc(s.VH), s.dataMask];
}
"""


def tile_bbox(lat: float, lon: float, size_m: float = 10000, epsg: int | None = None) -> tuple:
    """(bbox [x0, y0, x1, y1] w UTM, epsg, bbox w WGS84). Strefa UTM z długości geograficznej."""
    from pyproj import Transformer
    epsg = epsg or (32600 + int((lon + 180) // 6) + 1)
    to = Transformer.from_crs(4326, epsg, always_xy=True)
    x, y = to.transform(lon, lat)
    half = size_m / 2
    x0, y0 = round((x - half) / RES_M) * RES_M, round((y - half) / RES_M) * RES_M
    bbox = [x0, y0, x0 + size_m, y0 + size_m]
    back = Transformer.from_crs(epsg, 4326, always_xy=True)
    lo, la = back.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
    return bbox, epsg, [min(lo), min(la), max(lo), max(la)]


def catalog(bbox_wgs: list, t0: str, t1: str, token: str) -> list:
    """Przeloty IW z polaryzacją VV+VH nad bboxem. Ramki tego samego przelotu (kilka sekund różnicy) łączone."""
    feats, nxt = [], None
    while True:
        body = {"bbox": bbox_wgs, "datetime": f"{t0}T00:00:00Z/{t1}T23:59:59Z", "collections": ["sentinel-1-grd"],
                "limit": 100, "filter": "sar:instrument_mode='IW'"}
        if nxt:
            body["next"] = nxt
        r = requests.post(CATALOG_URL, json=body, headers={"Authorization": f"Bearer {token}"}, timeout=60)
        r.raise_for_status()
        j = r.json()
        feats += j.get("features", [])
        nxt = j.get("context", {}).get("next")
        if not nxt:
            break
    passes = {}
    for f in feats:
        p = f["properties"]
        if p.get("s1:polarization") != "DV":
            continue
        t = datetime.fromisoformat(p["datetime"].replace("Z", "+00:00"))
        key = (p["sat:relative_orbit"], p.get("platform"), t.strftime("%Y-%m-%d"))
        old = passes.get(key)
        if old is None or t < old["datetime"]:
            passes[key] = {"datetime": t, "relative_orbit": p["sat:relative_orbit"],
                           "orbit_state": p["sat:orbit_state"], "platform": p.get("platform")}
    return sorted(passes.values(), key=lambda s: s["datetime"])


def pick_orbit(scenes: list) -> int:
    from collections import Counter
    return Counter(s["relative_orbit"] for s in scenes).most_common(1)[0][0]


def decode(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    return np.where(a > 0, a / DB_SCALE - DB_OFFSET, np.nan).astype(np.float32)


STRIP_MB = 64    # pamięć jednego pasa stosu scen; liczenie pasa zużywa ok. 5x tyle (sortowanie, kopie)


def strip_rows(n_scenes: int, width: int, bands: int = 1) -> int:
    return max(8, int(STRIP_MB * 2 ** 20 / max(1, n_scenes * width * 4 * bands)))


def strip_stats(files: list, bands: tuple, fn, shape: tuple) -> dict:
    """Statystyki po pikselach ze stosu scen liczone pasami wierszy, bez trzymania całego archiwum w pamięci
    (obszar 44 x 33 km: 149 scen x 2 pasma = 4 GB jako float32). fn(dict pasmo -> stos (sceny, wiersze, kolumny))
    zwraca dict nazw -> tablice 2D pasa; wynik sklejony do pełnego kształtu.
    Gdy archiwum nie mieści się w jednym pasie, sceny są raz rozpakowane do tymczasowego pliku (uint16) i czytane
    pasami zwykłym odczytem, bez mapowania pliku w pamięć: rozpakowanie sceny na każdy pas trwało 10 razy dłużej."""
    import shutil
    import tempfile
    h, w = shape
    n = len(files)
    step = strip_rows(n, w, len(bands))
    tmp, paths = None, None
    if step < h:
        need = n * h * w * 2 * len(bands)
        base = os.environ.get("TERRAIN_TMP") or tempfile.gettempdir()
        if shutil.disk_usage(base).free > need * 1.2:
            tmp = tempfile.mkdtemp(prefix="stos_", dir=base)
            paths = {b: os.path.join(tmp, f"{b}.bin") for b in bands}
            fhs = {b: open(paths[b], "wb") for b in bands}
            try:
                for f in files:
                    z = np.load(f)
                    for b in bands:
                        np.ascontiguousarray(z[b], dtype=np.uint16).tofile(fhs[b])
            finally:
                for fh in fhs.values():
                    fh.close()
    out: dict = {}
    try:
        for r0 in range(0, h, step):
            sl = slice(r0, min(h, r0 + step))
            rows = sl.stop - r0
            st = {b: np.empty((n, rows, w), np.float32) for b in bands}
            if paths is not None:
                for b in bands:
                    with open(paths[b], "rb") as fh:
                        for i in range(n):
                            fh.seek((i * h * w + r0 * w) * 2)
                            st[b][i] = decode(np.fromfile(fh, np.uint16, rows * w).reshape(rows, w))
            else:   # brak miejsca na dysku: każda scena rozpakowana na każdy pas (wolniej, ta sama pamięć)
                for i, f in enumerate(files):
                    z = np.load(f)
                    for b in bands:
                        st[b][i] = decode(z[b][sl])
            res = fn(st)
            del st
            for k, v in res.items():
                if k not in out:
                    out[k] = np.empty((h,) + v.shape[1:], v.dtype)
                out[k][sl] = v
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    return out


def fetch_scene(bbox: list, epsg: int, when: datetime, orbit_state: str, token: str,
                window_min: int = 10, timeout: int = 120) -> tuple:
    """Jedna scena (przelot) jako (vv_db, vh_db, mask). Okno czasowe ±window_min wokół przelotu skleja ramki."""
    import rasterio
    w = int((bbox[2] - bbox[0]) / RES_M)
    h = int((bbox[3] - bbox[1]) / RES_M)
    t0 = (when - timedelta(minutes=window_min)).strftime("%Y-%m-%dT%H:%M:%SZ")
    t1 = (when + timedelta(minutes=window_min)).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "input": {
            "bounds": {"bbox": bbox, "properties": {"crs": f"http://www.opengis.net/def/crs/EPSG/0/{epsg}"}},
            "data": [{"type": "sentinel-1-grd",
                      "dataFilter": {"timeRange": {"from": t0, "to": t1}, "acquisitionMode": "IW",
                                     "polarization": "DV", "resolution": "HIGH",
                                     "orbitDirection": orbit_state.upper()},
                      "processing": {"orthorectify": True, "demInstance": "COPERNICUS_30",
                                     "backCoeff": "SIGMA0_ELLIPSOID",
                                     "speckleFilter": {"type": "LEE", "windowSizeX": 5, "windowSizeY": 5}}}]},
        "output": {"width": w, "height": h, "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}]},
        "evalscript": EVALSCRIPT,
    }
    r = requests.post(PROCESS_URL, json=payload, timeout=timeout,
                      headers={"Authorization": f"Bearer {token}", "Accept": "image/tiff"})
    if r.status_code != 200:
        raise RuntimeError(f"Process API {r.status_code}: {r.text[:300]}")
    with rasterio.open(io.BytesIO(r.content)) as ds:
        a = ds.read()
    return decode(a[0]), decode(a[1]), a[2].astype(bool)


def scene_flags(lat: float, lon: float, datetimes: list, om_get=None) -> list:
    """Dla każdej chwili przelotu: {"temp_c", "snow_m", "soil_temp_c", "usable"}; użyteczna = bez mrozu w powietrzu,
    bez zamarzniętej gleby (0-7 cm, ERA5-Land) i bez śniegu. Gleba przy 0 °C psuje scenę mimo dodatniej temperatury
    powietrza (Barycz: 3 takie sceny zimą, AUC z mokradłami 0,14)."""
    if om_get is None:
        import weather
        om_get = weather.om_get
    if not datetimes:
        return []
    d0 = min(datetimes).strftime("%Y-%m-%d")
    d1 = max(datetimes).strftime("%Y-%m-%d")
    params = {"latitude": round(lat, 2), "longitude": round(lon, 2), "start_date": d0, "end_date": d1,
              "hourly": "temperature_2m,snow_depth,soil_temperature_0_to_7cm", "timezone": "UTC"}
    hourly = om_get("archive", params, 30 * 24 * 3600).get("hourly", {})
    idx = {t: i for i, t in enumerate(hourly.get("time") or [])}
    temps, snows = hourly.get("temperature_2m") or [], hourly.get("snow_depth") or []
    soils = hourly.get("soil_temperature_0_to_7cm") or []
    out = []
    for dt in datetimes:
        key = (dt + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:00")
        i = idx.get(key)
        t = temps[i] if i is not None and i < len(temps) else None
        s = snows[i] if i is not None and i < len(snows) else None
        g = soils[i] if i is not None and i < len(soils) else None
        frozen = (t is not None and t <= FROST_TEMP_C) or (g is not None and g <= SOIL_FROZEN_C)
        snow = s is not None and s > SNOW_DEPTH_MAX_M
        out.append({"temp_c": t, "snow_m": s, "soil_temp_c": g, "usable": (t is not None) and not frozen and not snow})
    return out


def _nan_percentiles(st: np.ndarray, qs) -> list:
    """Percentyle wzdłuż osi 0 z pominięciem NaN (najbliższy rząd), przez jedno sortowanie: wielokrotnie
    szybsze niż np.nanpercentile na stosie setek scen."""
    srt = np.sort(np.where(np.isfinite(st), st, np.inf), axis=0)
    n = np.isfinite(st).sum(axis=0)
    out = []
    for q in qs:
        idx = np.clip(np.round(q / 100.0 * (n - 1)), 0, max(st.shape[0] - 1, 0)).astype(np.int64)
        v = np.take_along_axis(srt, idx[None], axis=0)[0]
        out.append(np.where(n > 0, v, np.nan))
    return out


def references(vv_stack: np.ndarray, usable) -> dict:
    """vv_stack (sceny, y, x) w dB, usable: maska scen. Sucha = p5, mokra = p95 VV per piksel; czułość = różnica."""
    st = vv_stack[np.asarray(usable, dtype=bool)]
    n = np.sum(np.isfinite(st), axis=0)
    dry, wet = _nan_percentiles(st, (DRY_PCT, WET_PCT))
    ok = n >= MIN_SCENES_REF
    dry, wet = np.where(ok, dry, np.nan), np.where(ok, wet, np.nan)
    return {"dry_db": dry.astype(np.float32), "wet_db": wet.astype(np.float32),
            "sensitivity_db": (wet - dry).astype(np.float32), "n_scenes": n.astype(np.int16)}


def moisture_index(vv_db: np.ndarray, refs: dict) -> np.ndarray:
    """0..1 względem referencji piksela; NaN tam, gdzie czułość < SENSITIVITY_MIN_DB albo brak referencji."""
    sens = refs["sensitivity_db"]
    with np.errstate(all="ignore"):
        m = (vv_db - refs["dry_db"]) / sens
    m = np.clip(m, 0.0, 1.0)
    return np.where(np.isfinite(sens) & (sens >= SENSITIVITY_MIN_DB), m, np.nan).astype(np.float32)


def open_water(vv_db: np.ndarray, vh_db: np.ndarray) -> np.ndarray:
    return (vv_db < WATER_VV_MAX_DB) & (vh_db < WATER_VH_MAX_DB)


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Próg Otsu (dwie klasy) dla wartości skończonych."""
    v = values[np.isfinite(values)]
    hist, edges = np.histogram(v, bins=bins)
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * mids) / np.maximum(w0, 1)
    m1 = (np.sum(hist * mids) - np.cumsum(hist * mids)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(mids[int(np.argmax(between))])


def forest_mask_from_vh(summer_vh_median_db: np.ndarray, smooth_px: int = 2, exclude=None) -> tuple:
    """Tymczasowa maska lasu z radaru: latem korony dają silne rozpraszanie objętościowe (wysokie VH).
    Próg z metody Otsu na kaflu (nie na sztywno), mapa wygładzona oknem (2*smooth_px+1). exclude: piksele pominięte
    przy progu i w masce (woda: bez tego Otsu dzieli kafel na wodę i ląd — dolina Baryczy: 87% "lasu" zamiast 60%,
    WorldCover 57%). Zwraca (maska, próg_dB)."""
    sm = box_mean(summer_vh_median_db, smooth_px)
    if exclude is not None:
        sm = np.where(exclude, np.nan, sm)
    thr = otsu_threshold(sm)
    return (sm >= thr), thr


def permanent_water(vv: np.ndarray, vh: np.ndarray, min_fraction: float = 0.5) -> np.ndarray:
    """Woda stała: gładka tafla (open_water) w co najmniej min_fraction użytecznych scen."""
    return np.nanmean(open_water(vv, vh).astype(np.float32), axis=0) >= min_fraction


def box_mean(a: np.ndarray, r: int) -> np.ndarray:
    """Średnia w oknie (2r+1)x(2r+1) z pominięciem NaN (tablica sum skumulowanych)."""
    if r <= 0:
        return a.astype(np.float32)
    f = np.where(np.isfinite(a), a, 0.0).astype(np.float64)
    c = np.isfinite(a).astype(np.float64)
    def win(x):
        p = np.pad(x, ((r + 1, r), (r + 1, r)))
        cs = p.cumsum(0).cumsum(1)
        k = 2 * r + 1
        return cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]
    n = win(c)
    with np.errstate(all="ignore"):
        return np.where(n > 0, win(f) / n, np.nan).astype(np.float32)


# ---------------------------------------------------------------- pamięć indeksu wilgotności
MI_DIR = "indeks"            # indeks wilgotności scen (uint8, 1/250; 255 = brak) - wspólny dla walidacji, barier, map
MI_SCALE = 250.0


def _refs_tag(area_dir: str) -> str:
    return "_".join(str(int(os.path.getmtime(os.path.join(area_dir, f)))) if os.path.exists(os.path.join(area_dir, f))
                    else "0" for f in ("dry_db.npy", "wet_db.npy", "sens_db.npy"))


def scene_mi(area_dir: str, scene: str, refs: dict | None = None, radius: int = 2) -> np.ndarray:
    """Indeks wilgotności sceny po uśrednieniu w oknie (jak w area.analyse), z pamięci podręcznej. Pamięć czyszczona,
    gdy zmienią się referencje suche/mokre. Zysk: każda scena dekodowana raz zamiast przy każdej walidacji i historii."""
    scene = scene.isoformat() if hasattr(scene, "isoformat") else str(scene)[:10]
    d = os.path.join(area_dir, MI_DIR)
    tag = f"{_refs_tag(area_dir)}_r{radius}"
    tp = os.path.join(d, "_tag.txt")
    os.makedirs(d, exist_ok=True)
    old = open(tp, encoding="utf-8").read().strip() if os.path.exists(tp) else None
    if old != tag:
        for f in os.listdir(d):
            if f.endswith(".npy"):
                os.remove(os.path.join(d, f))
        with open(tp, "w", encoding="utf-8") as fh:
            fh.write(tag)
    p = os.path.join(d, f"{scene}.npy")
    if os.path.exists(p):
        a = np.load(p)
        return np.where(a == 255, np.nan, a / MI_SCALE).astype(np.float32)
    if refs is None:
        refs = {"dry_db": np.load(os.path.join(area_dir, "dry_db.npy")),
                "wet_db": np.load(os.path.join(area_dir, "wet_db.npy")),
                "sensitivity_db": np.load(os.path.join(area_dir, "sens_db.npy"))}
    z = np.load(os.path.join(area_dir, "scenes", f"{scene}.npz"))
    mi = box_mean(moisture_index(decode(z["vv"]), refs), radius)
    enc = np.where(np.isfinite(mi), np.clip(np.round(mi * MI_SCALE), 0, 254), 255).astype(np.uint8)
    tmp = p + ".part.npy"
    np.save(tmp, enc)
    os.replace(tmp, p)
    return np.where(enc == 255, np.nan, enc / MI_SCALE).astype(np.float32)
