"""Roślinność w lesie: wysokość koron (Meta/WRI, 1 m) -> klasa drzewostanu -> co może przez nią przejechać.

Radar nie odróżnia starego drzewostanu od młodnika ani od luki w koronach, więc dotąd cały las był NO-GO poza drogami.
Tu dzielimy piksele lasu (20 m) na klasy z modelu wysokości koron:
  0 luka      ≥ 60% powierzchni piksela z koronami poniżej 2,5 m (polana, zrąb, dukt szerszy niż kilka metrów)
  1 niski     średnia wysokość < 4 m (uprawa leśna, podrost, zarośla)
  2 młodnik   4-12 m (gęste, cienkie pnie)
  3 drzewostan ≥ 12 m (grube pnie)
na poziomie drzewostanu, nie pojedynczego piksela: wysokość i luki wygładzone oknem 60 m (mediana), a płaty klas 0-2
mniejsze niż 1 ha liczone jako drzewostan. Bez tego pojedyncze piksele w starym lesie (cienie, nierówne korony)
dawały 22% "młodnika" w Puszczy, w większości w okruchach. Model wysokości zaniża wysokie drzewa (w Puszczy 99. centyl
22 m), więc progi są niskie celowo, a wątpliwe przypadki idą do drzewostanu (NO-GO).
i dla każdego pojazdu określamy, co z tego może przejechać (VEG_RULE). Reguły są ROBOCZE, z ogólnej wiedzy o
pokonywaniu roślinności (pojazd gąsienicowy 40-70 t łamie drzewa do ok. 15-20 cm pierśnicy, kołowe nie łamią
niczego, a między grubymi pniami nie ma miejsca na przejazd). Nie ma tu danych o gęstości pni ani pierśnicy.
Wysokość koron to model z 2018-2020 (wycinki i odnowienia od tego czasu nie są widoczne).

Dane, w kolejności pierwszeństwa:
  1. LiDAR GUGiK: NMPT 1 m (skaning laserowy, arkusze ASCII z opendata.geoportal.gov.pl, indeks z WFS) minus NMT
     5 m z dem.py -> wysokość koron. Pomiar, nie model; najnowszy rok dla każdego arkusza. Pobranie ok. 40 MB
     na arkusz (ok. 2 x 2,5 km), więc dla 10 x 10 km kilkanaście-kilkadziesiąt minut w tle. Arkusz po pobraniu
     zamieniamy na GeoTIFF 2 m w decymetrach (int16, deflate; ok. 3-6 MB zamiast 40) i kasujemy surowy plik: _nmpt/.
     Dwa kanały: 1 = średnia z 1 m (do klas drzewostanu), 2 = minimum z 1 m (zachowuje wąskie luki w koronach,
     np. dukty 3-5 m: przy samej średniej 2 m widać tylko ok. 28% znanych duktów, przy 1 m ok. 97%).
     Starsze arkusze (KRON86) bywają w XYZ w zipie; czytamy je przez GDAL, a gdy się nie da, pomijamy.
  2. Meta & WRI High Resolution Canopy Height Maps (CC BY 4.0, model 2018-2020), kafle COG z S3 przez GDAL
     /vsicurl: szybko, ale zaniża wysokie drzewa. Uzupełnia miejsca bez LiDAR-u.
Siatka 4 m agregowana do 20 m. Wynik: <obszar>/roslinnosc.npz (wysokość, luki, źródło piksela), klasy przy odczycie.
"""
from __future__ import annotations

import logging
import math
import os

import numpy as np

log = logging.getLogger("trafficability.vegetation")

NMPT_WFS = ("https://mapy.geoportal.gov.pl/wss/service/PZGIK/NumerycznyModelPokryciaTerenuEVRF2007/WFS/Skorowidze",
            "https://mapy.geoportal.gov.pl/wss/service/PZGIK/NumerycznyModelPokryciaTerenuKRON86/WFS/Skorowidze")
NMPT_YEARS = (range(2026, 2018, -1), range(2019, 1999, -1))
SOURCE_LIDAR = "NMPT 1 m z lotniczego skaningu laserowego, GUGiK (geoportal.gov.pl)"
SRC_NONE, SRC_META, SRC_LIDAR = 0, 1, 2
CHM_URL = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/{q}.tif"
SOURCE = "Meta & WRI High Resolution Canopy Height Maps (CC BY 4.0)"
CLASSES = {0: "luka w koronach", 1: "niska roślinność (uprawa, podrost)", 2: "młodnik", 3: "drzewostan"}
GAP_H, GAP_SHARE, LOW_H, YOUNG_H = 2.5, 0.6, 4.0, 12.0
READ_RES_M = 4.0
# na klasę (luka, niski, młodnik, drzewostan): None = decyduje gleba, 1 = co najmniej CAUTION, 2 = NO-GO
VEG_RULE = {
    "osobowy":            (None, 2, 2, 2),
    "ciezarowy_drogowy":  (None, 2, 2, 2),
    "terenowy":           (None, 1, 2, 2),
    "ciezarowy_terenowy": (None, 1, 2, 2),
    "gasienicowy_lekki":  (None, 1, 2, 2),
    "gasienicowy_ciezki": (None, None, 1, 2),
}
RULE_TEXT = {None: "decyduje nośność gruntu", 1: "przejazd z trudem (CAUTION)", 2: "nieprzejezdne (NO-GO)"}


def quadkeys(bbox_wgs, z: int = 9) -> list:
    """Kafle (quadkey, zoom 9) pokrywające prostokąt WGS84."""
    lo, la, hi, ha = bbox_wgs
    n = 2 ** z

    def xy(lon, lat):
        x = int((lon + 180) / 360 * n)
        y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
        return min(max(x, 0), n - 1), min(max(y, 0), n - 1)
    x0, y1 = xy(lo, la)
    x1, y0 = xy(hi, ha)
    out = []
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            out.append("".join(str(((x >> i) & 1) + 2 * ((y >> i) & 1)) for i in range(z - 1, -1, -1)))
    return out


def classify(h_mean: np.ndarray, gap_share: np.ndarray) -> np.ndarray:
    k = np.full(h_mean.shape, -1, np.int8)
    ok = np.isfinite(h_mean)
    k[ok & (h_mean >= YOUNG_H)] = 3
    k[ok & (h_mean < YOUNG_H)] = 2
    k[ok & (h_mean < LOW_H)] = 1
    k[ok & (gap_share >= GAP_SHARE)] = 0
    return k


def aggregate(fine: np.ndarray, f: int) -> tuple:
    """Siatka drobna (f x f pikseli na piksel obszaru) -> (średnia wysokość, udział luk)."""
    h, w = fine.shape[0] // f, fine.shape[1] // f
    b = fine[:h * f, :w * f].reshape(h, f, w, f)
    valid = np.isfinite(b)
    cnt = valid.sum(axis=(1, 3))
    with np.errstate(invalid="ignore"):
        mean = np.where(cnt > 0, np.nansum(b, axis=(1, 3)) / np.maximum(cnt, 1), np.nan)
        gap = np.where(cnt > 0, ((b < GAP_H) & valid).sum(axis=(1, 3)) / np.maximum(cnt, 1), np.nan)
    return mean.astype(np.float32), gap.astype(np.float32)


def fetch_chm(bbox, epsg: int, shape) -> np.ndarray:
    """Wysokość koron na siatce READ_RES_M (krotność siatki obszaru), NaN bez danych."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.vrt import WarpedVRT
    from pyproj import Transformer
    h, w = shape
    x0, y0, x1, y1 = bbox
    f = max(1, int(round((x1 - x0) / w / READ_RES_M)))
    H, W = h * f, w * f
    tf = from_bounds(x0, y0, x1, y1, W, H)
    lo, la = Transformer.from_crs(epsg, 4326, always_xy=True).transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    out = np.full((H, W), np.nan, np.float32)
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
               GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", VSI_CACHE="TRUE",
               GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2")
    with rasterio.Env(**env):
        for q in quadkeys((min(lo), min(la), max(lo), max(la))):
            try:
                with rasterio.open("/vsicurl/" + CHM_URL.format(q=q)) as src, \
                        WarpedVRT(src, crs=f"EPSG:{epsg}", transform=tf, width=W, height=H,
                                  resampling=Resampling.average, nodata=255, src_nodata=255) as vrt:
                    a = vrt.read(1).astype(np.float32)
            except Exception as e:                # kafel poza zasięgiem danych albo błąd sieci
                log.warning("CHM %s: %s", q, e)
                continue
            a[(a < 0) | (a > 80)] = np.nan
            out = np.where(np.isnan(out), a, out)
    return out, f


def nmpt_sheets(bbox_wgs, get=None) -> list:
    """[(rok, godło, url)] arkuszy NMPT 1 m z LiDAR-u przecinających prostokąt; dla każdego godła najnowszy rok."""
    import re
    import requests
    from pyproj import Transformer
    get = get or (lambda url, params: requests.get(url, params=params, timeout=120))
    t = Transformer.from_crs(4326, 2180, always_xy=True)
    lo, la, hi, ha = bbox_wgs
    xs, ys = t.transform([lo, hi, lo, hi], [la, la, ha, ha])
    best = {}
    for url, years in zip(NMPT_WFS, NMPT_YEARS):
        for y in years:
            q = {"SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature", "TYPENAMES": f"gugik:SkorowidzNMPT{y}",
                 "BBOX": f"{min(ys)},{min(xs)},{max(ys)},{max(xs)},urn:ogc:def:crs:EPSG::2180", "COUNT": "2000"}
            try:
                txt = get(url, q).text
            except Exception as e:
                log.warning("WFS NMPT %s: %s", y, e)
                continue
            for f in txt.split(f"<gugik:SkorowidzNMPT{y}")[1:]:
                g = re.search(r"<gugik:godlo>([^<]+)", f)
                u = re.search(r"<gugik:url_do_pobrania>([^<]+)", f)
                src = re.search(r"<gugik:zrodlo_danych>([^<]+)", f)
                res = re.search(r"<gugik:char_przestrz>([^<]+)", f)
                if not (g and u) or (src and "laser" not in src.group(1).lower()):
                    continue
                if res and not res.group(1).strip().startswith("1"):
                    continue
                if g.group(1) not in best or best[g.group(1)][0] < y:
                    best[g.group(1)] = (y, g.group(1), u.group(1).strip())
    return sorted(best.values(), key=lambda x: x[1])


COMPACT_RES_M = 2.0


def _open_raw(path: str):
    """Ścieżka GDAL do surowego arkusza (ASC albo XYZ w zipie)."""
    if path.lower().endswith(".zip"):
        import zipfile
        with zipfile.ZipFile(path) as z:
            inner = [n for n in z.namelist() if n.lower().endswith((".xyz", ".asc", ".txt", ".tif"))]
        if not inner:
            raise ValueError("pusty zip")
        return f"/vsizip/{path}/{inner[0]}"
    return path


def _xyz_grid(raw: str, res: float = 1.0):
    """XYZ (nieposortowany, w zipie) -> (siatka, transform). GDAL czyta tylko posortowane XYZ."""
    import io
    import zipfile
    from rasterio.transform import from_origin
    with zipfile.ZipFile(raw) as z:
        name = [n for n in z.namelist() if n.lower().endswith((".xyz", ".txt"))][0]
        data = z.read(name)
    try:
        import pandas as pd
        xyz = pd.read_csv(io.BytesIO(data), sep=r"[\s,;]+", header=None, engine="c" if b"," not in data[:200] else "python",
                          usecols=[0, 1, 2]).to_numpy(np.float64)
    except Exception:
        xyz = np.loadtxt(io.BytesIO(data), usecols=(0, 1, 2))
    x, y, zv = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    x0, y1 = x.min() - res / 2, y.max() + res / 2
    c = np.round((x - x0 - res / 2) / res).astype(int)
    r = np.round((y1 - res / 2 - y) / res).astype(int)
    g = np.full((r.max() + 1, c.max() + 1), np.nan, np.float32)
    g[r, c] = zv
    return g, from_origin(x0, y1, res, res)


def compact(raw: str, out: str) -> str:
    """Surowy arkusz NMPT 1 m -> GeoTIFF 2 m, int16 w decymetrach, EPSG:2180; kanał 1 średnia, kanał 2 minimum."""
    try:
        g, tf0 = _read_gdal_full(raw)
    except Exception as e:
        if not raw.lower().endswith(".zip"):
            raise
        log.info("XYZ przez numpy (%s)", e)
        g, tf0 = _xyz_grid(raw)
    f = max(1, int(round(COMPACT_RES_M / abs(tf0.a))))
    h, w = g.shape[0] // f, g.shape[1] // f
    b = g[:h * f, :w * f].reshape(h, f, w, f)
    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(b, axis=(1, 3))
        mn = np.nanmin(b, axis=(1, 3))
    tf = tf0 * tf0.scale(f, f)
    return _write_dm([np.ma.masked_invalid(mean), np.ma.masked_invalid(mn)], tf, out)


def _read_gdal_full(raw: str):
    import rasterio
    with rasterio.open(_open_raw(raw)) as src:
        a = src.read(1, masked=True).astype(np.float32).filled(np.nan)
        return a, src.transform


def _write_dm(bands, tf, out: str) -> str:
    import rasterio
    if not isinstance(bands, (list, tuple)):
        bands = [bands]
    h, w = bands[0].shape
    tmp = out + ".tmp.tif"
    with rasterio.open(tmp, "w", driver="GTiff", width=w, height=h, count=len(bands), dtype="int16", crs="EPSG:2180",
                       transform=tf, nodata=-32768, compress="deflate", predictor=2) as dst:
        for i, a in enumerate(bands, 1):
            dm = np.where(np.ma.getmaskarray(a) | ~np.isfinite(a.filled(np.nan)), -32768,
                          np.clip(np.round(a.filled(0) * 10), -32767, 32767)).astype(np.int16)
            dst.write(dm, i)
    os.replace(tmp, out)
    return out


def sheet_file(url: str, cache: str, get=None, need_min: bool = False) -> str | None:
    """Arkusz NMPT w pamięci podręcznej (zwarty GeoTIFF); pobiera i zamienia, gdy go nie ma. need_min: wymaga
    kanału minimum (starsze pliki mają tylko średnią: pobieramy je ponownie)."""
    base = os.path.basename(url)
    out = os.path.join(cache, base.split(".")[0] + ".tif")
    if os.path.exists(out):
        if not need_min:
            return out
        import rasterio
        with rasterio.open(out) as src:
            if src.count >= 2:
                return out
    raw = _download(url, os.path.join(cache, base), get)
    if raw is None:
        return None
    try:
        compact(raw, out)
    except Exception as e:
        log.warning("NMPT %s nieczytelny: %s", base, e)
        return None
    finally:
        try:
            os.remove(raw)
        except OSError:
            pass
    return out


def _download(url: str, path: str, get=None):
    import requests
    if os.path.exists(path):
        return path
    tmp = path + ".part"
    for k in range(3):
        try:
            with requests.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            os.replace(tmp, path)
            return path
        except Exception as e:
            log.warning("NMPT %s (próba %d): %s", url, k + 1, e)
    return None


def fetch_lidar(area_id: str, shape, progress=None, sheets=None) -> tuple:
    """Wysokość koron z NMPT LiDAR - NMT na siatce 4 m obszaru (NaN bez arkusza). (siatka, krotność, rok min, rok max)."""
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject
    from trafficability import area, dem
    m = area.load(area_id)
    h, w = shape
    x0, y0, x1, y1 = m["bbox"]
    f = max(1, int(round((x1 - x0) / w / READ_RES_M)))
    H, W = h * f, w * f
    dst_tf = from_bounds(x0, y0, x1, y1, W, H)
    sheets = sheets if sheets is not None else nmpt_sheets(m["bbox_wgs"])
    if not sheets:
        return None, f, None, None
    z5, b5 = dem.fetch_2180(m["bbox_wgs"], cache_dir=os.path.join(area.TERRAIN_DIR, "_nmt"))
    out = np.full((H, W), np.nan, np.float32)
    cache = os.path.join(area.TERRAIN_DIR, "_nmpt")
    os.makedirs(cache, exist_ok=True)
    years = []
    for i, (yr, godlo, url) in enumerate(sheets):
        if progress:
            progress(f"LiDAR (NMPT): arkusz {i + 1}/{len(sheets)}")
        path = sheet_file(url, cache)
        if path is None:
            continue
        with rasterio.open(path) as src:
            raw = src.read(1)
            stf = src.transform
            dsm = np.where(raw == src.nodata, np.nan, raw.astype(np.float32) / 10.0) if src.dtypes[0] == "int16" \
                else np.where(raw == src.nodata, np.nan, raw.astype(np.float32))
        # NMT 5 m w punktach środków pikseli arkusza (najbliższy sąsiad wystarcza do progów 2,5 / 4 / 12 m)
        rows, cols = dsm.shape
        xs = stf.c + (np.arange(cols) + 0.5) * stf.a
        ys = stf.f + (np.arange(rows) + 0.5) * stf.e
        ci = np.clip(((xs - b5[0]) / dem.RES_M).astype(int), 0, z5.shape[1] - 1)
        ri = np.clip(((b5[3] - ys) / dem.RES_M).astype(int), 0, z5.shape[0] - 1)
        dtm = z5[np.ix_(ri, ci)]
        chm = np.clip(dsm - dtm, 0, 80)
        part = np.full((H, W), np.nan, np.float32)
        reproject(np.nan_to_num(chm, nan=-9999).astype(np.float32), part, src_transform=stf, src_crs="EPSG:2180",
                  src_nodata=-9999, dst_transform=dst_tf, dst_crs=f"EPSG:{m['epsg']}", dst_nodata=np.nan,
                  resampling=Resampling.average)
        out = np.where(np.isnan(out), part, out)
        years.append(yr)
    return out, f, (min(years) if years else None), (max(years) if years else None)


STAND_WINDOW_PX = 3                 # 60 m przy pikselu 20 m
STAND_MIN_PX = 25                   # 1 ha


def stand_level(h_mean: np.ndarray, gap_share: np.ndarray) -> np.ndarray:
    """Klasy na poziomie drzewostanu: wygładzenie i usunięcie płatów klas 0-2 mniejszych niż 1 ha."""
    from scipy import ndimage as ndi
    nodata = ~np.isfinite(h_mean)
    hs = ndi.median_filter(np.nan_to_num(h_mean, nan=0.0), size=STAND_WINDOW_PX)
    gs = ndi.uniform_filter(np.nan_to_num(gap_share, nan=0.0), size=STAND_WINDOW_PX)
    k = classify(np.where(nodata, np.nan, hs).astype(np.float32), gs.astype(np.float32))
    for c in (0, 1, 2):
        m = k == c
        lab, n = ndi.label(m)
        if n:
            sizes = ndi.sum(m, lab, range(1, n + 1))
            k[m & ~np.isin(lab, 1 + np.flatnonzero(sizes >= STAND_MIN_PX))] = 3
    return k


_CACHE: dict = {}


def load(area_id: str) -> dict | None:
    """Wysokość, luki i klasy (liczone przy odczycie z surowych danych, więc zmiana progów nie wymaga pobierania)."""
    from trafficability import area
    p = os.path.join(area._dir(area_id), "roslinnosc.npz")
    if not os.path.exists(p):
        return None
    key = (p, os.path.getmtime(p))
    if key not in _CACHE:
        z = np.load(p)
        veg = {k: z[k] for k in z.files}
        veg["klasa"] = stand_level(veg["wysokosc"].astype(np.float32), veg["luki"].astype(np.float32))
        _CACHE.clear()
        _CACHE[key] = veg
    return _CACHE[key]


def ensure(area_id: str, progress=None, lidar: bool = False) -> dict | None:
    """Klasy roślinności obszaru. Bez pliku: model Meta/WRI (szybko). lidar=True: dodatkowo nadpisuje go pomiarem
    LiDAR GUGiK tam, gdzie są arkusze (długo; wołać w tle). None, gdy nie ma żadnych danych."""
    from trafficability import area
    d = area._dir(area_id)
    p = os.path.join(d, "roslinnosc.npz")
    veg = load(area_id)
    if veg is not None and (not lidar or int(veg.get("lidar_pct", 0)) > 0 or veg.get("lidar_brak")):
        return veg
    try:
        m = area.load(area_id)
        shape = np.load(os.path.join(d, "forest.npy")).shape
        if veg is None:
            if progress:
                progress("wysokość koron (Meta/WRI)")
            fine, f = fetch_chm(m["bbox"], int(m["epsg"]), shape)
            src = np.where(np.isfinite(fine), SRC_META, SRC_NONE).astype(np.uint8)
        else:
            fine, f, src = None, None, None
        out = {}
        if lidar:
            lf, f2, y0, y1 = fetch_lidar(area_id, shape, progress)
            if lf is not None and np.isfinite(lf).any():
                if fine is None:                       # Meta już jest w pliku: odtwarzamy jego siatkę z zapisu 20 m
                    mean, gap = veg["wysokosc"].astype(np.float32), veg["luki"].astype(np.float32)
                    srcm = veg.get("zrodlo", np.where(np.isfinite(mean), SRC_META, SRC_NONE)).astype(np.uint8)
                    lm, lg = aggregate(lf, f2)
                    ok = np.isfinite(lm)
                    mean, gap = np.where(ok, lm, mean), np.where(ok, lg, gap)
                    srcm = np.where(ok, SRC_LIDAR, srcm).astype(np.uint8)
                else:
                    ok = np.isfinite(lf)
                    fine = np.where(ok, lf, fine)
                    src = np.where(ok, SRC_LIDAR, src).astype(np.uint8)
                out["lidar_lata"] = np.array([y0, y1], np.int16)
            else:
                out["lidar_brak"] = np.array(1, np.int8)   # nie próbujemy ponownie przy każdym wywołaniu
        if fine is not None:
            if not np.isfinite(fine).any():
                return None
            mean, gap = aggregate(fine, f)
            fs = src.reshape(mean.shape[0], f, mean.shape[1], f).max(axis=(1, 3))
            srcm = fs.astype(np.uint8)
        elif "lidar_lata" not in out:
            mean, gap = veg["wysokosc"].astype(np.float32), veg["luki"].astype(np.float32)
            srcm = veg.get("zrodlo", np.where(np.isfinite(mean), SRC_META, SRC_NONE)).astype(np.uint8)
        out.update({"wysokosc": mean.astype(np.float16), "luki": gap.astype(np.float16), "zrodlo": srcm,
                    "lidar_pct": np.array(round(float((srcm == SRC_LIDAR).mean() * 100)), np.int16)})
    except Exception as e:
        log.warning("roślinność niedostępna dla %s: %s", area_id, e)
        return veg
    tmp = p + ".tmp.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, p)
    return load(area_id)


def apply(area_id: str, category: str, st: np.ndarray, forest: np.ndarray, water: np.ndarray | None = None,
          veg: dict | None = None):
    """(status, blokada): status piksela lasu wg klasy roślinności i gruntu, -1 gdzie las nieprzejezdny;
    blokada = piksele lasu bez wjazdu poza drogą. Bez danych o roślinności: cały las zablokowany (jak dotąd)."""
    veg = veg if veg is not None else load(area_id)
    forest = np.asarray(forest, bool)
    if veg is None or veg["klasa"].shape != forest.shape or category not in VEG_RULE:
        return np.where(forest, -1, st), forest.copy()
    k = veg["klasa"]
    rule = VEG_RULE[category]
    allowed = forest & (k >= 0)
    soil = np.asarray(st)
    out = np.where(forest, -1, soil).astype(np.int8)
    for cls, r in enumerate(rule):
        sel = forest & (k == cls)
        if r == 2:
            allowed &= ~sel
        elif r == 1:
            out[sel] = np.where(soil[sel] < 0, -1, np.maximum(soil[sel], 1))
        else:
            out[sel] = soil[sel]
    if water is not None:
        allowed &= ~np.asarray(water, bool)
    out[forest & ~allowed] = -1
    allowed &= out >= 0
    return out, forest & ~allowed


def tag(area_id: str) -> str:
    """Znacznik wersji danych roślinności do kluczy pamięci podręcznej (zmienia się po dociągnięciu LiDAR-u)."""
    from trafficability import area
    p = os.path.join(area._dir(area_id), "roslinnosc.npz")
    return f"r{int(os.path.getmtime(p))}" if os.path.exists(p) else "b"


def status_info(area_id: str) -> dict:
    veg = load(area_id)
    if veg is None:
        return {"roslinnosc": False, "lidar_pct": 0, "lidar_sprawdzony": False}
    return {"roslinnosc": True, "lidar_pct": int(veg.get("lidar_pct", 0)),
            "lidar_sprawdzony": bool(int(veg.get("lidar_pct", 0)) > 0 or "lidar_brak" in veg),
            "lidar_lata": [int(x) for x in veg["lidar_lata"]] if "lidar_lata" in veg else None}


def describe(area_id: str, rc, category: str) -> dict | None:
    veg = load(area_id)
    if veg is None:
        return None
    k = int(veg["klasa"][rc])
    if k < 0:
        return None
    r = VEG_RULE.get(category, (2, 2, 2, 2))[k]
    src = int(veg["zrodlo"][rc]) if "zrodlo" in veg else SRC_META
    return {"klasa": CLASSES[k], "wysokosc_m": round(float(veg["wysokosc"][rc]), 1),
            "zrodlo": "LiDAR GUGiK" if src == SRC_LIDAR else "model Meta/WRI",
            "luki_pct": round(float(veg["luki"][rc]) * 100), "regula": RULE_TEXT[r], "przejezdne": r != 2}
