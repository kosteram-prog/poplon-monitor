"""Rzeźba terenu obszaru: NMT z Geoportalu (GUGiK, 1 m, pobierany w rozdzielczości 5 m) -> nachylenie i TWI.

Nachylenie liczymy w 5 m (skarpy rowów, nasypy i brzegi rzek mają kilka-kilkanaście metrów szerokości), a do siatki
obszaru (20 m) przenosimy trzecim kwartylem: komórka jest "stroma", gdy co najmniej ćwierć jej powierzchni jest
stroma. Wysokość przenosimy średnią; z niej TWI = ln(a / tan β) (a = zlewnia jednostkowa, D8 po wypełnieniu
zagłębień), wskaźnik miejsc, gdzie zbiera się woda.

Tylko Polska (WCS GUGiK). Plik obszaru: teren_dem.npz {elev, slope_deg, twi}. Bez sieci albo poza Polską moduł
zgłasza wyjątek, a reszta aplikacji liczy jak dotąd (bez nachylenia).
"""
from __future__ import annotations

import heapq
import io
import os
import time

import numpy as np

WCS = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/NMT/GRID1/WCS/DigitalTerrainModelFormatTIFF"
COVERAGE = "DTM_PL-KRON86-NH_TIFF"
RES_M = 5.0
TILE_M = 2000.0
RETRIES = 3
SOURCE = "NMT GUGiK (Geoportal), pobrany w siatce 5 m"


def _tile(x0: float, y0: float, size: float, res: float, get=None) -> np.ndarray | None:
    import rasterio
    import requests
    get = get or (lambda params: requests.get(WCS, params=params, timeout=60))
    n = int(size / res)
    q = {"SERVICE": "WCS", "VERSION": "1.0.0", "REQUEST": "GetCoverage", "COVERAGE": COVERAGE, "CRS": "EPSG:2180",
         "BBOX": f"{x0},{y0},{x0 + size},{y0 + size}", "WIDTH": n, "HEIGHT": n, "FORMAT": "image/tiff"}
    for k in range(RETRIES):
        try:
            r = get(q)
            if r.status_code == 200 and r.content[:2] in (b"II", b"MM"):
                with rasterio.open(io.BytesIO(r.content)) as ds:
                    a = ds.read(1).astype(np.float32)
                    if ds.nodata is not None:
                        a[a == ds.nodata] = np.nan
                a[(a < -100) | (a > 3000) | (a == 0.0)] = np.nan     # 0,000 = brak danych na krawędzi arkusza
                return a
        except Exception:
            pass
        time.sleep(1.5 * (k + 1))
    return None


def fetch_2180(bbox_wgs, get=None, progress=None, cache_dir: str | None = None,
               deadline_s: float | None = None) -> tuple[np.ndarray, tuple]:
    """Mozaika NMT 5 m w EPSG:2180 pokrywająca prostokąt (z zapasem 100 m). Zwraca (wysokości, (x0, y0, x1, y1))."""
    from pyproj import Transformer
    t = Transformer.from_crs(4326, 2180, always_xy=True)
    lo, la, hi, ha = bbox_wgs
    xs, ys = t.transform([lo, hi, lo, hi], [la, la, ha, ha])
    x0 = np.floor((min(xs) - 100) / TILE_M) * TILE_M
    y0 = np.floor((min(ys) - 100) / TILE_M) * TILE_M
    x1 = np.ceil((max(xs) + 100) / TILE_M) * TILE_M
    y1 = np.ceil((max(ys) + 100) / TILE_M) * TILE_M
    nx, ny = int((x1 - x0) / TILE_M), int((y1 - y0) / TILE_M)
    px = int(TILE_M / RES_M)
    out = np.full((ny * px, nx * px), np.nan, np.float32)
    missing = 0
    for j in range(ny):
        for i in range(nx):
            if progress:
                progress(f"NMT: kafel {j * nx + i + 1}/{nx * ny}")
            tx, ty = int(x0 + i * TILE_M), int(y0 + j * TILE_M)
            cp = os.path.join(cache_dir, f"{tx}_{ty}.npy") if cache_dir else None
            if cp and os.path.exists(cp):
                a = np.load(cp)
            elif deadline_s is not None and time.time() > deadline_s:
                a = None                                # przerwane: kolejne wywołanie dokończy z pamięci podręcznej
            else:
                a = _tile(tx, ty, TILE_M, RES_M, get)
                if cp and a is not None:
                    os.makedirs(cache_dir, exist_ok=True)
                    np.save(cp, a.astype(np.float32))
            if a is None or a.shape != (px, px):
                missing += 1
                continue
            r0 = (ny - 1 - j) * px                     # wiersz 0 = północ
            out[r0:r0 + px, i * px:(i + 1) * px] = a
    if missing == nx * ny:
        raise RuntimeError("NMT niedostępny (Geoportal nie odpowiada albo obszar poza Polską)")
    return out, (x0, y0, x1, y1)


def slope_deg(elev: np.ndarray, res: float) -> np.ndarray:
    gy, gx = np.gradient(elev, res)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)


def to_area_grid(a: np.ndarray, bounds_2180, bbox, epsg: int, shape, how: str) -> np.ndarray:
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject
    dst = np.full(shape, np.nan, np.float32)
    reproject(np.nan_to_num(a, nan=-9999).astype(np.float32), dst, src_transform=from_bounds(*bounds_2180, a.shape[1], a.shape[0]),
              src_crs="EPSG:2180", src_nodata=-9999, dst_transform=from_bounds(*bbox, shape[1], shape[0]),
              dst_crs=f"EPSG:{epsg}", dst_nodata=np.nan, resampling=getattr(Resampling, how))
    return dst


def fill_depressions(z: np.ndarray) -> np.ndarray:
    """Priority-flood (Barnes i in. 2014): podnosi zagłębienia do poziomu przelewu, żeby D8 dochodziło do brzegu."""
    h, w = z.shape
    zf = np.where(np.isfinite(z), z, np.nanmax(z) if np.isfinite(z).any() else 0.0).astype(np.float64)
    done = np.zeros((h, w), bool)
    pq = []
    for r in range(h):
        for c in (0, w - 1):
            heapq.heappush(pq, (zf[r, c], r, c)); done[r, c] = True
    for c in range(1, w - 1):
        for r in (0, h - 1):
            heapq.heappush(pq, (zf[r, c], r, c)); done[r, c] = True
    nb = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    while pq:
        e, r, c = heapq.heappop(pq)
        for dr, dc in nb:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w and not done[rr, cc]:
                done[rr, cc] = True
                zf[rr, cc] = max(zf[rr, cc], e + 1e-4)
                heapq.heappush(pq, (zf[rr, cc], rr, cc))
    return zf


def twi(elev: np.ndarray, res: float) -> np.ndarray:
    """TWI = ln(a / tan β) z D8 na wypełnionym NMT."""
    z = fill_depressions(elev)
    h, w = z.shape
    acc = np.ones(h * w)
    order = np.argsort(z, axis=None)[::-1]
    zr = z.ravel()
    offs = [(-1, -1, 1.4142), (-1, 0, 1.0), (-1, 1, 1.4142), (0, -1, 1.0), (0, 1, 1.0), (1, -1, 1.4142), (1, 0, 1.0), (1, 1, 1.4142)]
    # kierunek odpływu D8 (największy spadek)
    best = np.full(h * w, -1, np.int64)
    best_s = np.zeros(h * w)
    zp = np.pad(z, 1, mode="edge")
    for dr, dc, dist in offs:
        nbz = zp[1 + dr:1 + dr + h, 1 + dc:1 + dc + w]
        s = ((z - nbz) / dist).ravel()
        rr, cc = np.divmod(np.arange(h * w), w)
        rr, cc = rr + dr, cc + dc
        inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        better = inside & (s > best_s)
        best[better] = (rr * w + cc)[better]
        best_s[better] = s[better]
    for i in order:
        j = best[i]
        if j >= 0:
            acc[j] += acc[i]
    sl = np.maximum(np.tan(np.radians(slope_deg(z.astype(np.float32), res))).ravel(), 1e-3)
    return np.log(acc * res / sl).reshape(h, w).astype(np.float32)


def hand(elev: np.ndarray, drains: np.ndarray) -> np.ndarray:
    """Wysokość nad najbliższym ciekiem (HAND, w uproszczeniu: najbliższy w linii prostej, nie wzdłuż spływu)."""
    from scipy.ndimage import distance_transform_edt
    ok = drains & np.isfinite(elev)
    if not ok.any():
        return np.full(elev.shape, np.nan, np.float32)
    _, (ri, ci) = distance_transform_edt(~ok, return_indices=True)
    return np.maximum(elev - elev[ri, ci], 0.0).astype(np.float32)


def build(area_id: str, progress=None, get=None) -> dict:
    """Liczy i zapisuje teren_dem.npz dla obszaru."""
    from trafficability import area
    m = area.load(area_id)
    d = area._dir(area_id)
    shape = np.load(os.path.join(d, "forest.npy")).shape
    z5, b5 = fetch_2180(m["bbox_wgs"], get=get, progress=progress, cache_dir=os.path.join(area.TERRAIN_DIR, "_nmt"))
    sl5 = slope_deg(z5, RES_M)
    elev = to_area_grid(z5, b5, m["bbox"], m["epsg"], shape, "average")
    slope = to_area_grid(sl5, b5, m["bbox"], m["epsg"], shape, "q3")
    # TWI nie jest liczony: test 17.12.2026 bez wartości dodanej (funkcja twi() zostaje do eksperymentów)
    out = {"elev": elev, "slope_deg": slope}
    rp = os.path.join(d, "drogi.npz")                      # cieki z OSM (jeśli drogi już pobrane)
    if os.path.exists(rp):
        out["hand"] = hand(elev, np.load(rp)["water"] >= 1)
    np.savez_compressed(os.path.join(d, "teren_dem.npz"), **out)
    return out


def load(area_id: str) -> dict | None:
    from trafficability import area
    p = os.path.join(area._dir(area_id), "teren_dem.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {k: z[k] for k in z.files}


def ensure(area_id: str, progress=None) -> dict | None:
    """Rzeźba z pamięci podręcznej albo pobrana teraz (tylko w zadaniu liczenia obszaru, nie przy rysowaniu map);
    None, gdy NMT niedostępny (wtedy bez nachylenia)."""
    got = load(area_id)
    if got is not None:
        return got
    try:
        return build(area_id, progress=progress)
    except Exception:
        return None
