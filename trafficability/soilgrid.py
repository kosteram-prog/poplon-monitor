"""Gleba piksel po pikselu z SoilGrids 2.0 (250 m, ISRIC, CC-BY 4.0) w siatce obszaru terenu.

Piasek, ił (g/kg) i węgiel organiczny (dg/kg) z warstw 0-5, 5-15 i 15-30 cm, średnia ważona miąższością
(0-30 cm, jak warstwa bilansu wodnego), przeskalowana dwuliniowo do siatki obszaru (20 m). Materia organiczna
= SOC * 1,724 (Van Bemmelen). 250 m to wciąż zgrubnie: wąska dolina może zlać się z sąsiednim zboczem.
"""
from __future__ import annotations

import numpy as np

BASE = "https://files.isric.org/soilgrids/latest/data"
DEPTHS = (("0-5cm", 5.0), ("5-15cm", 10.0), ("15-30cm", 15.0))
SOURCE = "SoilGrids 2.0 (ISRIC, CC-BY 4.0), 250 m, 0–30 cm"
MARGIN_M = 1000.0


def _read(var: str, depth: str, bbox, epsg: int, shape):
    import rasterio
    from rasterio.warp import Resampling, reproject, transform_bounds
    from rasterio.windows import from_bounds
    from rasterio.transform import from_bounds as tr_from_bounds
    x0, y0, x1, y1 = bbox
    h, w = shape
    dst = np.full((h, w), np.nan, np.float32)
    env = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".vrt,.tif",
           "GDAL_HTTP_MAX_RETRY": "3", "GDAL_HTTP_RETRY_DELAY": "2"}
    with rasterio.Env(**env), rasterio.open(f"/vsicurl/{BASE}/{var}/{var}_{depth}_mean.vrt") as src:
        b = transform_bounds(f"EPSG:{epsg}", src.crs, x0 - MARGIN_M, y0 - MARGIN_M, x1 + MARGIN_M, y1 + MARGIN_M)
        win = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
        a = src.read(1, window=win).astype(np.float32)
        a[a == src.nodata] = np.nan
        reproject(a, dst, src_transform=src.window_transform(win), src_crs=src.crs, src_nodata=np.nan,
                  dst_transform=tr_from_bounds(x0, y0, x1, y1, w, h), dst_crs=f"EPSG:{epsg}", dst_nodata=np.nan,
                  resampling=Resampling.bilinear)
    return dst


def depth_average(layers: list) -> np.ndarray:
    """Średnia ważona miąższością, z pominięciem braków w pojedynczych warstwach."""
    num = np.zeros_like(layers[0][1], dtype=np.float64)
    den = np.zeros_like(num)
    for wgt, a in layers:
        ok = np.isfinite(a)
        num += np.where(ok, a, 0.0) * wgt
        den += ok * wgt
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan).astype(np.float32)


def fill_gaps(a: np.ndarray, fallback: float) -> np.ndarray:
    """Braki SoilGrids (woda, zabudowa) -> mediana obszaru, a gdy całkiem pusto -> wartość punktowa."""
    med = float(np.nanmedian(a)) if np.isfinite(a).any() else fallback
    return np.where(np.isfinite(a), a, med).astype(np.float32)


def fetch(bbox, epsg: int, shape, fallback: dict | None = None, reader=None) -> dict:
    """{'sand_pct', 'clay_pct', 'om_pct'}: tablice w siatce obszaru (wiersz 0 = północ)."""
    reader = reader or _read
    fb = fallback or {"sand_pct": 50.0, "clay_pct": 10.0, "om_pct": 2.0}
    out = {}
    for var, key in (("sand", "sand_pct"), ("clay", "clay_pct"), ("soc", "om_pct")):
        layers = [(wgt, reader(var, d, bbox, epsg, shape)) for d, wgt in DEPTHS]
        v = depth_average(layers) * (0.1 if var != "soc" else 0.01 * 1.724)
        out[key] = fill_gaps(v, fb[key])
    out["om_pct"] = np.clip(out["om_pct"], 0.0, 60.0)
    return out
