"""Linie oddziałowe z Banku Danych o Lasach (BDL, Lasy Państwowe) jako możliwe dukty leśne.

W dużych kompleksach leśnych granice oddziałów to zwykle dukty (przesieki z drogą gruntową). Wiele z nich nie ma
w OSM ani BDOT10k. Bierzemy granice oddziałów z wydzieleń BDL (WFS, tylko grunty LP; parki narodowe nie są
udostępniane wektorowo) i traktujemy linie bez drogi jako "możliwy dukt": przejazd przez las wzdłuż linii, zawsze
co najmniej CAUTION, wolniej niż drogą gruntową. Do sprawdzenia w terenie (punkty D w planie pomiarów).
"""
from __future__ import annotations

import json
import os

import numpy as np

WFS = "https://wfs.bdl.lasy.gov.pl/geoserver/BDL/ows"
SOURCE = "Bank Danych o Lasach, Lasy Państwowe (bdl.lasy.gov.pl), wydzielenia"
FILE = "linie_oddzialowe.json"
MIN_LEN_M = 100.0
NEW_MIN_FRAC = 0.7        # linia "nowa", gdy >= 70% jej pikseli nie leży na drodze z OSM
POINT_SPACING_M = 500.0


def _layer(region_name: str) -> str:
    return "BDL:RDLP_" + "_".join(w.capitalize() for w in region_name.split()) + "_wydzielenia"


def _get(params, get=None):
    import requests
    get = get or requests.get
    r = get(WFS, params={"service": "WFS", "version": "2.0.0", "request": "GetFeature", "outputFormat": "application/json",
                         **params}, timeout=170)
    r.raise_for_status()
    return r.json()


def oddzial_key(adr_for: str) -> str:
    """'01-02-1-01-429C  -i   -00' -> '01-02-1-01-429C' (adres leśny do poziomu oddziału)."""
    return "-".join(p.strip() for p in str(adr_for).split("-")[:5])


def boundaries(features: list, epsg: int):
    """Wewnętrzne granice oddziałów (bez zewnętrznej granicy gruntów LP) jako geometria liniowa w epsg."""
    from collections import defaultdict
    from pyproj import Transformer
    from shapely.geometry import shape
    from shapely.ops import transform, unary_union
    t = Transformer.from_crs(2180, epsg, always_xy=True).transform
    odd = defaultdict(list)
    for f in features:
        odd[oddzial_key(f["properties"].get("adr_for", ""))].append(transform(t, shape(f["geometry"]).buffer(0)))
    from shapely import set_precision
    # siatka 1 m scala prawie pokrywające się krawędzie sąsiednich oddziałów (jedna linia zamiast dwóch)
    polys = [set_precision(unary_union(v).buffer(3).buffer(-3), 1.0) for v in odd.values()]
    if not polys:
        return None, None
    lp = unary_union([p.buffer(5) for p in polys]).buffer(-5)     # bez szczelin między oddziałami
    inner = set_precision(unary_union([p.boundary for p in polys]), 1.0).difference(lp.boundary.buffer(5))
    return inner, lp


def fetch(area_id: str, get=None) -> dict:
    """Pobiera wydzielenia BDL dla obszaru i zapisuje linie oddziałowe (WGS84) z flagą "nowa" (brak drogi OSM)."""
    from pyproj import Transformer
    from shapely.geometry import mapping
    from shapely.ops import linemerge, transform
    from trafficability import area
    m = area.load(area_id)
    lo, la, hi, ha = m["bbox_wgs"]
    bbox = f"{lo},{la},{hi},{ha},EPSG:4326"
    regions = [f["properties"]["region_name"] for f in _get({"typeNames": "BDL:RDLP", "bbox": bbox}, get)["features"]]
    feats = []
    for reg in regions:
        start = 0
        while True:
            fs = _get({"typeNames": _layer(reg), "bbox": bbox, "srsName": "EPSG:2180", "count": 5000,
                       "startIndex": start}, get)["features"]
            feats += fs
            start += len(fs)
            if len(fs) < 5000:
                break
    inner, lp = boundaries(feats, m["epsg"])
    d = area._dir(area_id)
    lines = []
    if inner is not None:
        from shapely.geometry import box
        clip = box(*m["bbox"])
        if m.get("geometry_wkt"):                    # narysowany wielokąt obszaru (w WGS84)
            from shapely import wkt as shapely_wkt
            to_utm = Transformer.from_crs(4326, m["epsg"], always_xy=True).transform
            clip = clip.intersection(transform(to_utm, shapely_wkt.loads(m["geometry_wkt"])))
        inner = inner.intersection(clip)
    if inner is not None and not inner.is_empty:
        merged = linemerge(inner) if inner.geom_type != "LineString" else inner
        lines = [g for g in getattr(merged, "geoms", [merged]) if g.length >= MIN_LEN_M]
    tw = Transformer.from_crs(m["epsg"], 4326, always_xy=True).transform
    out = [{"type": "Feature", "geometry": mapping(transform(tw, g)), "properties": {"dlugosc_m": round(g.length)}}
           for g in lines]
    res = {"type": "FeatureCollection", "zrodlo": SOURCE, "rdlp": regions, "wydzielen": len(feats),
           "lp_ha": round(lp.area / 1e4) if lp is not None else 0, "features": out}
    _flag(area_id, res)
    with open(os.path.join(d, FILE), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False)
    return res                                   # dukty_bdl.npy przeliczy się sam (starszy niż ten plik)


def _flag(area_id: str, res: dict):
    """Ustawia poza_drogami_pct i "nowa" wg aktualnej siatki dróg (OSM + BDOT10k, jeśli jest)."""
    from pyproj import Transformer
    from scipy.ndimage import binary_dilation
    from shapely.geometry import shape
    from shapely.ops import transform
    from trafficability import area, roads
    m = area.load(area_id)
    road = roads.ensure(area_id)["road"] > 0
    h, w = road.shape
    x0, y0, x1, y1 = m["bbox"]
    near = binary_dilation(road, iterations=1)
    t = Transformer.from_crs(4326, m["epsg"], always_xy=True).transform
    for f in res["features"]:
        g = transform(t, shape(f["geometry"]))
        n = max(2, int(g.length / 10))
        pts = [g.interpolate(i / (n - 1), normalized=True) for i in range(n)]
        cc = np.clip(((np.array([p.x for p in pts]) - x0) / (x1 - x0) * w).astype(int), 0, w - 1)
        rr = np.clip(((y1 - np.array([p.y for p in pts])) / (y1 - y0) * h).astype(int), 0, h - 1)
        off = float(np.mean(~near[rr, cc]))
        f["properties"].update({"poza_drogami_pct": round(off * 100), "nowa": off >= NEW_MIN_FRAC})
    res["drogi"] = roads.tag(area_id)


def reflag(area_id: str) -> dict | None:
    """Przelicza flagi po zmianie dróg (np. po dołożeniu BDOT10k), bez sieci."""
    from trafficability import area
    z = load(area_id)
    if z is None:
        return None
    _flag(area_id, z)
    with open(os.path.join(area._dir(area_id), FILE), "w", encoding="utf-8") as fh:
        json.dump(z, fh, ensure_ascii=False)
    return z


def load(area_id: str) -> dict | None:
    from trafficability import area
    p = os.path.join(area._dir(area_id), FILE)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def tag(area_id: str) -> str:
    from trafficability import area
    p = os.path.join(area._dir(area_id), FILE)
    return f"o{int(os.path.getmtime(p))}" if os.path.exists(p) else ""


def mask(area_id: str) -> np.ndarray | None:
    """Siatka (jak forest.npy): piksele "nowych" linii oddziałowych (możliwe dukty)."""
    from trafficability import area
    d = area._dir(area_id)
    src = os.path.join(d, FILE)
    if not os.path.exists(src):
        return None
    _current(area_id)
    p = os.path.join(d, "dukty_bdl.npy")
    if os.path.exists(p) and os.path.getmtime(p) > os.path.getmtime(src):
        return np.load(p)
    from pyproj import Transformer
    from rasterio import features as rfeat
    from rasterio.transform import from_bounds
    from shapely.geometry import mapping, shape
    from shapely.ops import transform
    m = area.load(area_id)
    shp = np.load(os.path.join(d, "forest.npy")).shape
    t = Transformer.from_crs(4326, m["epsg"], always_xy=True).transform
    geoms = [(mapping(transform(t, shape(f["geometry"]))), 1) for f in load(area_id)["features"] if f["properties"].get("nowa")]
    if geoms:
        g = rfeat.rasterize(geoms, out_shape=shp, transform=from_bounds(*m["bbox"], shp[1], shp[0]), fill=0,
                            all_touched=True, dtype="uint8").astype(bool)
    else:
        g = np.zeros(shp, bool)
    np.save(p, g)
    return g


def _current(area_id: str) -> dict | None:
    """Plik linii z flagami zgodnymi z aktualną siatką dróg."""
    from trafficability import area, roads
    z = load(area_id)
    if z is not None and os.path.exists(os.path.join(area._dir(area_id), "drogi.npz")) and z.get("drogi") != roads.tag(area_id):
        z = reflag(area_id)
    return z


def geojson(area_id: str, only_new: bool = True) -> dict:
    z = _current(area_id)
    if z is None:
        return {"type": "FeatureCollection", "features": [], "pobrane": False}
    fs = [f for f in z["features"] if f["properties"].get("nowa") or not only_new]
    return {**{k: v for k, v in z.items() if k != "features"}, "features": fs, "pobrane": True}


def points(area_id: str, n: int = 4) -> list:
    """Punkty kontroli duktów: środki najdłuższych nowych linii, co najmniej POINT_SPACING_M od siebie. [(lat, lon, m)]"""
    from pyproj import Geod
    from shapely.geometry import shape
    z = _current(area_id)
    if not z or n <= 0:
        return []
    geod = Geod(ellps="WGS84")
    fs = sorted((f for f in z["features"] if f["properties"].get("nowa")), key=lambda f: -f["properties"]["dlugosc_m"])
    out = []
    for f in fs:
        g = shape(f["geometry"])
        c = g.interpolate(0.5, normalized=True)
        if any(geod.inv(c.x, c.y, lo, la)[2] < POINT_SPACING_M for la, lo, _ in out):
            continue
        out.append((c.y, c.x, f["properties"]["dlugosc_m"]))
        if len(out) >= n:
            break
    return out
