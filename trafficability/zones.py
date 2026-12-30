"""Strefy NO-GO i CAUTION jako wielokąty (GeoJSON WGS84) dla dnia i pojazdu.

Źródłem jest ta sama siatka statusu co mapa dzienna (daily.status_day). Siatkę czyścimy, żeby strefy dało się czytać:
domknięcie 3x3 skleja kawałki rozdzielone pojedynczym pikselem, a plamy i dziury mniejsze niż MIN_HA znikają.
Obrysy są wygładzane (bufor +/- pół piksela) i upraszczane. Wynik zapisuje się w dzienne/strefy_<pojazd>_<dzień>.json
i znika przy przeliczeniu map dziennych.

Stałe przeszkody (permanent): las, woda stała, zabudowa i czynne tory, NO-GO dla każdego pojazdu poza drogami.
Nie zależą od dnia ani pojazdu, więc liczą się raz na obszar (stale_<wersja>.json). Las to maska z radaru: obejmuje
też młodniki i zarośnięte polany, drogi leśne zostają przejezdne w trasach. Zabudowa i tory z OSM (roads.obstacles).
"""
from __future__ import annotations

import json
import os

import numpy as np

MIN_HA = 1.0
STATUS = {2: "NO-GO", 1: "CAUTION"}
PERMANENT_VERSION = 3
PERMANENT_LABEL = {"las": "las (poza drogami)", "woda": "woda stała", "zabudowa": "zabudowa", "tory": "tory kolejowe"}


def _clean(mask: np.ndarray, min_px: int) -> np.ndarray:
    from scipy import ndimage as ndi
    m = mask | ndi.binary_closing(mask, np.ones((3, 3), bool), iterations=1)
    lab, n = ndi.label(m)
    if n:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, 1 + np.flatnonzero(sizes >= min_px))
    holes, n = ndi.label(~m)
    if n:
        sizes = ndi.sum(~m, holes, range(1, n + 1))
        edge = set(np.unique(np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]])))
        small = [i + 1 for i, s in enumerate(sizes) if s < min_px and (i + 1) not in edge]
        m |= np.isin(holes, small)
    return m


def _polygons(mask: np.ndarray, transform, pix: float):
    from rasterio import features
    from shapely.geometry import shape
    for geom, v in features.shapes(mask.astype(np.uint8), mask=mask, transform=transform):
        if v != 1:
            continue
        p = shape(geom).buffer(pix * 0.5, join_style=1).buffer(-pix * 0.5, join_style=1).simplify(pix * 0.5)
        if not p.is_empty:
            yield p


def build(area_id: str, day: str, category: str, min_ha: float = MIN_HA) -> dict:
    from pyproj import Transformer
    from rasterio.transform import from_bounds
    from shapely.geometry import mapping
    from shapely.ops import transform as sh_transform
    from trafficability import area, daily
    d = area._dir(area_id)
    od = daily.locate(area_id, day)[0]
    from trafficability import vegetation
    veg_tag = vegetation.tag(area_id)                                     # po dociągnięciu roślinności: nowe
    obs_tag = "p" if os.path.exists(os.path.join(d, "przeszkody.npz")) else "b"
    cache = os.path.join(od, f"strefy{PERMANENT_VERSION}w{veg_tag}{obs_tag}_{category}_{day}.json")
    if os.path.exists(cache) and min_ha == MIN_HA:
        with open(cache, encoding="utf-8") as fh:
            return json.load(fh)
    st = daily.status_day(area_id, day, category)
    m = area.load(area_id)
    x0, y0, x1, y1 = m["bbox"]
    h, w = st.shape
    pix = (x1 - x0) / w
    tf = from_bounds(x0, y0, x1, y1, w, h)
    to_wgs = Transformer.from_crs(m["epsg"], 4326, always_xy=True).transform
    min_px = max(1, int(round(min_ha * 10000 / pix ** 2)))
    rci_p = os.path.join(od, f"rci_{day}.npy")
    rci = np.load(rci_p).astype(np.float32) if os.path.exists(rci_p) else None
    from rasterio import features
    feats = []
    inside = area.inside_mask(m, (h, w))
    from trafficability import roads
    obst = roads.obstacle_mask(area_id)
    terr = inside if obst is None else inside & ~obst
    layers = [(code, "teren", _clean((st == code) & terr, min_px)) for code in (2, 1)]
    for code, kind, mask in layers:
        for p in _polygons(mask, tf, pix):
            props = {"status": STATUS[code], "rodzaj": kind, "ha": round(p.area / 10000, 1)}
            if kind == "teren" and rci is not None:
                sel = features.geometry_mask([p], (h, w), tf, invert=True) & (st == code)
                v = rci[sel]
                v = v[np.isfinite(v)]
                if v.size:
                    props["rci_mediana"] = round(float(np.median(v)))
            feats.append({"type": "Feature", "properties": props, "geometry": mapping(sh_transform(to_wgs, p))})
    feats.sort(key=lambda f: (f["properties"]["status"] == "NO-GO", -f["properties"]["ha"]))   # NO-GO na wierzchu, duże pod małymi
    out = {"type": "FeatureCollection", "dzien": day, "pojazd": category, "min_ha": min_ha,
           "suma_ha": {s: round(sum(f["properties"]["ha"] for f in feats if f["properties"]["status"] == s), 1) for s in ("NO-GO", "CAUTION")},
           "features": feats}
    out = json.loads(json.dumps(out))          # krotki z shapely -> listy, tak samo jak z pamięci podręcznej
    if min_ha == MIN_HA:
        tmp = cache + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False)
        os.replace(tmp, cache)
    return out


def permanent(area_id: str, min_ha: float = MIN_HA, fetch: bool = True, category: str | None = None) -> dict:
    """Stałe przeszkody jako wielokąty WGS84: las, woda stała, zabudowa, tory. Z pojazdem: las tylko tam, gdzie
    roślinność go nie przepuszcza (vegetation.VEG_RULE); reszta lasu dostaje status dzienny jak teren otwarty."""
    from pyproj import Transformer
    from rasterio.transform import from_bounds
    from shapely.geometry import mapping
    from shapely.ops import transform as sh_transform
    from trafficability import area, roads, vegetation
    d = area._dir(area_id)
    cache = os.path.join(d, f"stale_v{PERMANENT_VERSION}_{vegetation.tag(area_id) if category else 'x'}_{category or 'wszystkie'}.json")
    if os.path.exists(cache) and min_ha == MIN_HA:
        with open(cache, encoding="utf-8") as fh:
            return json.load(fh)
    m = area.load(area_id)
    forest = np.load(os.path.join(d, "forest.npy"))
    h, w = forest.shape
    x0, y0, x1, y1 = m["bbox"]
    pix = (x1 - x0) / w
    tf = from_bounds(x0, y0, x1, y1, w, h)
    to_wgs = Transformer.from_crs(m["epsg"], 4326, always_xy=True).transform
    min_px = max(1, int(round(min_ha * 10000 / pix ** 2)))
    inside = area.inside_mask(m, (h, w))
    load = lambda n: np.load(os.path.join(d, n)).astype(bool) if os.path.exists(os.path.join(d, n)) else None
    water = load("water.npy")
    las = load("las.npy")
    if las is None:                               # starsze obszary: forest.npy = las lub woda
        las = forest if water is None else forest & ~water
    obst = roads.obstacles(area_id, fetch=fetch)
    veg = vegetation.load(area_id)
    if category and veg is not None:
        las = vegetation.apply(area_id, category, np.zeros((h, w), np.int8), las, water, veg)[1]
    layers = [("las", las & inside)]
    if water is not None:
        layers.append(("woda", water & inside))
    if obst is not None:
        layers += [("zabudowa", obst["zabudowa"] & inside), ("tory", obst["tory"] & inside)]
    feats = []
    for kind, mask in layers:
        mp = 1 if kind in ("zabudowa", "tory") else min_px      # budynki i tory bez progu powierzchni
        for p in _polygons(_clean(mask, mp) if mp > 1 else mask, tf, pix):
            feats.append({"type": "Feature", "properties": {"status": "NO-GO", "rodzaj": kind, "stale": True,
                                                            "opis": PERMANENT_LABEL[kind], "ha": round(p.area / 10000, 1)},
                          "geometry": mapping(sh_transform(to_wgs, p))})
    out = {"type": "FeatureCollection", "min_ha": min_ha, "przeszkody_osm": obst is not None, "pojazd": category,
           **vegetation.status_info(area_id),
           "suma_ha": {k: round(sum(f["properties"]["ha"] for f in feats if f["properties"]["rodzaj"] == k), 1)
                       for k in PERMANENT_LABEL},
           "features": feats}
    out = json.loads(json.dumps(out))
    if min_ha == MIN_HA and obst is not None and (veg is not None or not category):   # brak danych: dociągniemy później
        tmp = cache + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False)
        os.replace(tmp, cache)
    return out
