"""Drogi i cieki z OpenStreetMap (Geofabrik, pliki wojewódzkie .pbf) w siatce obszaru terenu.

Warstwy (npz w katalogu obszaru, liczone raz):
  road    0 brak, 1 utwardzona, 2 gruntowa (ground/dirt/grass/sand, track bez nawierzchni),
          3 szutrowa (gravel/compacted/pebblestone, track grade2) — nośniejsza od gruntowej
  bridge  wiadukt/most z OSM (bridge=*), maxweight [t] gdzie podano (0 = brak ograniczenia w danych)
  water   0 brak, 1 rów, 2 strumień, 3 rzeka/kanał (droga przykrywa ciek: most albo przepust)
Ścieżki piesze, rowerowe i schody pomijamy (nie dla pojazdów). Klasyfikacja nawierzchni: tag surface, a bez niego
typowa nawierzchnia klasy drogi (roboczo; w Polsce "unclassified" bywa szutrem).
Dane: © OpenStreetMap contributors (ODbL).
"""
from __future__ import annotations

import json
import logging
import os

import numpy as np

log = logging.getLogger("trafficability.roads")

GEOFABRIK = "https://download.geofabrik.de/europe/poland/{slug}-latest.osm.pbf"
VOIV_SLUG = {
    "dolnoslaskie": "dolnoslaskie", "kujawskopomorskie": "kujawsko-pomorskie", "lodzkie": "lodzkie",
    "lubelskie": "lubelskie", "lubuskie": "lubuskie", "malopolskie": "malopolskie", "mazowieckie": "mazowieckie",
    "opolskie": "opolskie", "podkarpackie": "podkarpackie", "podlaskie": "podlaskie", "pomorskie": "pomorskie",
    "slaskie": "slaskie", "swietokrzyskie": "swietokrzyskie", "warminskomazurskie": "warminsko-mazurskie",
    "wielkopolskie": "wielkopolskie", "zachodniopomorskie": "zachodniopomorskie",
}
SOURCE = "© OpenStreetMap contributors (ODbL), Geofabrik"

PAVED_SURF = {"asphalt", "paved", "concrete", "concrete:plates", "concrete:lanes", "paving_stones", "sett",
              "cobblestone", "unhewn_cobblestone", "chipseal", "metal"}
GRAVEL_SURF = {"gravel", "fine_gravel", "compacted", "pebblestone", "rock", "grass_paver"}
UNPAVED_SURF = {"unpaved", "ground", "dirt", "earth", "grass", "sand", "mud", "wood", "woodchips"}
PAVED_DEFAULT = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary",
                 "secondary_link", "tertiary", "tertiary_link", "unclassified", "residential", "living_street"}
UNPAVED_DEFAULT = {"track", "service", "road"}
NOT_FOR_VEHICLES = {"footway", "path", "steps", "cycleway", "bridleway", "pedestrian", "corridor", "elevator",
                    "proposed", "construction", "platform", "rest_area", "services"}
WATER_CLASS = {"ditch": 1, "drain": 1, "stream": 2, "river": 3, "canal": 3}
CIEK = {1: "rów", 2: "strumień", 3: "rzeka"}
SURF_NAME = {1: "utwardzona", 2: "gruntowa", 3: "szutrowa"}


def crossing_kind(surf: int, water: int, bridged: bool) -> str | None:
    """most = droga z tagiem bridge, przepust = droga nad ciekiem bez tego tagu, bród = przejazd poza drogą."""
    if water <= 0:
        return None
    if surf <= 0:
        return "brod" if water in (1, 2) else None
    return "most" if bridged else "przepust"


def crossing_points(lay: dict) -> list:
    """Jedna pozycja na zwarty zjazd drogi z ciekiem: środek skupiska pikseli, rodzaj, ciek, limit masy."""
    from skimage.measure import label
    road, water = lay["road"], lay["water"]
    bridge = lay.get("bridge")
    mw = lay.get("maxweight")
    mask = (road > 0) & (water > 0)
    if not mask.any():
        return []
    lab = label(mask, connectivity=2)
    out = []
    for i in range(1, int(lab.max()) + 1):
        ys, xs = np.nonzero(lab == i)
        r0, c0 = float(ys.mean()), float(xs.mean())
        k = int(np.argmin((ys - r0) ** 2 + (xs - c0) ** 2))
        r, c = int(ys[k]), int(xs[k])
        bridged = bool(bridge[ys, xs].any()) if bridge is not None else False
        weights = mw[ys, xs] if mw is not None else np.array([])
        weights = weights[weights > 0]
        wclass = int(water[ys, xs].max())
        surf = int(np.bincount(road[ys, xs].astype(int)).argmax())
        out.append({"r": r, "c": c, "rodzaj": crossing_kind(surf, wclass, bridged), "ciek": CIEK[wclass],
                    "nawierzchnia": SURF_NAME.get(surf, "gruntowa"),
                    "maxweight_t": None if weights.size == 0 else round(float(weights.min()), 1),
                    "dlugosc_m": int(len(ys) * 20)})
    return out


def crossings_geojson(area_id: str) -> dict:
    """Przeprawy obszaru jako punkty WGS84. Kolejność: najpierw rowy, na wierzchu rzeki."""
    from pyproj import Transformer
    from trafficability import area
    m = area.load(area_id)
    lay = ensure(area_id)
    x0, y0, x1, y1 = m["bbox"]
    h, w = lay["road"].shape
    to_wgs = Transformer.from_crs(m["epsg"], 4326, always_xy=True)
    rank = {"rów": 0, "strumień": 1, "rzeka": 2}
    feats = []
    for p in crossing_points(lay):
        x = x0 + (p["c"] + 0.5) * (x1 - x0) / w
        y = y1 - (p["r"] + 0.5) * (y1 - y0) / h
        lon, lat = to_wgs.transform(x, y)
        props = {k: p[k] for k in ("rodzaj", "ciek", "nawierzchnia", "maxweight_t", "dlugosc_m")}
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(float(lon), 6), round(float(lat), 6)]},
                      "properties": props})
    feats.sort(key=lambda f: (rank[f["properties"]["ciek"]], f["properties"]["rodzaj"] == "most"))
    return {"type": "FeatureCollection", "features": feats, "zrodlo": SOURCE}


def road_class(tags: dict) -> int:
    """0 = pomijamy, 1 = utwardzona, 2 = gruntowa, 3 = szutrowa."""
    h = tags.get("highway")
    if not h or h in NOT_FOR_VEHICLES:
        return 0
    s = tags.get("surface")
    if s in PAVED_SURF:
        return 1
    if s in GRAVEL_SURF:
        return 3
    if s in UNPAVED_SURF:
        return 2
    if h == "track":
        return {"grade1": 1, "grade2": 3}.get(tags.get("tracktype"), 2)
    if h in PAVED_DEFAULT:
        return 1
    if h in UNPAVED_DEFAULT:
        return 2
    return 0


def maxweight_t(tags: dict) -> float:
    v = (tags.get("maxweight") or "").strip().lower().replace(",", ".")
    try:
        if v.endswith("t"):
            v = v[:-1]
        return float(v.strip())
    except ValueError:
        return 0.0


def read_pbf(path: str, bbox_wgs) -> list:
    """[(współrzędne lon/lat, tagi)] dróg i cieków przecinających prostokąt."""
    import osmium
    lo, la, hi, ha = bbox_wgs
    out = []
    fp = osmium.FileProcessor(path).with_locations().with_filter(osmium.filter.KeyFilter("highway", "waterway"))
    for o in fp:
        if not o.is_way():
            continue
        try:
            pts = [(nd.lon, nd.lat) for nd in o.nodes]
        except Exception:                       # węzły poza wyciągiem
            continue
        if len(pts) < 2 or not any(lo <= x <= hi and la <= y <= ha for x, y in pts):
            continue
        tags = {k: o.tags.get(k) for k in ("highway", "surface", "tracktype", "bridge", "maxweight", "waterway",
                                           "tunnel", "culvert", "name") if o.tags.get(k)}
        out.append((pts, tags))
    return out


def rasterize(ways: list, bbox, epsg: int, shape) -> dict:
    """Siatki road/bridge/maxweight/water z listy dróg i cieków (współrzędne lon/lat)."""
    from pyproj import Transformer
    from rasterio import features as rfeat
    from rasterio.transform import from_bounds
    from shapely.geometry import LineString, mapping
    h, w = shape
    tr = from_bounds(*bbox, w, h)
    t = Transformer.from_crs(4326, epsg, always_xy=True)

    def geom(pts):
        x, y = t.transform([p[0] for p in pts], [p[1] for p in pts])
        return mapping(LineString(list(zip(x, y))))

    def burn(items, dtype="uint8"):
        if not items:
            return np.zeros(shape, dtype)
        return rfeat.rasterize(items, out_shape=shape, transform=tr, fill=0, all_touched=True, dtype=dtype)

    roads = [(pts, tags) for pts, tags in ways if road_class(tags)]
    # gruntowe najpierw, potem szutrowe, utwardzone nadpisują wszystko (rasterize: późniejszy wygrywa)
    order = {2: 0, 3: 1, 1: 2}
    road = burn([(geom(p), road_class(tg)) for p, tg in sorted(roads, key=lambda r: order[road_class(r[1])])])
    bridge = burn([(geom(p), 1) for p, tg in roads if tg.get("bridge") and tg.get("bridge") != "no"]).astype(bool)
    mw = burn([(geom(p), maxweight_t(tg)) for p, tg in roads if maxweight_t(tg) > 0], "float32")
    water = np.zeros(shape, np.uint8)
    for cls in (1, 2, 3):
        lines = [geom(p) for p, tg in ways if WATER_CLASS.get(tg.get("waterway")) == cls and tg.get("tunnel") is None]
        if lines:
            water = np.maximum(water, burn([(g_, cls) for g_ in lines]))
    return {"road": road, "bridge": bridge, "maxweight": mw, "water": water}


def _download(url: str, path: str):
    import requests
    tmp = path + ".part"
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    os.replace(tmp, path)


def ensure(area_id: str, progress=None) -> dict:
    """Warstwy dróg obszaru (z pamięci podręcznej albo z OSM), uzupełnione o drogi BDOT10k, gdy są pobrane."""
    from trafficability import area, soilmap_pl
    d = area._dir(area_id)
    p = os.path.join(d, "drogi.npz")
    if os.path.exists(p):
        z = np.load(p)
        lay = {k: z[k] for k in z.files}
        if "road_osm" not in lay and bdot_files(area_id):
            lay = _with_bdot(area_id, lay)
            np.savez_compressed(p, **lay)
        return lay
    m = area.load(area_id)
    shape = np.load(os.path.join(d, "forest.npy")).shape
    cache = os.path.join(area.TERRAIN_DIR, "_osm")
    os.makedirs(cache, exist_ok=True)
    voivs = {v for _, v in soilmap_pl.counties_for_bbox(m["bbox_wgs"])}
    if not voivs:
        raise RuntimeError("obszar poza Polską albo ULDK nie odpowiada (drogi z OSM tylko dla Polski)")
    ways = []
    for v in sorted(voivs):
        slug = VOIV_SLUG.get(soilmap_pl._norm(v))
        if not slug:
            continue
        pbf = os.path.join(cache, f"{slug}-latest.osm.pbf")
        if not os.path.exists(pbf):
            if progress:
                progress(f"pobieranie dróg OSM: {slug}")
            _download(GEOFABRIK.format(slug=slug), pbf)
        ways += read_pbf(pbf, m["bbox_wgs"])
    lay = rasterize(ways, m["bbox"], m["epsg"], shape)
    if bdot_files(area_id):
        lay = _with_bdot(area_id, lay)
    np.savez_compressed(p, **lay)
    with open(os.path.join(d, "drogi_info.json"), "w", encoding="utf-8") as fh:
        json.dump({"ways": len(ways), "source": SOURCE,
                   "km_utwardzone": round(float((lay["road"] == 1).sum()) * 0.02, 1),
                   "km_gruntowe": round(float((lay["road"] == 2).sum()) * 0.02, 1),
                   "km_szutrowe": round(float((lay["road"] == 3).sum()) * 0.02, 1),
                   "bdot": "road_osm" in lay}, fh)
    return lay


# ------------------------------------------------------------------------------------------------ BDOT10k
# Drogi z BDOT10k (GUGiK) uzupełniają OSM: w lasach i na wsi OSM ma wyraźnie mniej dróg gruntowych (Białowieża:
# ok. 30 km linii oddziałowych bez drogi w OSM, ale z drogą w BDOT). Nawierzchnia z pola MATE_NAWIE.
BDOT_URL = "https://opendata.geoportal.gov.pl/bdot10k/schemat2021/SHP/{woj}/{teryt}_SHP.zip"
BDOT_SOURCE = "BDOT10k, GUGiK (geoportal.gov.pl)"
BDOT_SURF = {"grunt naturalny": 2, "żwir": 3, "tłuczeń": 3, "masa bitumiczna": 1, "kostka prefabrykowana": 1,
             "beton": 1, "płyty betonowe": 1, "bruk": 1, "kostka kamienna": 1}
SURF_RANK = {0: 0, 2: 1, 3: 2, 1: 3}            # lepsza nawierzchnia wygrywa przy łączeniu OSM i BDOT


def _bdot_dir() -> str:
    from trafficability import area
    return os.path.join(area.TERRAIN_DIR, "_bdot")


def bdot_counties(bbox_wgs, n: int = 3, get=None) -> set:
    """Kody TERYT powiatów w siatce n x n punktów prostokąta (ULDK)."""
    import requests
    from trafficability import soilmap_pl
    get = get or (lambda url, params: requests.get(url, params=params, timeout=30).text)
    lo, la, hi, ha = bbox_wgs
    out = set()
    for y in np.linspace(la, ha, n):
        for x in np.linspace(lo, hi, n):
            txt = get(soilmap_pl.ULDK, {"request": "GetCountyByXY", "xy": f"{x:.6f},{y:.6f},4326", "result": "teryt"})
            lines = [ln.strip() for ln in txt.strip().splitlines()]
            if len(lines) >= 2 and lines[0] == "0" and lines[1][:4].isdigit():
                out.add(lines[1][:4])
    return out


def bdot_files(area_id: str) -> list:
    """Pliki OT_SKDR_L.shp pobranych powiatów obszaru (lista zapisana przy pobieraniu)."""
    from trafficability import area
    p = os.path.join(area._dir(area_id), "bdot_powiaty.json")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as fh:
        ter = json.load(fh)
    import glob
    out = []
    for t in ter:
        out += glob.glob(os.path.join(_bdot_dir(), t, "*OT_SKDR_L.shp"))
    return sorted(out)


def bdot_fetch(area_id: str, get_county=None, download=None) -> list:
    """Pobiera drogi BDOT10k dla powiatów obszaru (ok. 20 MB na powiat, zostaje tylko warstwa dróg)."""
    import io
    import zipfile
    from trafficability import area
    m = area.load(area_id)
    ter = sorted(bdot_counties(m["bbox_wgs"], get=get_county))
    for t in ter:
        dd = os.path.join(_bdot_dir(), t)
        if glob_one(dd, "*OT_SKDR_L.shp") and (glob_one(dd, "*OT_BUZM_L.shp") or glob_one(dd, "brak_BUZM")):
            continue
        os.makedirs(dd, exist_ok=True)
        url = BDOT_URL.format(woj=t[:2], teryt=t)
        if download:
            data = download(url)
        else:
            import requests
            r = requests.get(url, timeout=300)
            r.raise_for_status()
            data = r.content
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for n in z.namelist():
                if "OT_SKDR_L." in n or "OT_BUZM_L." in n:      # drogi + wały/groble/nasypy (19.12.2026)
                    with open(os.path.join(dd, os.path.basename(n)), "wb") as fh:
                        fh.write(z.read(n))
            if not any("OT_BUZM_L." in n for n in z.namelist()):
                open(os.path.join(dd, "brak_BUZM"), "w").close()     # paczka bez wałów: nie pobieraj ponownie
    with open(os.path.join(area._dir(area_id), "bdot_powiaty.json"), "w", encoding="utf-8") as fh:
        json.dump(ter, fh)
    return ter


def glob_one(d: str, pat: str) -> bool:
    import glob
    return bool(glob.glob(os.path.join(d, pat)))


def read_bdot(paths: list, bbox, epsg: int) -> list:
    """[(geometria w epsg, klasa nawierzchni)] dróg BDOT10k przecinających prostokąt."""
    import shapefile
    from pyproj import Transformer
    from shapely.geometry import box, shape
    from shapely.ops import transform
    out = []
    bb = box(*bbox)
    for pth in paths:
        r = shapefile.Reader(pth, encoding="utf-8")
        src = 2180
        t = Transformer.from_crs(src, epsg, always_xy=True).transform
        tb = Transformer.from_crs(epsg, src, always_xy=True).transform
        bb2 = transform(tb, bb).bounds
        names = [f[0] for f in r.fields[1:]]
        for sr in r.iterShapeRecords():
            sb = sr.shape.bbox
            if sb[2] < bb2[0] or sb[0] > bb2[2] or sb[3] < bb2[1] or sb[1] > bb2[3]:
                continue
            rec = dict(zip(names, sr.record))
            if rec.get("KAT_ISTNIE") and rec["KAT_ISTNIE"] != "eksploatowany":
                continue
            cls = BDOT_SURF.get(str(rec.get("MATE_NAWIE") or "").strip(), 2)
            out.append((transform(t, shape(sr.shape.__geo_interface__)), cls))
    return out


def _with_bdot(area_id: str, lay: dict) -> dict:
    """Dokłada drogi BDOT10k do siatki dróg OSM (lepsza nawierzchnia wygrywa). Zachowuje road_osm do przeliczeń."""
    from rasterio import features as rfeat
    from rasterio.transform import from_bounds
    from shapely.geometry import mapping
    from trafficability import area
    m = area.load(area_id)
    osm = lay.get("road_osm", lay["road"])
    h, w = osm.shape
    items = read_bdot(bdot_files(area_id), m["bbox"], m["epsg"])
    order = {2: 0, 3: 1, 1: 2}
    bd = np.zeros((h, w), np.uint8)
    if items:
        bd = rfeat.rasterize([(mapping(g), c) for g, c in sorted(items, key=lambda x: order[x[1]])], out_shape=(h, w),
                             transform=from_bounds(*m["bbox"], w, h), fill=0, all_touched=True, dtype="uint8")
    rank = np.vectorize(SURF_RANK.get, otypes=[np.uint8])
    road = np.where(rank(bd) > rank(osm), bd, osm).astype(np.uint8)
    out = dict(lay)
    out.update({"road": road, "road_osm": osm, "road_bdot": bd})
    return out


def tag(area_id: str) -> str:
    """Znacznik wersji siatki dróg do kluczy pamięci podręcznej (zmienia się po dołożeniu BDOT10k)."""
    from trafficability import area
    p = os.path.join(area._dir(area_id), "drogi.npz")
    return f"d{int(os.path.getmtime(p))}" if os.path.exists(p) else ""


# ------------------------------------------------------------------------------------------- stałe przeszkody
RAIL_ACTIVE = {"rail", "narrow_gauge", "light_rail", "subway", "monorail"}   # bez disused/abandoned/razed


def read_obstacles(path: str, bbox_wgs) -> list:
    """[(rodzaj, współrzędne lon/lat)] budynków (zamknięte drogi building=*) i czynnych torów z wyciągu OSM.
    Budynki z relacji wielokątnych pomijamy (rzadkie poza miastami)."""
    import osmium
    lo, la, hi, ha = bbox_wgs
    out = []
    fp = osmium.FileProcessor(path).with_locations().with_filter(osmium.filter.KeyFilter("building", "railway"))
    for o in fp:
        if not o.is_way():
            continue
        b, rw = o.tags.get("building"), o.tags.get("railway")
        kind = "tory" if rw in RAIL_ACTIVE and o.tags.get("tunnel") in (None, "no") else \
            ("zabudowa" if b and b != "no" else None)
        if kind is None:
            continue
        try:
            pts = [(nd.lon, nd.lat) for nd in o.nodes]
        except Exception:
            continue
        if len(pts) < 2 or not any(lo <= x <= hi and la <= y <= ha for x, y in pts):
            continue
        if kind == "zabudowa" and (len(pts) < 4 or pts[0] != pts[-1]):
            continue
        out.append((kind, pts))
    return out


def rasterize_obstacles(items: list, bbox, epsg: int, shape) -> dict:
    """Siatki bool: zabudowa (piksel z choćby fragmentem budynku), tory (linia, wszystkie dotknięte piksele)."""
    from pyproj import Transformer
    from rasterio import features as rfeat
    from rasterio.transform import from_bounds
    from shapely.geometry import LineString, Polygon, mapping
    h, w = shape
    tr = from_bounds(*bbox, w, h)
    t = Transformer.from_crs(4326, epsg, always_xy=True)

    def xy(pts):
        x, y = t.transform([p[0] for p in pts], [p[1] for p in pts])
        return list(zip(x, y))

    out = {}
    for kind, mk in (("zabudowa", Polygon), ("tory", LineString)):
        geoms = []
        for k, pts in items:
            if k != kind:
                continue
            g = mk(xy(pts))
            if not g.is_valid:
                g = g.buffer(0)
            if not g.is_empty:
                geoms.append((mapping(g), 1))
        out[kind] = (rfeat.rasterize(geoms, out_shape=shape, transform=tr, fill=0, all_touched=True, dtype="uint8")
                     .astype(bool) if geoms else np.zeros(shape, bool))
    return out


def obstacles(area_id: str, fetch: bool = True, progress=None) -> dict | None:
    """Stałe przeszkody obszaru z OSM (przeszkody.npz): zabudowa, tory. None, gdy brak danych i fetch=False
    albo pobranie się nie udało (wtedy nic nie zapisujemy, kolejna próba przy następnym wywołaniu)."""
    from trafficability import area, soilmap_pl
    d = area._dir(area_id)
    p = os.path.join(d, "przeszkody.npz")
    if os.path.exists(p):
        z = np.load(p)
        return {k: z[k] for k in z.files}
    if not fetch:
        return None
    try:
        m = area.load(area_id)
        shape = np.load(os.path.join(d, "forest.npy")).shape
        cache = os.path.join(area.TERRAIN_DIR, "_osm")
        os.makedirs(cache, exist_ok=True)
        items = []
        for v in sorted({v for _, v in soilmap_pl.counties_for_bbox(m["bbox_wgs"])}):
            slug = VOIV_SLUG.get(soilmap_pl._norm(v))
            if not slug:
                continue
            pbf = os.path.join(cache, f"{slug}-latest.osm.pbf")
            if not os.path.exists(pbf):
                if progress:
                    progress(f"pobieranie OSM: {slug}")
                _download(GEOFABRIK.format(slug=slug), pbf)
            items += read_obstacles(pbf, m["bbox_wgs"])
        lay = rasterize_obstacles(items, m["bbox"], m["epsg"], shape)
    except Exception as e:                       # brak sieci, ULDK niedostępne: bez przeszkód, spróbujemy później
        log.warning("przeszkody OSM niedostępne dla %s: %s", area_id, e)
        return None
    np.savez_compressed(p, **lay)
    return lay


def obstacle_mask(area_id: str, fetch: bool = False) -> np.ndarray | None:
    """Jedna maska stałych przeszkód z OSM (zabudowa lub tory) albo None."""
    lay = obstacles(area_id, fetch=fetch)
    if lay is None:
        return None
    return lay["zabudowa"] | lay["tory"]


# ------------------------------------------------------------------------------------------------ wały (BDOT10k)
DIKE_KINDS = ("wał przeciwpowodziowy lub grobla",)


def dikes(area_id: str, fetch: bool = True):
    """Wały przeciwpowodziowe i groble z BDOT10k (OT_BUZM_L) jako maska siatki obszaru (bool) albo None.
    Pamięć podręczna: waly.npy w katalogu obszaru. Linie rasteryzowane z buforem 1 piksela, żeby woda nie
    "przeciekała" po skosie między pikselami."""
    import glob
    from trafficability import area
    d = area._dir(area_id)
    cp = os.path.join(d, "waly.npy")
    if os.path.exists(cp):
        return np.load(cp)
    p = os.path.join(d, "bdot_powiaty.json")
    if fetch and (not os.path.exists(p) or not all(
            glob_one(os.path.join(_bdot_dir(), t), "*OT_BUZM_L.shp") for t in json.load(open(p, encoding="utf-8")))):
        bdot_fetch(area_id)
    if not os.path.exists(p):
        return None
    files = []
    for t in json.load(open(p, encoding="utf-8")):
        files += glob.glob(os.path.join(_bdot_dir(), t, "*OT_BUZM_L.shp"))
    if not files:
        return None
    import shapefile
    from pyproj import Transformer
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    from shapely.geometry import box, shape
    from shapely.ops import transform
    m = area.load(area_id)
    x0, y0, x1, y1 = m["bbox"]
    w, h = int((x1 - x0) / 20), int((y1 - y0) / 20)
    t = Transformer.from_crs(2180, int(m["epsg"]), always_xy=True).transform
    bb = box(x0, y0, x1, y1)
    geoms = []
    for f in files:
        r = shapefile.Reader(f, encoding="utf-8")
        names = [fl[0] for fl in r.fields[1:]]
        for sr in r.iterShapeRecords():
            rec = dict(zip(names, sr.record))
            if str(rec.get("RODZAJ", "")) not in DIKE_KINDS:
                continue
            g = transform(t, shape(sr.shape.__geo_interface__))
            if g.intersects(bb):
                geoms.append(g.buffer(20))
    mask = rasterize([(g, 1) for g in geoms], out_shape=(h, w), transform=from_bounds(x0, y0, x1, y1, w, h),
                     fill=0, dtype="uint8").astype(bool) if geoms else np.zeros((h, w), bool)
    np.save(cp, mask)
    return mask
