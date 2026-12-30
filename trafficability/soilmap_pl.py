"""Mapa glebowo-rolnicza (kompleksy przydatności) z usługi INSPIRE GUGiK — gleba dla obszarów terenu w Polsce.

Źródło: Polska usługa pobierania predefiniowanego INSPIRE dla tematu Gleba (ATOM, zbiór SO1, "brak ograniczeń"),
paczki wojewódzkie (np. podlaskie_25k.zip) z plikami powiatów (RAR) -> SoilBody_XSLT.gml. Każdy wielokąt ma
etykietę kompleksu przydatności rolniczej (1-9, 10-14 górskie, 1z-3z użytki zielone) albo Ls (las), Tz (zabudowa),
W (woda), N (nieużytki). Tekstury przypisane kompleksom są TYPOWE dla kompleksu (opis IUNG), nie zmierzone.

Użytki zielone słabe (3z) i średnie (2z) bywają albo torfem/murszem w dolinie, albo suchym piaskiem; rozstrzyga
radar: wiosenny wzrost VV (okno bezlistne) >= ORGANIC_LEAF_DB -> gleba organiczna. W pilotażu Białowieża
3z = dolina Narewki (mediana +1,15 dB, 33% w strefie bariery), kompleksy orne 4-7 = suche piaski (ok. 0 dB).

Powiaty obszaru: ULDK GUGiK (GetCountyByXY). Pliki RAR: unrar-cffi (pip, opcjonalnie) albo narzędzie systemowe:
tar.exe z Windows 10/11, bsdtar, 7-Zip, unrar.
"""
from __future__ import annotations

import gzip
import io
import json
import logging
import os
import re
import unicodedata
import zipfile

import numpy as np

log = logging.getLogger("trafficability.soilmap_pl")

ATOM_SO1 = ("http://mapy.geoportal.gov.pl/wss/service/ATOM/httpauth/atom/SO?spatial_dataset_identifier_code=SO1"
            "&spatial_dataset_identifier_namespace=PL.PZGiK.000.SO.3.3")
ULDK = "https://uldk.gugik.gov.pl/"
SOURCE = "Mapa glebowo-rolnicza, kompleksy przydatności (GUGiK, INSPIRE Gleba SO1)"
ORGANIC_LEAF_DB = 0.8

# kompleks -> (piasek %, ił %, materia organiczna %), typowe wartości dla kompleksu (orientacyjnie)
KOMPLEKS_SOIL = {
    "1": (30, 20, 2.5), "2": (40, 18, 2.0), "3": (45, 18, 2.0), "4": (60, 12, 1.8), "5": (70, 8, 1.6),
    "6": (82, 4, 1.3), "7": (90, 2, 1.0), "8": (30, 28, 3.0), "9": (70, 7, 4.0),
    "10": (45, 15, 3.0), "11": (45, 15, 3.0), "12": (55, 10, 3.0), "13": (55, 10, 3.0), "14": (55, 10, 3.0),
    "1z": (40, 18, 4.0),
    "2z": (65, 8, 6.0), "3z": (80, 4, 3.0),            # wersje mineralne; organiczne niżej
}
ORGANIC = {"2z": (40, 5, 22.0), "3z": (30, 5, 40.0)}  # mursz na torfie (2z) i torf (3z), gdy radar widzi wiosenne podtopienia
NAMES = {"Ls": "las", "Tz": "zabudowa", "W": "woda", "N": "nieużytki", "RN": "rola nieprzydatna", "WN": "wody/nieużytki"}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s.replace("powiat", "").replace("m.", "miasto"))


# ------------------------------------------------------------------------------------------------ pobieranie
def counties_for_bbox(bbox_wgs, n: int = 3, get=None) -> set:
    """{(powiat, województwo)} w siatce n x n punktów prostokąta (ULDK)."""
    import requests
    get = get or (lambda url, params: requests.get(url, params=params, timeout=30).text)
    lo, la, hi, ha = bbox_wgs
    out = set()
    for y in np.linspace(la, ha, n):
        for x in np.linspace(lo, hi, n):
            txt = get(ULDK, {"request": "GetCountyByXY", "xy": f"{x:.6f},{y:.6f},4326", "result": "county,voivodeship"})
            lines = [ln.strip() for ln in txt.strip().splitlines()]
            if len(lines) >= 2 and lines[0] == "0" and "|" in lines[1]:
                c, v = lines[1].split("|", 1)
                out.add((c.strip(), v.strip()))
    return out


def atom_packages(get=None) -> list:
    """[(nazwa_pliku, url, bajty)] paczek wojewódzkich z kanału ATOM."""
    import requests
    get = get or (lambda url: requests.get(url, timeout=60).text)
    txt = get(ATOM_SO1)
    out = []
    for m in re.finditer(r'<link href="([^"]+download[^"]+)"[^>]*length="(\d+)"', txt):
        url = m.group(1).replace("&amp;", "&")
        name = re.search(r"name=([^&]+)", url).group(1)
        out.append((name, url, int(m.group(2))))
    return out


def pick_package(voiv: str, packages: list):
    """Paczka województwa: najpierw 1:5000, potem 1:25000."""
    key = _norm(voiv)[:6]
    cand = [p for p in packages if _norm(p[0].split("_")[0])[:6] == key]
    cand.sort(key=lambda p: 0 if "_5k" in p[0] else 1)
    return cand[0] if cand else None


def _download(url: str, path: str):
    import requests
    tmp = path + ".part"
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    os.replace(tmp, path)


RAR_TOOLS = (
    ("tar", ["{exe}", "-xf", "{rar}", "-C", "{out}"]),            # Windows 10/11: tar.exe = bsdtar (libarchive)
    ("bsdtar", ["{exe}", "-xf", "{rar}", "-C", "{out}"]),
    ("7z", ["{exe}", "x", "-y", "-o{out}", "{rar}"]),
    (r"C:\Program Files\7-Zip\7z.exe", ["{exe}", "x", "-y", "-o{out}", "{rar}"]),
    ("unrar", ["{exe}", "x", "-y", "{rar}", "{out}"]),
)


def _find_soilbody(folder: str) -> str | None:
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(".gml") and "soilbody" in f.lower():
                return os.path.join(root, f)
    return None


def _rar_soilbody(data: bytes) -> bytes:
    """SoilBody*.gml z archiwum RAR (w pamięci): unrar-cffi, a bez niego narzędzie systemowe (tar/bsdtar, 7-Zip,
    unrar). Na Linuksie zwykły tar (GNU) nie czyta RAR, więc go pomijamy."""
    try:
        from unrar.cffi import rarfile as rf             # pip install unrar-cffi (nie wszędzie są gotowe paczki)
    except ImportError:
        rf = None
    import shutil
    import subprocess
    import sys
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        rar = os.path.join(tmp, "powiat.rar")
        with open(rar, "wb") as fh:
            fh.write(data)
        if rf is not None:
            z = rf.RarFile(rar)
            name = next(n for n in z.namelist() if n.lower().endswith(".gml") and "soilbody" in n.lower())
            return z.read(name)
        errors = []
        for tool, cmd in RAR_TOOLS:
            if tool == "tar" and not sys.platform.startswith("win"):
                continue
            exe = tool if os.path.isabs(tool) and os.path.exists(tool) else shutil.which(tool)
            if not exe:
                continue
            out = os.path.join(tmp, "x")
            os.makedirs(out, exist_ok=True)
            try:
                subprocess.run([c.format(exe=exe, rar=rar, out=out) for c in cmd], check=True, capture_output=True,
                               timeout=300)
            except Exception as e:                       # np. tar bez obsługi RAR
                errors.append(f"{tool}: {str(e)[:80]}")
                shutil.rmtree(out, ignore_errors=True)
                continue
            f = _find_soilbody(out)
            if f:
                with open(f, "rb") as fh:
                    return fh.read()
            errors.append(f"{tool}: brak SoilBody w archiwum")
        raise RuntimeError("Nie umiem rozpakować RAR z mapą glebową. Zainstaluj 7-Zip albo pip install unrar-cffi. "
                           + "; ".join(errors))


def county_gml(zip_path: str, county: str) -> bytes:
    """SoilBody GML powiatu z paczki wojewódzkiej (RAR, ZIP albo GML w środku)."""
    key = _norm(county)
    with zipfile.ZipFile(zip_path) as z:
        members = [n for n in z.namelist() if not n.endswith("/")]
        hit = [n for n in members if _norm(os.path.splitext(os.path.basename(n))[0]) == key] or \
              [n for n in members if key and key in _norm(os.path.basename(n))]
        if not hit and len(members) == 1:          # paczka z jednym plikiem na całe województwo
            hit = members
        if not hit:
            raise KeyError(f"brak powiatu {county} w {os.path.basename(zip_path)}")
        data = z.read(hit[0])
    low = hit[0].lower()
    if low.endswith(".rar"):
        return _rar_soilbody(data)
    if low.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as z2:
            name = next(n for n in z2.namelist() if n.lower().endswith(".gml") and "soilbody" in n.lower())
            return z2.read(name)
    return data


# ------------------------------------------------------------------------------------------------ GML
def parse_soilbody(gml: bytes, bbox_wgs=None) -> list:
    """[(shapely geometry lon/lat, etykieta)] z SoilBody GML; opcjonalnie tylko przecinające bbox."""
    from lxml import etree
    from pyproj import Transformer
    from shapely.geometry import MultiPolygon, Polygon, box
    ns_so = None
    aoi = box(*bbox_wgs) if bbox_wgs else None
    t2180 = Transformer.from_crs(2180, 4326, always_xy=True)
    out = []
    for _, el in etree.iterparse(io.BytesIO(gml), events=("end",)):
        if not el.tag.endswith("}SoilBody"):
            continue
        ns_so = ns_so or el.tag[1:].split("}")[0]
        lab = (el.findtext(f"{{{ns_so}}}soilBodyLabel") or "").strip()
        polys = []
        for pg in el.iter("{http://www.opengis.net/gml/3.2}Polygon"):
            srs = pg.get("srsName", "")
            rings = []
            for pl in pg.iter("{http://www.opengis.net/gml/3.2}posList"):
                v = np.array(pl.text.split(), float).reshape(-1, 2)
                if "2180" in srs:      # urn EPSG::2180: northing, easting
                    x, y = t2180.transform(v[:, 1], v[:, 0])
                    v = np.column_stack([x, y])
                else:                  # EPSG:4258/4326 w urn: lat, lon
                    v = v[:, ::-1]
                rings.append(v)
            if rings and len(rings[0]) >= 4:
                polys.append(Polygon(rings[0], rings[1:]))
        el.clear()
        if not polys:
            continue
        g = (MultiPolygon(polys) if len(polys) > 1 else polys[0]).buffer(0)
        if aoi is None or g.intersects(aoi):
            out.append((g, lab))
    return out


def save_features(feats: list, path: str):
    from shapely.geometry import mapping
    fc = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"k": k}, "geometry": mapping(g)}
                                                    for g, k in feats]}
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(fc, fh)


def load_features(path: str) -> list:
    from shapely.geometry import shape
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        fc = json.load(fh)
    return [(shape(f["geometry"]), f["properties"]["k"]) for f in fc["features"]]


def features_for_area(bbox_wgs, cache_dir: str, progress=None) -> list:
    """Kontury kompleksów dla prostokąta: ULDK -> paczki ATOM (pamięć podręczna) -> GML powiatów."""
    from shapely.geometry import box
    os.makedirs(cache_dir, exist_ok=True)
    counties = counties_for_bbox(bbox_wgs)
    if not counties:
        raise RuntimeError("obszar poza Polską albo ULDK nie odpowiada")
    packages = None
    feats = []
    aoi = box(*bbox_wgs)
    for county, voiv in sorted(counties):
        cpath = os.path.join(cache_dir, f"{_norm(voiv)}_{_norm(county)}.geojson.gz")
        if not os.path.exists(cpath):
            packages = packages or atom_packages()
            pkg = pick_package(voiv, packages)
            if pkg is None:
                log.warning("brak paczki mapy glebowej dla województwa %s", voiv)
                continue
            zpath = os.path.join(cache_dir, pkg[0])
            if not os.path.exists(zpath) or os.path.getsize(zpath) != pkg[2]:
                if progress:
                    progress(f"pobieranie mapy glebowej {pkg[0]} ({pkg[2] // 1_000_000} MB)")
                _download(pkg[1], zpath)
            if progress:
                progress(f"mapa glebowa: {county}")
            try:
                save_features(parse_soilbody(county_gml(zpath, county), bbox_wgs), cpath)
            except Exception as e:                 # jeden powiat bez mapy nie przekreśla pozostałych
                log.warning("mapa glebowa %s (%s): %s", county, voiv, e)
                save_features([], cpath)           # znacznik: bez tego paczka (do 400 MB) pobierałaby się przy każdym
                continue                           # przeliczeniu, bo kasujemy ją po wycięciu powiatów
        feats += [(g, k) for g, k in load_features(cpath) if g.intersects(aoi)]
    for z in {os.path.join(cache_dir, p) for p in os.listdir(cache_dir) if p.endswith(".zip")}:
        try:                                       # paczki wojewódzkie (do 400 MB) po wycięciu powiatów niepotrzebne;
            os.remove(z)                           # przy nowym powiecie pobiorą się ponownie
        except OSError:
            pass
    return feats


# ------------------------------------------------------------------------------------------------ siatka
def rasterize(feats: list, bbox, epsg: int, shape) -> np.ndarray:
    """Etykiety kompleksów w siatce obszaru (str, '' = brak)."""
    from pyproj import Transformer
    from rasterio import features as rfeat
    from rasterio.transform import from_bounds
    from shapely.geometry import mapping
    from shapely.ops import transform
    h, w = shape
    codes = sorted({k for _, k in feats})
    if not codes:
        return np.full(shape, "", dtype=object)
    idx = {c: i + 1 for i, c in enumerate(codes)}
    tr = Transformer.from_crs(4326, epsg, always_xy=True).transform
    ras = rfeat.rasterize([(mapping(transform(tr, g)), idx[k]) for g, k in feats], out_shape=(h, w),
                          transform=from_bounds(*bbox, w, h), fill=0, dtype="uint16")
    lut = np.array([""] + codes, dtype=object)
    return lut[ras]


def merge_with_grid(labels: np.ndarray, grid: dict, leafoff_db: np.ndarray | None = None, valley=None) -> tuple[dict, np.ndarray]:
    """Nadpisuje teksturę SoilGrids tam, gdzie jest kompleks rolniczy; 2z/3z z podtopieniami -> mursz/torf.
    Zwraca (siatka gleby, maska 'z mapy glebowej')."""
    from trafficability import s1_archive as s1
    out = {k: np.array(v, dtype=np.float32, copy=True) for k, v in grid.items()}
    wet = np.zeros(labels.shape, bool)
    if leafoff_db is not None:
        wet = np.nan_to_num(s1.box_mean(leafoff_db, 2), nan=0.0) >= ORGANIC_LEAF_DB
    if valley is not None:                         # dno doliny (niski HAND): 2z/3z to tam zwykle mursz albo torf
        wet = wet | np.asarray(valley, bool)
    used = np.zeros(labels.shape, bool)
    for code, (sand, clay, om) in KOMPLEKS_SOIL.items():
        sel = labels == code
        if not sel.any():
            continue
        out["sand_pct"][sel], out["clay_pct"][sel], out["om_pct"][sel] = sand, clay, om
        if code in ORGANIC:
            o = sel & wet
            s2, c2, om2 = ORGANIC[code]
            out["sand_pct"][o], out["clay_pct"][o], out["om_pct"][o] = s2, c2, om2
        used |= sel
    return out, used
