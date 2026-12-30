"""raster_smooth.py — wygładzanie map z siatki Sentinel-2 (10 m) do pokazania
i do plików dla maszyn. Sam numpy + rasterio + shapely (bez scipy).

Siatka 10 m na polu kilku ha to kilkadziesiąt pikseli na bok — narysowana
1:1 wygląda jak schodki. Tu:
  * mapy ciągłe (plon względny) -> nakładka PNG w wysokiej rozdzielczości:
    interpolacja dwuliniowa + lekkie rozmycie, miękka krawędź analizowanego
    wnętrza, przycięcie do obrysu pola,
  * strefy (klasy 1..5) -> „głosowanie" rozmytych masek klas na gęstej
    siatce i poligony upraszczane RAZEM (shapely.coverage_simplify): gładkie
    granice bez szczelin i nakładek między strefami.
Wygładzanie zmienia wyłącznie rysunek/kształt granic; liczby (statystyki
stref, GeoTIFF) zostają z siatki analizy."""
import io
import logging
import math
import os

log = logging.getLogger("raster_smooth")

M_PER_DEG = 111320.0
OVERLAY_MAX_PX = 1024           # dłuższy bok nakładki PNG
OVERLAY_TAG = "2"               # wersja nakładki zapisana w PNG (tekst „poplon-smooth")
# kolory jak dotychczasowa nakładka (legenda w UI): 70% czerwień — 100% żółć — 130% zieleń
_STOPS = [(0.0, (192, 57, 43)), (0.5, (244, 208, 63)), (1.0, (30, 123, 52))]
_ALPHA = 210


# ---------------------------------------------------------------- filtry

def box_blur(a, r):
    """Rozmycie ≈ gaussowskie: 3 przejścia filtra pudełkowego (2r+1) po obu
    osiach, brzegi powielane."""
    import numpy as np
    out = np.asarray(a, dtype="float32")
    if r < 1:
        return out
    for _ in range(3):
        for axis in (0, 1):
            n = out.shape[axis]
            pad = [(0, 0), (0, 0)]
            pad[axis] = (r + 1, r)
            c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis, dtype="float64")
            hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
            lo = np.take(c, np.arange(0, n), axis=axis)
            out = ((hi - lo) / (2 * r + 1)).astype("float32")
    return out


def majority_upsample(lab, f: int, r: int):
    """Siatka klas (0 = poza analizą) -> f-krotnie gęstsza z wygładzonymi
    granicami: każda klasa jako maska 0/1 rozmyta promieniem r (komórki
    siatki docelowej), wygrywa najsilniejsza."""
    import numpy as np
    lab = np.asarray(lab)
    best = big = None
    for k in np.unique(lab):
        m = (lab == k).astype("float32")
        if f > 1:
            m = np.repeat(np.repeat(m, f, 0), f, 1)
        m = box_blur(m, r)
        if best is None:
            best, big = m, np.full(m.shape, k, dtype=lab.dtype)
        else:
            sel = m > best
            best = np.where(sel, m, best)
            big[sel] = k
    return big


def bilinear(a, f: int):
    import numpy as np
    def axis_idx(n):
        x = np.clip((np.arange(n * f) + 0.5) / f - 0.5, 0, n - 1)
        i0 = np.floor(x).astype(int)
        return i0, np.minimum(i0 + 1, n - 1), (x - i0).astype("float32")
    i0, i1, w = axis_idx(a.shape[0])
    a = a[i0, :] * (1 - w)[:, None] + a[i1, :] * w[:, None]
    j0, j1, w = axis_idx(a.shape[1])
    return a[:, j0] * (1 - w)[None, :] + a[:, j1] * w[None, :]


def upsample_cont(arr, f: int, soft=False):
    """Mapa ciągła z NaN -> (wartości, maska) na f-krotnie gęstszej siatce.
    Wartości przy brzegu najpierw „rozlewane" na sąsiednie NaN, żeby
    interpolacja nie ściągała krawędzi. soft=True: maska jako ułamek 0..1
    (do miękkiej krawędzi), inaczej bool."""
    import numpy as np
    valid = np.isfinite(arr)
    cur = np.where(valid, arr, 0.0).astype("float32")
    known = valid.astype("float32")
    for _ in range(4):
        num, den = box_blur(cur * known, 1), box_blur(known, 1)
        new = (known == 0) & (den > 1e-6)
        cur = np.where(new, num / np.maximum(den, 1e-6), cur)
        known = np.where(new, 1.0, known).astype("float32")
    fill = float(np.nanmean(arr[valid])) if valid.any() else 1.0
    cur = np.where(known > 0, cur, fill)
    val = box_blur(bilinear(cur, f), max(1, f // 4))
    m = box_blur(np.repeat(np.repeat(valid.astype("float32"), f, 0), f, 1), max(1, int(round(f * 0.5))))
    return val, (m if soft else m >= 0.5)


def scaled_transform(transform, f: int):
    """Transformacja siatki f-krotnie gęstszej (operator @ — `*` na Affine
    jest w rasterio/affine przestarzały i zgłasza ostrzeżenie)."""
    from rasterio.transform import Affine
    try:
        return transform @ Affine.scale(1.0 / f)
    except TypeError:                 # bardzo stare affine bez @
        return transform * Affine.scale(1.0 / f)


# ---------------------------------------------------------------- nakładka PNG

def _field_raster(field, shape, transform):
    """Obrys pola zrasteryzowany na gęstej siatce (True = w polu)."""
    import numpy as np
    from rasterio.features import rasterize
    geoms = [g for g in getattr(field, "geoms", [field]) if not g.is_empty]
    if not geoms:
        return np.ones(shape, dtype=bool)
    return rasterize([(g, 1) for g in geoms], out_shape=shape, transform=transform,
                     fill=0, dtype="uint8").astype(bool)


def overlay_png(rel, transform, field=None, max_px: int = OVERLAY_MAX_PX) -> bytes:
    """Mapa względna (średnia pola = 1.0, NaN poza analizą) -> PNG RGBA
    w wysokiej rozdzielczości na tym samym zasięgu co raster: gładki
    gradient 70–130%, miękka krawędź wnętrza, przycięcie do obrysu."""
    import numpy as np
    from PIL import Image, PngImagePlugin
    rel = np.asarray(rel, dtype="float32")
    f = int(max(2, min(16, max_px // max(1, max(rel.shape)))))
    val, soft = upsample_cont(rel, f, soft=True)
    t = np.clip((val - 0.7) / 0.6, 0, 1)
    rgba = np.zeros(val.shape + (4,), dtype="uint8")
    for c in range(3):
        rgba[..., c] = np.interp(t, [s[0] for s in _STOPS], [s[1][c] for s in _STOPS]).astype("uint8")
    alpha = np.clip((soft - 0.35) / 0.3, 0, 1)                 # miękka krawędź analizowanego wnętrza
    if field is not None:
        try:
            alpha = alpha * _field_raster(field, val.shape, scaled_transform(transform, f))
        except Exception as e:
            log.info("Przycięcie nakładki do obrysu pominięte: %s", e)
    rgba[..., 3] = (alpha * _ALPHA).astype("uint8")
    info = PngImagePlugin.PngInfo()
    info.add_text("poplon-smooth", OVERLAY_TAG)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG", optimize=True, pnginfo=info)
    return buf.getvalue()


def overlay_is_current(png_path: str) -> bool:
    try:
        from PIL import Image
        with Image.open(png_path) as im:
            return im.info.get("poplon-smooth") == OVERLAY_TAG
    except Exception:
        return False


def ensure_overlay(png_path: str, tif_path: str, field=None, normalize_mean=False) -> bool:
    """Leniwa aktualizacja starych nakładek (piksele 10 m) do wygładzonych —
    z zapisanego GeoTIFF, bez nowych zapytań satelitarnych. normalize_mean:
    raster w t/ha -> względny (÷ średnia pola). True, gdy przerysowano."""
    if overlay_is_current(png_path) or not os.path.exists(tif_path):
        return False
    try:
        import numpy as np
        import rasterio
        with rasterio.open(tif_path) as ds:
            arr, tr = ds.read(1).astype("float32"), ds.transform
        if normalize_mean:
            m = float(np.nanmean(arr)) if np.isfinite(arr).any() else 0.0
            if m <= 0:
                return False
            arr = arr / m
        data = overlay_png(arr, tr, field)
        tmp = png_path + ".tmp"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, png_path)
        return True
    except Exception as e:
        log.warning("Nie udało się wygładzić nakładki %s: %s", png_path, e)
        return False


# ---------------------------------------------------------------- strefy

def local_frame(transform, shape):
    """Współczynniki stopnie -> metry (lokalnie) i rozmiar piksela [m]."""
    lat0 = transform.f + transform.e * shape[0] / 2.0
    kx, ky = M_PER_DEG * max(0.2, math.cos(math.radians(lat0))), M_PER_DEG
    return kx, ky, min(abs(transform.a) * kx, abs(transform.e) * ky)


def generalize_zones(zones, transform, field=None, smooth_r_m: float = 5.0,
                     min_area_m2: float = 0.0, simplify_m: float = 3.0,
                     cell_m: float = 2.0, max_grid: int = 3000) -> dict:
    """Siatka stref (uint8, 0 = poza) -> gładkie poligony WGS84 bez szczelin
    i nakładek. smooth_r_m: promień wygładzania [m]; min_area_m2: fragmenty
    mniejsze doklejane do sąsiada; simplify_m: tolerancja upraszczania [m].
    Zwraca {"features": [(strefa, geom)], "lab": gęsta siatka klas, "f": krotność}."""
    import numpy as np
    import shapely
    from rasterio.features import shapes, sieve
    from shapely.geometry import shape
    from shapely.ops import transform as sh_transform

    zones = np.asarray(zones).astype("uint8")
    kx, ky, px_m = local_frame(transform, zones.shape)
    f = int(max(1, min(round(px_m / cell_m), max_grid // max(zones.shape))))
    cell = px_m / f
    lab = majority_upsample(zones, f, max(1, int(round(smooth_r_m / cell)))).astype("uint8")
    valid = lab > 0
    min_cells = int(min_area_m2 / (cell * cell)) if min_area_m2 else 0
    if min_cells > 1 and valid.any():
        lab = np.where(valid, sieve(lab, size=min_cells, mask=valid), 0).astype("uint8")
    tr_up = scaled_transform(transform, f)
    raw = [(shape(g), int(v)) for g, v in shapes(lab, mask=lab > 0, transform=tr_up) if int(v) > 0]
    if not raw:
        return {"features": [], "lab": lab, "f": f}
    to_m = lambda x, y, z=None: (np.asarray(x) * kx, np.asarray(y) * ky)
    from_m = lambda x, y, z=None: (np.asarray(x) / kx, np.asarray(y) / ky)
    geoms_m = np.array([sh_transform(to_m, g) for g, _ in raw], dtype=object)
    if simplify_m:
        try:
            geoms_m = shapely.coverage_simplify(geoms_m, simplify_m)
        except Exception as e:        # starsze GEOS: bez upraszczania (poprawne, tylko więcej punktów)
            log.warning("coverage_simplify niedostępne (%s) — granice bez uproszczenia", e)
    field_m = sh_transform(to_m, field).buffer(0) if field is not None else None
    feats = []
    for g_m, (_, k) in zip(geoms_m, raw):
        g_m = shapely.make_valid(g_m)
        if field_m is not None:
            g_m = g_m.intersection(field_m)
        for pg in getattr(g_m, "geoms", [g_m]):
            if pg.geom_type != "Polygon" or pg.is_empty or pg.area < 1.0:
                continue
            feats.append((k, sh_transform(from_m, pg)))
    return {"features": feats, "lab": lab, "f": f}


def zones_view_geojson(zones, transform, field, labels, colors) -> dict:
    """Strefy do pokazania na mapie w aplikacji: gładkie granice (promień
    ~pół piksela, bez dodatkowego sita — te same strefy co w tabeli)."""
    from shapely.geometry import mapping
    g = generalize_zones(zones, transform, field, smooth_r_m=5.0, min_area_m2=0.0, simplify_m=3.0)
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": mapping(geom),
         "properties": {"zone": k, "label": labels[k - 1], "color": colors[k - 1]}}
        for k, geom in g["features"]]}
