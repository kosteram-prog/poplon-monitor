"""yield_report.py — raport PDF analizy wieloletniej stref plonu.

Jak report_pdf.py: dokument budowany WYŁĄCZNIE z już policzonych plików
analizy (uploads/yield_analyses/<id>/) i jej statystyk — bez nowych zapytań
do Copernicus. Zawartość: płodozmian z plonami, mapki względne z każdego
roku, mapa stref z wielolecia, tabela stref z dawkami nawozu (jeśli
ustawione), próby glebowe per strefa, zastrzeżenia metodyczne.

Czcionka: DejaVu Sans (z pakietu matplotlib — zawsze dostępna, pełne
polskie znaki; standardowa Helvetica reportlaba ich nie ma).

=== WERSJA 2 — przeprojektowany layout ===
Kolorowy nagłówek strony, karty KPI, nowoczesne tabele z alternating rows,
ramki wokół map, numeracja stron, nowa paleta kolorów."""
import io
import json
from typing import Optional
import logging
import math
import os
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image, PageBreak, KeepTogether, Flowable)
from reportlab.graphics.shapes import Drawing, Rect, String

import yield_mvi as ym
import yield_multi as ymu

log = logging.getLogger("yield_report")

_FONT = "PoplonDejaVu"
TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"

# ── Nowoczesna paleta kolorów ──
_C_PRIMARY   = "#1B5E20"   # ciemna zieleń — nagłówki, akcenty
_C_PRIMARY_L = "#2E7D32"   # jaśniejsza zieleń
_C_ACCENT    = "#43A047"   # aktywna zieleń
_C_BG_DARK   = "#263238"   # ciemne tło nagłówka strony
_C_BG_LIGHT  = "#F5F7F3"   # jasne tło alternating row
_C_BG_HEAD   = "#1B5E20"   # nagłówek tabeli
_C_HEAD_TXT  = "#FFFFFF"   # tekst nagłówka tabeli
_C_GRID      = "#C8E6C9"   # siatka tabeli
_C_BORDER    = "#A5D6A7"   # ramki dekoracyjne
_C_TEXT      = "#212121"   # tekst body
_C_TEXT_SEC  = "#616161"   # tekst drugorzędny
_C_WARN      = "#F57F17"   # ostrzeżenia


def _register_fonts():
    if _FONT in pdfmetrics.getRegisteredFontNames():
        return
    base = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    pdfmetrics.registerFont(TTFont(_FONT, os.path.join(base, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont(_FONT + "-Bold", os.path.join(base, "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont(_FONT + "-Oblique", os.path.join(base, "DejaVuSans-Oblique.ttf")))


def _styles():
    st = getSampleStyleSheet()
    def add(name, **kw):
        st.add(ParagraphStyle(name=name, **kw))
    add("YH1", parent=st["Heading1"], fontName=_FONT + "-Bold", fontSize=18,
        textColor=colors.HexColor(_C_PRIMARY), spaceAfter=2, spaceBefore=0)
    add("YH2", parent=st["Heading2"], fontName=_FONT + "-Bold", fontSize=12,
        textColor=colors.HexColor(_C_PRIMARY), spaceBefore=10, spaceAfter=5,
        borderWidth=0, borderPadding=0)
    add("YH3", parent=st["Heading3"], fontName=_FONT + "-Bold", fontSize=10,
        textColor=colors.HexColor(_C_PRIMARY_L), spaceBefore=6, spaceAfter=3)
    add("YBody", parent=st["Normal"], fontName=_FONT, fontSize=9, leading=13,
        textColor=colors.HexColor(_C_TEXT))
    add("YBodyCenter", parent=st["Normal"], fontName=_FONT, fontSize=9, leading=13,
        textColor=colors.HexColor(_C_TEXT), alignment=TA_CENTER)
    add("YCaveat", parent=st["Normal"], fontName=_FONT + "-Oblique", fontSize=7.5,
        textColor=colors.HexColor(_C_TEXT_SEC), leading=10)
    add("YCaption", parent=st["Normal"], fontName=_FONT, fontSize=7.8, leading=10,
        textColor=colors.HexColor(_C_TEXT_SEC))
    add("YKpiValue", parent=st["Normal"], fontName=_FONT + "-Bold", fontSize=16,
        textColor=colors.HexColor(_C_PRIMARY), alignment=TA_CENTER, leading=18)
    add("YKpiLabel", parent=st["Normal"], fontName=_FONT, fontSize=7,
        textColor=colors.HexColor(_C_TEXT_SEC), alignment=TA_CENTER, leading=9)
    return st


def _fmt(v, suffix="", nd=1):
    if v is None:
        return "—"
    if isinstance(v, float):
        v = round(v, nd)
        if v == int(v):
            v = int(v)
    return f"{v}{suffix}"


# ── Flowables dekoracyjne ──

class _HRule(Flowable):
    """Cienka kolorowa linia separująca sekcje."""
    def __init__(self, width, color=_C_BORDER, thickness=0.6):
        super().__init__()
        self.w = width
        self.color = color
        self.thickness = thickness
        self.height = 2 * mm

    def draw(self):
        self.canv.setStrokeColor(colors.HexColor(self.color))
        self.canv.setLineWidth(self.thickness)
        self.canv.line(0, 1 * mm, self.w, 1 * mm)


class _SectionHeader(Flowable):
    """Nagłówek sekcji z kolorowym paskiem bocznym."""
    def __init__(self, text, width):
        super().__init__()
        self.text = text
        self.w = width
        self.height = 8 * mm

    def draw(self):
        # pasek boczny
        self.canv.setFillColor(colors.HexColor(_C_ACCENT))
        self.canv.roundRect(-2 * mm, 0, 3 * mm, self.height, 1.2 * mm, fill=1, stroke=0)
        # tekst
        self.canv.setFont(_FONT + "-Bold", 12)
        self.canv.setFillColor(colors.HexColor(_C_PRIMARY))
        self.canv.drawString(4 * mm, 2.2 * mm, self.text)


class _KpiCard(Flowable):
    """Mała karta KPI z wartością i etykietą, kolorowe tło."""
    def __init__(self, value, label, width=40*mm, height=18*mm, color=_C_BG_LIGHT, accent=_C_ACCENT):
        super().__init__()
        self.value = str(value)
        self.label = label
        self.width = width
        self.height = height
        self.color = color
        self.accent = accent

    def draw(self):
        c = self.canv
        # tło karty
        c.setFillColor(colors.HexColor(self.color))
        c.setStrokeColor(colors.HexColor(self.accent))
        c.setLineWidth(0.8)
        c.roundRect(0, 0, self.width, self.height, 2 * mm, fill=1, stroke=1)
        # akcent górny
        c.setFillColor(colors.HexColor(self.accent))
        c.roundRect(0, self.height - 2.8 * mm, self.width, 2.8 * mm, 2 * mm, fill=1, stroke=0)
        c.rect(0, self.height - 2.8 * mm, self.width, 1.2 * mm, fill=1, stroke=0)
        # wartość
        c.setFont(_FONT + "-Bold", 14)
        c.setFillColor(colors.HexColor(_C_PRIMARY))
        c.drawCentredString(self.width / 2, 6.5 * mm, self.value)
        # etykieta
        c.setFont(_FONT, 6.5)
        c.setFillColor(colors.HexColor(_C_TEXT_SEC))
        c.drawCentredString(self.width / 2, 2.5 * mm, self.label)


def _kpi_row(stats, page_width):
    """Wiersz 4 kart KPI: pow. pola, lata, CV, stabilność."""
    cards = [
        _KpiCard(_fmt(stats.get("field_area_ha"), " ha", 2), "Pow. pola"),
        _KpiCard(f'{stats.get("years_ok", "—")}/{len(stats.get("years", []))}', "Lata w analizie"),
        _KpiCard(_fmt(stats.get("cv_pct"), "%"), "Rozrzut plonu (CV)"),
        _KpiCard(_fmt(stats.get("stable_share_pct"), "%"), "Miejsca stabilne"),
    ]
    t = Table([cards], colWidths=[page_width / 4] * 4)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 3),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
    return t


# ── Nagłówek / stopka strony ──

def _page_header_footer(canvas, doc, title):
    """Rysuje kolorowy pasek u góry i stopkę z numerem strony."""
    w, h = A4
    canvas.saveState()
    # pasek nagłówka — gradient-like: ciemny prostokąt + jasny akcent
    canvas.setFillColor(colors.HexColor(_C_BG_DARK))
    canvas.rect(0, h - 13 * mm, w, 13 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.HexColor(_C_ACCENT))
    canvas.rect(0, h - 13.6 * mm, w, 0.8 * mm, fill=1, stroke=0)
    # tytuł w nagłówku
    canvas.setFont(_FONT + "-Bold", 8.5)
    canvas.setFillColor(colors.HexColor("#E8F5E9"))
    canvas.drawString(14 * mm, h - 9 * mm, title)
    # data po prawej
    canvas.setFont(_FONT, 7)
    canvas.setFillColor(colors.HexColor("#A5D6A7"))
    canvas.drawRightString(w - 14 * mm, h - 9 * mm, datetime.now().strftime("%Y-%m-%d"))
    # stopka
    canvas.setStrokeColor(colors.HexColor(_C_GRID))
    canvas.setLineWidth(0.4)
    canvas.line(14 * mm, 10 * mm, w - 14 * mm, 10 * mm)
    canvas.setFont(_FONT, 6.5)
    canvas.setFillColor(colors.HexColor(_C_TEXT_SEC))
    canvas.drawString(14 * mm, 6.5 * mm, "Poplon Monitor — strefy plonu z wielolecia")
    canvas.drawRightString(w - 14 * mm, 6.5 * mm, f"str. {doc.page}")
    canvas.restoreState()


# ── Rastry i współrzędne ──

def _read_tif(path):
    import rasterio
    with rasterio.open(path) as ds:
        return ds.read(1), ds.bounds


def _merc(lat, lon, z):
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    lat_r = math.radians(lat)
    y = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n
    return x, y


# ── Mapy: wygładzony render, podkład w wysokim zoomie ──
#
# Raster Sentinel-2 ma 10 m piksela — na polu 6 ha to ok. 35×40 pikseli,
# więc rysowany 1:1 wygląda jak schodki. Do RAPORTU (wyłącznie wizualnie)
# siatka jest nadpróbkowana f-krotnie i wygładzona:
#   * strefy/dawki — „głosowanie” wygładzonych masek każdej klasy (granice
#     stref przesuwają się co najwyżej o ułamek piksela, bez dziur i nakładek;
#     żadna strefa nie znika i nie powstaje nowa),
#   * mapy względne — interpolacja dwuliniowa + lekkie rozmycie,
# a całość jest przycinana do prawdziwego obrysu działki (clip_path).
# Liczby w tabelach, pliki SHP i GeoTIFF dalej pochodzą z siatki 10 m.

_MAP_DPI = 240                 # ~250 dpi przy szerokości mapy w PDF
_MAX_UPSAMPLE_PX = 1600        # górna granica rozmiaru siatki po nadpróbkowaniu
_BASEMAP_MAX_PX = 1800         # maks. szerokość podkładu w pikselach
_BASEMAP_MAX_TILES = 48
_BASEMAP_CACHE_V = 2           # zmiana wersji -> ponowne pobranie (stary cache był z zoom 17)
_EDGE_GREY = "#bdbdbd"


def _basemap(adir, bb, max_tiles=None, target_px=None):
    """Podkład satelitarny (Esri World Imagery) przycięty do bbox pola.
    Zoom 18 dla małych pól (ok. 0,6 m/piksel), niżej dla dużych. Esri dla
    braków zwraca szary kafelek „Map data not yet available” z kodem 200 —
    takie kafelki są wykrywane i wtedy próbujemy zoomu niżej.
    Cache w katalogu analizy (_podklad.png). Brak sieci -> None."""
    import numpy as np
    cache, meta = os.path.join(adir, "_podklad.png"), os.path.join(adir, "_podklad.json")
    try:
        if os.path.exists(cache) and os.path.exists(meta):
            from PIL import Image as PILImage
            with open(meta, encoding="utf-8") as f:
                m = json.load(f)
            if m.get("bounds") == list(bb) and m.get("v") == _BASEMAP_CACHE_V:
                return np.asarray(PILImage.open(cache).convert("RGB"))
    except Exception:
        pass
    try:
        import requests
        from PIL import Image as PILImage, ImageStat
    except Exception:
        return None

    def width_px(z):
        return (_merc(bb[1], bb[2], z)[0] - _merc(bb[1], bb[0], z)[0]) * 256

    def fetch(z, sess):
        x0, y_top = _merc(bb[3], bb[0], z)          # lewy-górny
        x1, y_bot = _merc(bb[1], bb[2], z)          # prawy-dolny (y kafelków rośnie w dół)
        tx0, tx1, ty0, ty1 = int(x0), int(x1), int(y_top), int(y_bot)
        if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) > (max_tiles or _BASEMAP_MAX_TILES):
            raise ValueError("za dużo kafelków")
        im = PILImage.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                r = sess.get(TILE_URL.format(z=z, x=tx, y=ty), timeout=5)
                r.raise_for_status()
                tile = PILImage.open(io.BytesIO(r.content)).convert("RGB")
                if ImageStat.Stat(tile.convert("L")).stddev[0] < 3.0:
                    raise ValueError(f"kafelek zastępczy na zoomie {z}")
                im.paste(tile, ((tx - tx0) * 256, (ty - ty0) * 256))
        return im.crop((int((x0 - tx0) * 256), int((y_top - ty0) * 256),
                        int((x1 - tx0) * 256), int((y_bot - ty0) * 256)))

    z = 18
    while z > 12 and width_px(z) > (target_px or _BASEMAP_MAX_PX):
        z -= 1
    last_err = None
    with requests.Session() as sess:
        for zz in range(z, max(12, z - 2) - 1, -1):
            try:
                im = fetch(zz, sess)
                im.save(cache)
                with open(meta, "w", encoding="utf-8") as f:
                    json.dump({"bounds": list(bb), "zoom": zz, "v": _BASEMAP_CACHE_V}, f)
                return np.asarray(im)
            except Exception as e:
                last_err = e
    log.info("Podkład satelitarny niedostępny (%s) — mapa na jasnym tle.", last_err)
    return None


def _scalebar_north(ax, bb, fg, rose=True):
    halo = [pe.withStroke(linewidth=2.5, foreground="black" if fg == "white" else "white")]
    lat_mid = (bb[1] + bb[3]) / 2.0
    m_per_deg = 111320.0 * max(0.2, math.cos(math.radians(lat_mid)))
    width_m = (bb[2] - bb[0]) * m_per_deg
    L = next((l for l in (2000, 1000, 500, 200, 100, 50, 20) if l < width_m * 0.35), 20)
    dx = L / m_per_deg
    xs = bb[0] + (bb[2] - bb[0]) * 0.045
    ys = bb[1] + (bb[3] - bb[1]) * 0.055
    ax.plot([xs, xs + dx], [ys - (bb[3]-bb[1])*0.003, ys - (bb[3]-bb[1])*0.003],
            color="black", lw=5.5, solid_capstyle="butt", zorder=8, alpha=0.25)
    ax.plot([xs, xs + dx], [ys, ys], color="black" if fg == "white" else "white",
            lw=4.5, solid_capstyle="butt", zorder=9)
    ax.plot([xs, xs + dx], [ys, ys], color=fg, lw=2.0, solid_capstyle="butt", zorder=10)
    ax.text(xs + dx / 2, ys + (bb[3] - bb[1]) * 0.022, f"{L} m", ha="center", va="bottom",
            fontsize=7, fontweight="bold", color=fg, path_effects=halo, zorder=10)
    if not rose:
        return
    # róża północy kotwiczona w prawym-górnym rogu z przesunięciem w PUNKTACH —
    # zawsze okrągła i tej samej wielkości, także na polach wąskich/wydłużonych
    from matplotlib.transforms import ScaledTranslation
    def off(dx, dy):
        return ax.transAxes + ScaledTranslation(dx / 72.0, dy / 72.0, ax.figure.dpi_scale_trans)
    ax.plot([1], [1], marker="o", markersize=20, transform=off(-17, -17), clip_on=False,
            markerfacecolor=(0, 0, 0, 0.45), markeredgecolor=fg, markeredgewidth=1.2, zorder=9)
    ax.annotate("", xy=(1, 1), xycoords=off(-17, -9), xytext=(1, 1), textcoords=off(-17, -24),
                arrowprops=dict(arrowstyle="-|>", color=fg, lw=1.8), zorder=10)
    ax.text(1, 1, "N", transform=off(-17, -29), ha="center", va="top",
            fontsize=7.5, fontweight="bold", color=fg, path_effects=halo, zorder=10)


_DOSE_CMAP = ["#f7fbe8", "#d9efb4", "#a8d98a", "#6dbf6a", "#35994a", "#12703a", "#05482a"]


def _box_blur(a, r):
    return ymu.box_blur(a, r)


def _upfactor(shape):
    return int(max(2, min(12, _MAX_UPSAMPLE_PX // max(1, max(shape)))))


def _upsample_labels(lab, f):
    """Siatka klas (0 = poza analizą) -> f-krotnie gęstsza, z wygładzonymi
    granicami (promień ~pół piksela źródłowego — tylko wizualnie)."""
    return ymu.majority_upsample(lab, f, max(1, int(round(f * 0.5))))


def _bilinear(a, f):
    import raster_smooth as rs
    return rs.bilinear(a, f)


def _upsample_cont(arr, f):
    """Mapa ciągła z NaN -> (wartości, maska) na f-krotnie gęstszej siatce."""
    import raster_smooth as rs
    return rs.upsample_cont(arr, f)


def _geom_path(geom):
    """(Multi)Polygon z dziurami -> matplotlib Path (współrzędne mapy)."""
    from matplotlib.path import Path
    verts, codes = [], []
    for poly in getattr(geom, "geoms", [geom]):
        if poly.geom_type != "Polygon" or poly.is_empty:
            continue
        for ring in [poly.exterior] + list(poly.interiors):
            xy = list(ring.coords)
            verts += xy
            codes += [Path.MOVETO] + [Path.LINETO] * (len(xy) - 2) + [Path.CLOSEPOLY]
    return Path(verts, codes) if verts else None


def _field_clip(ax, wkt_str):
    """Niewidoczny patch obrysu działki — do przycinania warstw (clip_path)."""
    if not wkt_str:
        return None
    try:
        from shapely import wkt as shapely_wkt
        from matplotlib.patches import PathPatch
        path = _geom_path(shapely_wkt.loads(wkt_str))
        if path is None:
            return None
        patch = PathPatch(path, facecolor="none", edgecolor="none", transform=ax.transData)
        ax.add_patch(patch)
        return patch
    except Exception:
        return None


def _class_borders(ax, lab, extent, zorder=4):
    """Cienkie białe granice między klasami (i na skraju analizowanego wnętrza)."""
    import numpy as np
    H, W = lab.shape
    l, r, b, t = extent
    xs = l + (np.arange(W) + 0.5) * (r - l) / W
    ys = b + (np.arange(H) + 0.5) * (t - b) / H          # rosnąco (wiersze odwrócone niżej)
    flip = lab[::-1]
    r = max(1, int(round(max(H, W) / 400)))       # lekkie wygładzenie samej linii
    for k in np.unique(lab):
        if k == 0:
            continue
        ax.contour(xs, ys, _box_blur((flip == k).astype("float32"), r), levels=[0.5],
                   colors="white", linewidths=0.7, alpha=0.9, zorder=zorder,
                   antialiased=True)


def _map_png(adir, analysis, kind, year=None, dpi=_MAP_DPI, fert=None, bare=None, classic=False,
             legend=True):
    """Renderuje mapę do JPEG: kind='zones' (strefy 1..5), 'dose' (dawka
    zabiegu) albo 'rel' (mapa względna roku). Wygładzona siatka przycięta do
    obrysu działki, podkład satelitarny, skala, północ, legenda."""
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    if bare is None and not classic and _strip_frame(analysis) is not None:
        return _strip_map_png(adir, analysis, kind, year=year, dpi=dpi, fert=fert)
    pal = levels = vec = None
    if kind == "sat":                     # sam podkład i obrys (mapa pasa)
        arr, bounds = _read_tif(os.path.join(adir, "rel_sredni.tif"))
        data = np.ma.masked_array(np.ones(arr.shape, dtype='float32'), True)
        cmap, norm, kw, border_lab = "RdYlGn", None, {"vmin": 0.7, "vmax": 1.3}, None
        out = os.path.join(adir, "_pdf_zones.jpg")
    elif kind in ("zones", "dose"):
        arr, bounds = _read_tif(os.path.join(adir, "strefy.tif"))
        lab = _upsample_labels(arr.astype("int16"), _upfactor(arr.shape))
        if classic:
            # wąskie pole: doklejanie małych stref do sąsiadów (sieve) potrafi tu
            # przemalować słabe miejsce na mocne — klasy wprost z wygładzonej mapy
            rel_m, bounds = _read_tif(os.path.join(adir, "rel_sredni.tif"))
            val, mask = _upsample_cont(rel_m.astype("float32"), _upfactor(rel_m.shape))
            lab = np.where(mask, np.digitize(np.nan_to_num(val, nan=1.0), ym.ZONE_BREAKS) + 1, 0).astype("int16")
        if kind == "zones":
            data = np.ma.masked_equal(lab, 0)
            cmap = ListedColormap(ym.ZONE_COLORS)
            norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap.N)
            border_lab = lab
            out, kw = os.path.join(adir, "_pdf_zones.jpg"), {}
        else:
            # strefy -> indeks poziomu dawki (rosnąco); kolor wg dawki, nie wg strefy
            dose = {z["zone"]: z["dose_kg_ha"] for z in fert["zones"]}
            levels = sorted(set(dose.values()))
            lvl = np.zeros(lab.shape, dtype="int16")
            for k, d in dose.items():
                lvl[lab == k] = levels.index(d) + 1
            data = np.ma.masked_equal(lvl, 0)
            n = len(levels)
            # kolor wg dawki WZGLĘDEM średniej zabiegu (80%..120% = pełna skala)
            ramp = LinearSegmentedColormap.from_list("dawka", _DOSE_CMAP)
            avg = float(fert.get("effective_avg_kg_ha") or (sum(levels) / n)) or 1.0
            pal = [to_hex(ramp(min(1.0, max(0.0, (d / avg - 0.8) / 0.4)))) for d in levels]
            cmap = ListedColormap(pal)
            norm = BoundaryNorm([i + 0.5 for i in range(n + 1)], cmap.N)
            border_lab = lvl                      # granice tylko tam, gdzie zmienia się dawka
            out, kw = os.path.join(adir, f"_pdf_dose_{fert.get('idx', 0)}.jpg"), {}
            vec = _dose_vectors(adir, fert)
            if vec is not None:                  # mapa = dokładnie poligony z pliku SHP zabiegu
                levels = sorted(r for r, _ in vec["groups"])
                pal = [to_hex(ramp(min(1.0, max(0.0, (d / avg - 0.8) / 0.4)))) for d in levels]
                border_lab = None
    else:
        arr, bounds = _read_tif(os.path.join(adir, f"rel_{year}.tif"))
        val, mask = _upsample_cont(arr.astype("float32"), _upfactor(arr.shape))
        data = np.ma.masked_array(val, ~mask)
        cmap, norm, kw = "RdYlGn", None, {"vmin": 0.7, "vmax": 1.3}
        border_lab = None
        out = os.path.join(adir, f"_pdf_rel_{year}.jpg")

    bb = (bounds.left, bounds.bottom, bounds.right, bounds.top)
    extent = [bb[0], bb[2], bb[1], bb[3]]
    if bare is not None:                # sam rysunek (bez legendy) na zadanym wycinku
        bb = bare["bb"]
        os.makedirs(os.path.join(adir, "_pas"), exist_ok=True)
        base = _basemap(os.path.join(adir, "_pas"), bb, max_tiles=160, target_px=4000)
        fig = plt.figure(figsize=(bare["w"] / dpi, bare["h"] / dpi), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])
    else:
        base = _basemap(adir, bb, max_tiles=160 if classic else None)
        fig, ax = plt.subplots(figsize=(5.2, 9.0) if classic else (5.2, 4.4), dpi=dpi)
        if classic:
            out = out.replace("_pdf_", "_pdf_klas_")
    if base is not None:
        ax.imshow(base, extent=[bb[0], bb[2], bb[1], bb[3]], interpolation="lanczos", zorder=1)
        alpha, fg = (0.88 if kind == "dose" else 0.74), "white"
    else:
        ax.set_facecolor("#edf0e9")
        alpha, fg = 1.0, "#333333"
    clip = _field_clip(ax, analysis.get("geometry_wkt"))

    has_edge = kind == "dose" and fert.get("edge_dose_kg_ha") is not None
    if vec is not None:
        has_edge = vec["edge"] is not None
        if has_edge:
            _fill_geom(ax, vec["edge"], _EDGE_GREY, alpha=0.8 if base is not None else 1.0, zorder=2)
        for rate, g in vec["groups"]:
            _fill_geom(ax, g, pal[levels.index(rate)], alpha=alpha, zorder=3)
            _fill_geom(ax, g, "none", edgecolor="white", linewidth=0.8, zorder=4)
        im = None
    elif has_edge:
        # pas brzegowy: wszystko w obrysie, co nie jest strefą (dawka średnia)
        grey = np.ma.masked_where(lvl != 0, np.ones(lvl.shape, dtype="float32"))
        gi = ax.imshow(grey, cmap=ListedColormap([_EDGE_GREY]), extent=extent,
                       interpolation="nearest", alpha=0.8 if base is not None else 1.0, zorder=2)
        if clip is not None:
            gi.set_clip_path(clip)
    if vec is None:
        im = ax.imshow(data, cmap=cmap, norm=norm, extent=extent, interpolation="antialiased",
                       alpha=alpha, zorder=3, **kw)
        if clip is not None:
            im.set_clip_path(clip)
    if border_lab is not None:
        _class_borders(ax, border_lab, extent)
    mixed_geom = _mixed_geom(adir) if kind == "zones" else None
    if mixed_geom is not None:
        from matplotlib.patches import PathPatch
        path = _geom_path(mixed_geom)
        if path is not None:
            ax.add_patch(PathPatch(path, facecolor="none", edgecolor=_C_MIXED, hatch="////",
                                   linewidth=1.6, linestyle="--", zorder=8))

    _plot_outline(ax, analysis.get("geometry_wkt"))
    ax.set_xlim(bb[0], bb[2]); ax.set_ylim(bb[1], bb[3])
    if bare is not None:
        from PIL import Image as PILImage
        ax.set_aspect("auto"); ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        info = {"satellite": base is not None, "mixed": mixed_geom is not None, "pal": pal,
                "levels": levels, "edge": has_edge, "cmap": cmap, "out": out}
        return PILImage.open(buf).convert("RGB"), info
    ax.set_aspect(1.0 / max(0.2, math.cos(math.radians((bb[1] + bb[3]) / 2))))
    _scalebar_north(ax, bb, fg, rose=not classic)
    if classic and legend:                # wąskie pole: północ nad mapą, żeby niczego nie zasłaniała
        ax.text(0.5, 1.004, "▲ N", transform=ax.transAxes, ha="center", va="bottom", fontsize=9,
                fontweight="bold", color="#333333")
    ax.set_xticks([]); ax.set_yticks([])
    ax.axis("off")
    if base is not None:
        ax.text(0.01, 0.99, "Esri World Imagery", transform=ax.transAxes,
                ha="left", va="top", fontsize=4.5, color="white", alpha=0.75,
                path_effects=[pe.withStroke(linewidth=1.4, foreground="black")], zorder=10)
    leg_kw = dict(loc="upper center", bbox_to_anchor=(0.5, -0.01), frameon=True,
                  handlelength=1.3, handleheight=1.0, columnspacing=1.0,
                  facecolor="white", edgecolor="#cccccc", framealpha=0.9)
    if not legend:
        pass
    elif kind == "zones":
        handles = [mpatches.Patch(facecolor=c, edgecolor="#555555", linewidth=0.4, label=l)
                   for c, l in zip(ym.ZONE_COLORS, ym.ZONE_LABELS)]
        if mixed_geom is not None:
            handles.append(mpatches.Patch(facecolor="none", edgecolor=_C_MIXED, hatch="////",
                                          linewidth=1.0, label="inna uprawa"))
        leg = ax.legend(handles=handles, ncol=len(handles) if len(handles) <= 5 else 3,
                        fontsize=6.8, **leg_kw)
        leg.get_frame().set_linewidth(0.4)
    elif kind == "dose":
        handles = [mpatches.Patch(facecolor=c, edgecolor="#555555", linewidth=0.4,
                                  label=f"{_fmt(d)} kg/ha") for c, d in zip(pal, levels)]
        if has_edge:
            handles.append(mpatches.Patch(facecolor=_EDGE_GREY, edgecolor="#555555", linewidth=0.4,
                                          label=f"brzeg {_fmt(fert['edge_dose_kg_ha'])} kg/ha"))
        ncol = len(handles) if len(handles) <= 5 else math.ceil(len(handles) / 2)
        leg = ax.legend(handles=handles, ncol=ncol, fontsize=7, **leg_kw)
        leg.get_frame().set_linewidth(0.4)
    else:
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.046, pad=0.035,
                          ticks=[0.7, 0.85, 1.0, 1.15, 1.3])
        cb.ax.set_xticklabels(["70%", "85%", "100%", "115%", "130%"], fontweight="bold")
        cb.ax.tick_params(labelsize=6.5, length=2)
        cb.outline.set_visible(False)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    # JPEG 4:4:4 q90: zdjęcie satelitarne w PNG ważyłoby kilka MB na mapę
    from PIL import Image as PILImage
    PILImage.open(buf).convert("RGB").save(out, "JPEG", quality=90, subsampling=0, optimize=True)
    return out


# ── Pola wąskie i długie („pasy”) ──
#
# Działka 1000 × 60 m w zwykłym układzie to na stronie kreska grubości 4 mm.
# Szerokość takiego pola to 2–3 przejazdy maszyny, więc liczy się głównie to,
# jak pole zmienia się WZDŁUŻ. Rysujemy je pionowo (północ u góry), a obok, na
# tej samej wysokości, słupki: wynik z wielolecia i każdy rok osobno.

_STRIP_RATIO = 6.0             # długość / szerokość, od której używamy układu pasowego
_STRIP_MARGIN_M = 12.0         # otoczenie pola po bokach na mapie
_STRIP_BIN_M = 25.0            # odcinek pola uśredniany do jednej kratki słupka
_STRIP_FIG_MM = (182.0, 190.0)
_STRIP_WORDS = ["SŁABE", "ŚREDNIE", "MOCNE"]
_STRIP_COLORS = ["#C0392B", "#F4D03F", "#2E8B3D"]
_STRIP_STRETCH = 2.6           # o ile mapa jest rozciągnięta na boki, żeby było ją widać


def _strip_frame(analysis):
    """Oś dłuższego boku pola w metrach albo None, gdy pole nie jest pasem."""
    try:
        import numpy as np
        from shapely import wkt as shapely_wkt
        from shapely.ops import transform as shp_tr
        geom = shapely_wkt.loads(analysis["geometry_wkt"])
        lon0, lat0 = geom.centroid.x, geom.centroid.y
        mlat = 111320.0
        mlon = mlat * max(0.2, math.cos(math.radians(lat0)))
        g = shp_tr(lambda x, y: ((np.asarray(x) - lon0) * mlon, (np.asarray(y) - lat0) * mlat), geom)
        r = np.array(g.minimum_rotated_rectangle.exterior.coords)
        e1, e2 = r[1] - r[0], r[2] - r[1]
        l1, l2 = float(np.hypot(*e1)), float(np.hypot(*e2))
        L, W, u = (l1, l2, e1 / l1) if l1 >= l2 else (l2, l1, e2 / l2)
        if W <= 0 or L / W < _STRIP_RATIO:
            return None
        # pas N–S: północny koniec po lewej; pas W–E: zachodni koniec po lewej
        ns = abs(u[1]) > abs(u[0])
        if (ns and u[1] > 0) or (not ns and u[0] < 0):
            u = -u
        v = np.array([-u[1], u[0]])
        return {"L": L, "W": W, "u": u, "v": v, "c": r[:4].mean(axis=0), "ns": ns,
                "lon0": lon0, "lat0": lat0, "mlon": mlon, "mlat": mlat}
    except Exception:
        return None


def _strip_coords(fr, shape, bounds):
    """Odległość [m] środka każdego piksela od początku pasa (góra mapy)."""
    import numpy as np
    H, W = shape
    lon = bounds.left + (np.arange(W) + 0.5) * (bounds.right - bounds.left) / W
    lat = bounds.top - (np.arange(H) + 0.5) * (bounds.top - bounds.bottom) / H
    X, Y = np.meshgrid((lon - fr["lon0"]) * fr["mlon"], (lat - fr["lat0"]) * fr["mlat"])
    return (X - fr["c"][0]) * fr["u"][0] + (Y - fr["c"][1]) * fr["u"][1] + fr["L"] / 2


def _strip_profile(adir, fr, tif, edges):
    """Średnia (po szerokości pola) mapy względnej w kolejnych odcinkach."""
    import numpy as np
    arr, bounds = _read_tif(os.path.join(adir, tif))
    d = _strip_coords(fr, arr.shape, bounds)
    out = np.full(len(edges) - 1, np.nan)
    for i in range(len(out)):
        m = (d >= edges[i]) & (d < edges[i + 1]) & np.isfinite(arr)
        if m.sum() >= 3:
            out[i] = float(arr[m].mean())
    return out


def _segment_profile(y, w, min_len, k_max):
    """Podział profilu na odcinki o stałej wartości (programowanie dynamiczne):
    najmniejszy ważony błąd + kara za każdy dodatkowy odcinek. -> [(i, j), ...)"""
    import numpy as np
    n = len(y)
    min_len = max(1, min(min_len, n))
    cw, cy, cq = (np.concatenate([[0.0], np.cumsum(v)]) for v in (w, w * y, w * y * y))
    def sse(i, j):
        W = cw[j] - cw[i]
        return cq[j] - cq[i] - (cy[j] - cy[i]) ** 2 / W if W > 0 else 0.0
    noise = float(np.median(np.abs(np.diff(y)))) / 0.954 if n > 2 else 0.0   # szum z różnic sąsiadów
    pen = 4.0 * max(noise, 0.02) ** 2 * float(np.mean(w))
    INF = float("inf")
    best = np.full((k_max + 1, n + 1), INF); prev = np.zeros((k_max + 1, n + 1), int)
    best[0, 0] = 0.0
    for k in range(1, k_max + 1):
        for j in range(min_len, n + 1):
            for i in range(0, j - min_len + 1):
                if best[k - 1, i] < INF:
                    v = best[k - 1, i] + sse(i, j)
                    if v < best[k, j]:
                        best[k, j], prev[k, j] = v, i
    k = min(range(1, k_max + 1), key=lambda q: best[q, n] + pen * q)
    out, j = [], n
    while k > 0:
        i = int(prev[k, j]); out.append((i, j)); j = i; k -= 1
    return out[::-1]


def strip_blocks(adir, analysis, fr=None):
    """Podział pasa na kilka dużych odcinków: [{from_m, to_m, cls 0 słabe /
    1 średnie / 2 mocne, rel_pct, area_ha, years: {rok: rel_pct}}]. Krótsze niż
    ok. 75 m różnice są uśredniane — na polu o szerokości 2–3 przejazdów i tak
    nie da się ich obsłużyć osobną dawką."""
    import numpy as np
    from shapely import wkt as shapely_wkt
    from shapely.geometry import Polygon
    from shapely.ops import transform as shp_tr
    fr = fr or _strip_frame(analysis)
    L = fr["L"]
    n = max(4, int(round(L / _STRIP_BIN_M)))
    edges = np.linspace(0, L, n + 1)
    arr, bounds = _read_tif(os.path.join(adir, "rel_sredni.tif"))
    d = _strip_coords(fr, arr.shape, bounds)
    cnt = np.array([((d >= edges[i]) & (d < edges[i + 1]) & np.isfinite(arr)).sum() for i in range(n)], float)
    mean = _strip_profile(adir, fr, "rel_sredni.tif", edges)
    yrs = [y for y in (analysis.get("stats") or {}).get("years", []) if y.get("status") == "ok"]
    prof = {y["year"]: _strip_profile(adir, fr, f"rel_{y['year']}.tif", edges) for y in yrs}
    ok = np.where(np.isfinite(mean))[0]
    if len(ok) == 0:
        return [], yrs
    lo, hi = int(ok[0]), int(ok[-1]) + 1
    y = np.interp(np.arange(lo, hi), ok, mean[ok])
    step = L / n
    segs = _segment_profile(y, np.maximum(cnt[lo:hi], 0.1), int(math.ceil(70.0 / step)),
                            max(1, min(7, int((hi - lo) * step // 100))))
    wavg = lambda v, i, j: (float(np.nansum(v[i:j] * cnt[i:j] * np.isfinite(v[i:j])) /
                                  max(1e-9, (cnt[i:j] * np.isfinite(v[i:j])).sum())) * 100.0
                            if np.isfinite(v[i:j]).any() else None)
    cls = lambda r: 0 if r < 95.0 else (2 if r > 105.0 else 1)
    parts = []
    for i, j in segs:
        i, j = i + lo, j + lo
        c = cls(wavg(mean, i, j))
        if parts and parts[-1][2] == c:             # sąsiednie odcinki tej samej klasy łączymy
            parts[-1][1] = j
        else:
            parts.append([i, j, c])
    geom = shp_tr(lambda x, q: ((np.asarray(x) - fr["lon0"]) * fr["mlon"], (np.asarray(q) - fr["lat0"]) * fr["mlat"]),
                  shapely_wkt.loads(analysis["geometry_wkt"]))
    W = fr["W"]
    out = []
    for k, (i, j, _c) in enumerate(parts):
        a, b = float(edges[i]), float(edges[j])
        if k == 0 and a < 40:
            a = 0.0
        if k == len(parts) - 1 and L - b < 40:
            b = L
        r = wavg(mean, i, j)
        o = fr["c"] - fr["u"] * (L / 2)
        slab = Polygon([o + fr["u"] * p + fr["v"] * q for p, q in ((a, -W), (b, -W), (b, W), (a, W))])
        out.append({"from_m": a, "to_m": b, "cls": cls(r), "rel_pct": r,
                    "area_ha": geom.intersection(slab).area / 1e4,
                    "years": {yy: wavg(v, i, j) for yy, v in prof.items()}})
    return out, yrs


def _strip_map_png(adir, analysis, kind, year=None, dpi=_MAP_DPI, fert=None):
    """Strona dla wąskiego pola: mapa pionowo + słupki na tej samej wysokości.
    kind='zones' (wielolecie i lata) albo 'dose' (dawka zabiegu)."""
    import textwrap
    import numpy as np
    from PIL import Image as PILImage
    fr = _strip_frame(analysis)
    u, v, c, L = fr["u"], fr["v"], fr["c"], fr["L"]
    fw, fh = _STRIP_FIG_MM if kind == "zones" else (84.0, 190.0)
    top, bot = 15.0, 9.0                               # nagłówki kolumn / legenda [mm]
    body = fh - top - bot
    wm = fr["W"] + 2 * _STRIP_MARGIN_M
    scale = body / L                                   # mm na metr terenu (wzdłuż)
    st = max(1.0, min(_STRIP_STRETCH, 40.0 / (wm * scale)))
    map_w = min(wm * scale * st, 46.0)
    st = map_w / (wm * scale)
    body = L * scale
    fh = body + top + bot
    # render w pełnej rozdzielczości, potem obrót tak, by pas był pionowy
    mpp = 25.4 / (scale * dpi)
    cor = np.array([c + u * p + v * q for p in (-L / 2 - 2, L / 2 + 2) for q in (-wm / 2, wm / 2)])
    x0, y0 = cor.min(axis=0) - 2; x1, y1 = cor.max(axis=0) + 2
    bb = (fr["lon0"] + x0 / fr["mlon"], fr["lat0"] + y0 / fr["mlat"],
          fr["lon0"] + x1 / fr["mlon"], fr["lat0"] + y1 / fr["mlat"])
    im, info = _map_png(adir, analysis, "sat" if kind == "zones" else kind, year=year, dpi=dpi, fert=fert,
                        bare={"bb": bb, "w": round((x1 - x0) / mpp), "h": round((y1 - y0) / mpp)})
    sx, sy = im.width / (x1 - x0), im.height / (y1 - y0)
    nx, ny = int(wm / mpp), int(L / mpp)
    o = c - u * (L / 2) - v * (wm / 2)                 # lewy-górny róg: początek pasa
    part = im.transform((nx, ny), PILImage.AFFINE,
                        (v[0] * mpp * sx, u[0] * mpp * sx, (o[0] - x0) * sx,
                         -v[1] * mpp * sy, -u[1] * mpp * sy, (y1 - o[1]) * sy),
                        resample=PILImage.BICUBIC, fillcolor=(255, 255, 255))
    fig = plt.figure(figsize=(fw / 25.4, fh / 25.4), dpi=dpi)

    def col(x_mm, w_mm):                               # kolumna o wspólnej osi „metry od końca pola”
        ax = fig.add_axes([x_mm / fw, bot / fh, w_mm / fw, body / fh])
        ax.set_ylim(L, 0); ax.set_xticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_yticks([])
        return ax

    def head(ax, text, size=7.0, weight="bold", color="#333333"):
        ax.text(0.5, 1.0 + 1.2 / body, text, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=size, fontweight=weight, color=color, linespacing=1.15)

    x_map = 13.0
    ax = col(x_map, map_w)
    ax.imshow(np.asarray(part), extent=[0, wm, L, 0], aspect="auto", interpolation="antialiased")
    ax.set_xlim(0, wm)
    step = next(k for k in (25, 50, 100, 200, 500) if L / k <= 12)
    ticks = [t for t in np.arange(0, L + 1, step)]
    ax.set_yticks(ticks); ax.set_yticklabels([f"{t:.0f} m" for t in ticks], fontsize=6.5, color="#444444")
    ax.tick_params(length=2, width=0.5, pad=2)
    ends = ("północ", "południe") if fr["ns"] else ("zachód", "wschód")
    head(ax, "Mapa pola" + (f"\n(szerokość powiększona {st:.1f}×)".replace(".", ",") if st > 1.05 else ""), 6.6)
    ax.text(0.5, 0.996, f"▲ {ends[0]}", transform=ax.transAxes, ha="center", va="top", fontsize=6.5,
            fontweight="bold", color="white", zorder=12,
            path_effects=[pe.withStroke(linewidth=2, foreground="black")])
    ax.text(0.5, -1.2 / body, f"▼ {ends[1]}", transform=ax.transAxes, ha="center", va="top",
            fontsize=7, fontweight="bold", color="#333333")
    if info["satellite"]:
        ax.text(0.98, 0.002, "Esri World Imagery", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=4, color="white", alpha=0.8,
                path_effects=[pe.withStroke(linewidth=1.2, foreground="black")])
    x = x_map + map_w + 4.0

    if kind == "zones":
        blocks, yrs = strip_blocks(adir, analysis, fr)
        # ta sama klasyfikacja na mapie: odcinki przycięte do obrysu pola
        from shapely import wkt as shapely_wkt
        from shapely.ops import transform as shp_tr
        def to_map(px, py):
            X = (np.asarray(px) - fr["lon0"]) * fr["mlon"] - c[0]
            Y = (np.asarray(py) - fr["lat0"]) * fr["mlat"] - c[1]
            return X * v[0] + Y * v[1] + wm / 2, X * u[0] + Y * u[1] + L / 2
        from shapely.geometry import box as shp_box
        gm = shp_tr(to_map, shapely_wkt.loads(analysis["geometry_wkt"]))
        for b in blocks:
            g = gm.intersection(shp_box(-wm, b["from_m"], 2 * wm, b["to_m"]))
            _fill_geom(ax, g, _STRIP_COLORS[b["cls"]], alpha=0.62, zorder=4)
        rest = fw - x - 1.0
        w_y = 7.6
        w_card = rest - (w_y * len(yrs) + 5.0 if yrs else 0)
        card = col(x, w_card); card.set_xlim(0, 1)
        head(card, "Co to znaczy", 7.5)
        x_y = x + w_card + 5.0
        for i, b in enumerate(blocks):
            y0b, y1b, k = b["from_m"], b["to_m"], b["cls"]
            zc = _STRIP_COLORS[k]
            pad = 0.6 / scale
            card.add_patch(mpatches.Rectangle((0, y0b + pad), 1, y1b - y0b - 2 * pad, facecolor=zc,
                                              alpha=0.16, edgecolor="none"))
            card.add_patch(mpatches.Rectangle((0, y0b + pad), 2.2 / w_card, y1b - y0b - 2 * pad, facecolor=zc))
            vals = [r for r in b["years"].values() if r is not None]
            if k == 0:
                note = f"słabsze w {sum(r < 97 for r in vals)} z {len(vals)} lat"
            elif k == 2:
                note = f"lepsze w {sum(r > 103 for r in vals)} z {len(vals)} lat"
            else:
                note = "blisko średniej pola"
            mid = (y0b + y1b) / 2
            dark = ["#8E2A1F", "#7A6400", "#1F6B2C"][k]
            dy = 2.3 / scale
            tx = 5.5 / w_card
            card.text(tx, mid - dy, f"{_STRIP_WORDS[k]}  {b['rel_pct']:.0f}%", ha="left", va="center",
                      fontsize=11, fontweight="bold", color=dark)
            card.text(tx, mid + dy, f"{y0b:.0f}–{y1b:.0f} m  ·  {_fmt(b['area_ha'], nd=1)} ha  ·  {note}",
                      ha="left", va="center", fontsize=7, color="#333333")
            if i:                                   # linia łącząca mapę, opis i lata
                xl0, xl1 = x_map / fw, (x_y + w_y * len(yrs)) / fw
                yl = (bot + (L - y0b) * scale) / fh
                fig.add_artist(plt.Line2D([xl0, xl1], [yl, yl], color="#555555", lw=0.6, ls=(0, (3, 2)), zorder=20))
        if yrs:
            fig.text((x_y + w_y * len(yrs) / 2) / fw, (bot + body + 6.2) / fh, "Kolejne lata", ha="center",
                     va="bottom", fontsize=7.5, fontweight="bold", color="#333333")
        for y in yrs:
            axy = col(x_y, w_y - 0.9); axy.set_xlim(0, 1)
            head(axy, str(y["year"]), 6.2)
            for b in blocks:
                r = b["years"].get(y["year"])
                if r is None:
                    continue
                k = 0 if r < 95 else (2 if r > 105 else 1)
                axy.add_patch(mpatches.Rectangle((0, b["from_m"] + 0.6 / scale), 1, b["to_m"] - b["from_m"] - 1.2 / scale,
                                                 facecolor=_STRIP_COLORS[k], alpha=0.85))
                axy.text(0.5, (b["from_m"] + b["to_m"]) / 2, f"{r:.0f}", ha="center", va="center", fontsize=6.2,
                         color="#222222" if k == 1 else "white", fontweight="bold")
            x_y += w_y
    else:
        # słupek dawki: średnia dawka (po szerokości) co _STRIP_BIN_M metrów
        n = max(4, int(round(L / _STRIP_BIN_M))); edges = np.linspace(0, L, n + 1)
        arr, bounds = _read_tif(os.path.join(adir, "strefy.tif"))
        dose = {z["zone"]: z["dose_kg_ha"] for z in fert["zones"]}
        d = _strip_coords(fr, arr.shape, bounds)
        axm = col(x, fw - x - 1.0); axm.set_xlim(0, 1)
        head(axm, "Dawka [kg/ha]", 7.5)
        avg = float(fert.get("effective_avg_kg_ha") or 0) or 1.0
        from matplotlib.colors import LinearSegmentedColormap
        ramp = LinearSegmentedColormap.from_list("dawka", _DOSE_CMAP)
        vals = []
        for i in range(n):
            m = (d >= edges[i]) & (d < edges[i + 1]) & (arr > 0)
            z = arr[m]
            vals.append(max(set(z.tolist()), key=z.tolist().count) if z.size >= 3 else 0)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and dose.get(vals[j + 1]) == dose.get(vals[i]):
                j += 1
            k = dose.get(vals[i])
            if k is not None:
                t = min(1.0, max(0.0, (k / avg - 0.8) / 0.4))
                axm.add_patch(mpatches.Rectangle((0, edges[i]), 1, edges[j + 1] - edges[i],
                                                 facecolor=ramp(t), edgecolor="white", linewidth=1.0))
                axm.text(0.5, (edges[i] + edges[j + 1]) / 2, _fmt(k), ha="center", va="center", fontsize=7,
                         fontweight="bold", color="white" if t > 0.5 else "#222222")
            i = j + 1
        if info["edge"]:
            axm.text(0.5, -1.2 / body, f"brzeg: {_fmt(fert['edge_dose_kg_ha'])}", transform=axm.transAxes,
                     ha="center", va="top", fontsize=6.5, color="#555555")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    PILImage.open(buf).convert("RGB").save(info["out"], "JPEG", quality=91, subsampling=0, optimize=True)
    return info["out"]


_C_MIXED = "#C2185B"
_VERDICT = {
    "vra": ("Zmienna dawka ma sens", "#2E7D32", "#E8F5E9"),
    "uniform": ("Stała dawka wystarczy", "#546E7A", "#ECEFF1"),
    "investigate": ("Najpierw zbadaj przyczynę zmienności", "#E65100", "#FFF3E0"),
    "split": ("Najpierw podziel pole", _C_MIXED, "#FCE4EC"),
    "unknown": ("Za mało danych do oceny", "#616161", "#F5F5F5"),
}
_LEVEL = {"low": "niski", "medium": "średni", "high": "wysoki"}
_LEVEL_F = {"low": "niska", "medium": "średnia", "high": "wysoka"}


def _mixed_geom(adir):
    p = os.path.join(adir, ymu.MIXED_FILE)
    if not os.path.exists(p):
        return None
    try:
        from shapely.geometry import shape
        from shapely.ops import unary_union
        with open(p, encoding="utf-8") as f:
            feats = json.load(f)["features"]
        return unary_union([shape(ft["geometry"]) for ft in feats]) if feats else None
    except Exception:
        return None


def _verdict_text(su: dict, mixed: Optional[dict]) -> str:
    v = su.get("verdict", "unknown")
    c, r = su.get("contrast_cv_pct"), su.get("consistency_r")
    nums = ""
    if c is not None and r is not None:
        nums = (f"Kontrast stref: <b>{_fmt(c, '%')}</b> ({_LEVEL.get(su.get('contrast_level'), '')}) · "
                f"spójność w czasie: <b>{_fmt(r, nd=2)}</b> ({_LEVEL_F.get(su.get('consistency_level'), '')})"
                + (" — bez części z inną uprawą" if v == "split" else "") + ".<br/>")
    body = {
        "vra": ("Słabsze i mocniejsze miejsca są wyraźne i co roku w podobnych częściach pola — "
                "dawki zróżnicowane wg stref powinny się zwrócić"
                + (" (silne wskazanie)." if su.get("strength") == "strong" else " (umiarkowane wskazanie).")),
        "uniform": ("Różnice w polu są małe — zmienna dawka niewiele zmieni; wystarczy dawka stała, "
                    "a mapa stref może służyć do obserwacji."),
        "investigate": ("Różnice są duże, ale słabe miejsca co roku leżą gdzie indziej — wynikają raczej "
                        "z pogody, zabiegów albo upraw niż z gleby. Przed zmienną dawką sprawdź przyczynę "
                        "(próby glebowe, obejrzenie pola)."),
        "split": ("W obrysie jest część z innym płodozmianem — wychodzi jako fałszywa słaba strefa. "
                  "Policz tę część osobno (w aplikacji: „Policz bez tej części”)."),
        "unknown": "Potrzeba co najmniej 2 lat z poprawną mapą.",
    }[v]
    if v == "split" and mixed:
        yrs = ", ".join(str(y) for y in mixed.get("years") or [])
        body = (f"Na <b>{_fmt(mixed.get('area_ha'), ' ha', 2)}</b> ({_fmt(mixed.get('share_pct'), '%')} pola) "
                f"przebieg wegetacji różni się od reszty pola" + (f" w latach {yrs}" if yrs else "")
                + " — to najpewniej inna uprawa (oznaczona na mapie stref). " + body)
    return nums + body


def _suitability_chart(adir, su: dict) -> str:
    """Wykres kontrast × spójność z obszarami zaleceń i punktem pola (PNG)."""
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(3.3, 2.55), dpi=200)
    ymax = 25.0
    ax.add_patch(Rectangle((0, 0), 1, ymu.CONTRAST_LOW, color="#ECEFF1", zorder=0))
    ax.add_patch(Rectangle((0, ymu.CONTRAST_LOW), ymu.CONSIST_LOW, ymax, color="#FFF3E0", zorder=0))
    ax.add_patch(Rectangle((ymu.CONSIST_LOW, ymu.CONTRAST_LOW), 1, ymax, color="#E8F5E9", zorder=0))
    ax.add_patch(Rectangle((ymu.CONSIST_HIGH, ymu.CONTRAST_HIGH), 1, ymax, color="#C8E6C9", zorder=0))
    kw = dict(fontsize=5.6, ha="center", va="center", zorder=1)
    ax.text(0.5, ymu.CONTRAST_LOW / 2, "stała dawka wystarczy", color="#546E7A", **kw)
    ax.text(ymu.CONSIST_LOW / 2, 17, "zbadaj\nprzyczynę", color="#E65100", **kw)
    ax.text(0.75, (ymu.CONTRAST_LOW + ymu.CONTRAST_HIGH) / 2, "zmienna dawka", color="#2E7D32", **kw)
    ax.text(0.75, 19, "zmienna dawka\n(silne wskazanie)", color="#1B5E20", **kw)
    c, r = su.get("contrast_cv_pct"), su.get("consistency_r")
    if c is not None and r is not None:
        x, y = min(max(r, 0.0), 0.99), min(c, ymax - 0.6)
        col = _VERDICT.get(su.get("verdict"), _VERDICT["unknown"])[1]
        ax.scatter([x], [y], s=70, color=col, edgecolor="white", linewidth=1.4, zorder=5)
        ax.annotate("to pole", (x, y), xytext=(6, 6), textcoords="offset points",
                    fontsize=6.2, fontweight="bold", color=col, zorder=6)
    ax.set_xlim(0, 1); ax.set_ylim(0, ymax)
    ax.set_xlabel("spójność stref w czasie (0–1)", fontsize=6.3)
    ax.set_ylabel("kontrast stref [%]", fontsize=6.3)
    ax.tick_params(labelsize=5.5, length=2)
    for sp_ in ax.spines.values():
        sp_.set_linewidth(0.4); sp_.set_color("#999999")
    out = os.path.join(adir, "_pdf_suitability.png")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    return out


def _suitability_section(adir, stats, styles, page_w):
    su = stats.get("suitability")
    if not su:
        return []
    mixed = stats.get("mixed_crops") if (stats.get("mixed_crops") or {}).get("area_ha") else None
    title, fg, bg = _VERDICT.get(su.get("verdict"), _VERDICT["unknown"])
    head = ParagraphStyle(name="VerdictHead", parent=styles["YBody"], fontName=_FONT + "-Bold",
                          fontSize=12, leading=15, textColor=colors.HexColor(fg))
    body = ParagraphStyle(name="VerdictBody", parent=styles["YBody"], fontSize=8.4, leading=11.5)
    left = [Paragraph(title, head), Spacer(1, 1.5 * mm), Paragraph(_verdict_text(su, mixed), body),
            Spacer(1, 1.5 * mm),
            Paragraph("Kontrast = rozrzut mapy średniej z lat; spójność = czy słabe i mocne miejsca "
                      f"powtarzają się co roku (korelacja map z {su.get('n_years')} lat). Ocena "
                      "orientacyjna, z danych satelitarnych.", styles["YCaveat"])]
    chart = Image(_suitability_chart(adir, su), width=66 * mm, height=51 * mm, kind="proportional")
    t = Table([[left, chart]], colWidths=[page_w - 70 * mm, 70 * mm])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("BACKGROUND", (0, 0), (0, 0), colors.HexColor(bg)),
                           ("LINEBEFORE", (0, 0), (0, 0), 3, colors.HexColor(fg)),
                           ("LEFTPADDING", (0, 0), (0, 0), 8), ("RIGHTPADDING", (0, 0), (0, 0), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return [_SectionHeader("Czy zmienna dawka się opłaci?", page_w), Spacer(1, 1.5 * mm),
            KeepTogether([t])]


def _fill_geom(ax, geom, color, alpha=1.0, zorder=3, edgecolor="none", linewidth=0.0):
    """Wypełnia (Multi)Polygon z dziurami — np. pas brzegowy (pierścień)."""
    from matplotlib.patches import PathPatch
    path = _geom_path(geom)
    if path is not None:
        ax.add_patch(PathPatch(path, facecolor=color, edgecolor=edgecolor, linewidth=linewidth,
                               alpha=alpha if color != "none" else 1.0, zorder=zorder,
                               joinstyle="round"))


def _dose_vectors(adir, fert):
    """Poligony z pliku zabiegu (dawki_<idx>.geojson — to samo, co w SHP),
    scalone wg dawki: {"groups": [(dawka, geom)], "edge": geom|None}.
    None, gdy pliku nie ma (stare analizy -> mapa z rastra stref)."""
    p = os.path.join(adir, f"dawki_{fert.get('idx', 0)}.geojson")
    if not os.path.exists(p):
        return None
    try:
        from shapely.geometry import shape
        from shapely.ops import unary_union
        with open(p, encoding="utf-8") as fh:
            feats = json.load(fh)["features"]
        by_rate, edge = {}, []
        for ft in feats:
            g = shape(ft["geometry"])
            if ft["properties"].get("zone") == 0:
                edge.append(g)
            else:
                by_rate.setdefault(float(ft["properties"]["rate_kg_ha"]), []).append(g)
        if not by_rate:
            return None
        return {"groups": [(r, unary_union(gs)) for r, gs in by_rate.items()],
                "edge": unary_union(edge) if edge else None}
    except Exception as e:
        log.info("Mapa dawek z pliku zabiegu niedostępna (%s) — z rastra stref.", e)
        return None


def _plot_outline(ax, wkt_str):
    if not wkt_str:
        return
    try:
        from shapely import wkt as shapely_wkt
        g = shapely_wkt.loads(wkt_str)
        for poly in getattr(g, "geoms", [g]):
            x, y = poly.exterior.xy
            ax.plot(x, y, color="black", linewidth=3.2, zorder=5, alpha=0.25,
                    solid_joinstyle="round")
            ax.plot(x, y, color="white", linewidth=2.4, zorder=6, solid_joinstyle="round")
            ax.plot(x, y, color="#1b1b1b", linewidth=0.9, zorder=7, solid_joinstyle="round")
    except Exception:
        pass


# ── Tabele — nowoczesny styl ──

def _modern_table_style(n_rows, has_swatch=False, swatch_col=0):
    """Wspólny styl tabeli: ciemny nagłówek, alternating rows, nowoczesna siatka."""
    style = [
        ("FONTNAME",    (0, 0), (-1, -1), _FONT),
        ("FONTSIZE",    (0, 0), (-1, -1), 8.5),
        ("FONTNAME",    (0, 0), (-1, 0), _FONT + "-Bold"),
        ("FONTSIZE",    (0, 0), (-1, 0), 8),
        ("TEXTCOLOR",   (0, 0), (-1, 0), colors.HexColor(_C_HEAD_TXT)),
        ("BACKGROUND",  (0, 0), (-1, 0), colors.HexColor(_C_BG_HEAD)),
        ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",  (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("TOPPADDING",  (0, 0), (-1, 0), 4),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
        # siatka
        ("LINEBELOW",   (0, 0), (-1, 0), 1.2, colors.HexColor(_C_ACCENT)),
        ("LINEBELOW",   (0, 1), (-1, -1), 0.3, colors.HexColor(_C_GRID)),
        ("LINEAFTER",   (0, 0), (-2, -1), 0.2, colors.HexColor(_C_GRID)),
        # zewnętrzna ramka
        ("BOX",         (0, 0), (-1, -1), 0.5, colors.HexColor(_C_BORDER)),
    ]
    # alternating rows
    for r in range(1, n_rows):
        if r % 2 == 0:
            start_col = 1 if has_swatch else 0
            style.append(("BACKGROUND", (start_col, r), (-1, r), colors.HexColor(_C_BG_LIGHT)))
    return style


def _zone_table(stats, styles):
    head = ["", "Strefa", "Pow. [ha]", "Udział", "Plon wzgl.", "Zmiana r/r"]
    rows, swatches = [head], []
    for z in stats["zones"]:
        if not z["area_ha"]:
            continue
        swatches.append((len(rows), colors.HexColor(z["color"])))
        rows.append(["", z["label"], _fmt(z["area_ha"], nd=2), _fmt(z["share_pct"], "%"),
                     _fmt(z["mean_rel_pct"], "%"), _fmt(z["interyear_cv_pct"], "%")])
    style = _modern_table_style(len(rows), has_swatch=True)
    style += [("ALIGN", (2, 1), (-1, -1), "CENTER")]
    for ri, col in swatches:
        style.append(("BACKGROUND", (0, ri), (0, ri), col))
    t = Table(rows, colWidths=[7 * mm] + [None] * (len(head) - 1))
    t.setStyle(TableStyle(style))
    return t


_STRAT_LABEL = {"potencjal": "pod potencjał", "wyrownawcza": "wyrównawcza"}


def _app_name(f) -> str:
    return f.get("label") or f.get("fert_name") or f"zabieg {f.get('idx', '')}"


def _nutrient_table(nutr, styles):
    rows = [["", "Strefa", "Pow. [ha]", "N [kg/ha]", "P₂O₅ [kg/ha]", "K₂O [kg/ha]"]]
    sw = []
    for z in nutr["zones"]:
        sw.append((len(rows), colors.HexColor(z["color"])))
        rows.append(["", z["label"], _fmt(z["area_ha"], nd=2), _fmt(z["n"]), _fmt(z["p2o5"]), _fmt(z["k2o"])])
    a = nutr["field_avg"]
    rows.append(["", "średnio pole", "", _fmt(a["n"]), _fmt(a["p2o5"]), _fmt(a["k2o"])])
    style = _modern_table_style(len(rows), has_swatch=True)
    style += [
        ("ALIGN", (2, 1), (-1, -1), "CENTER"),
        ("FONTNAME", (0, len(rows) - 1), (-1, len(rows) - 1), _FONT + "-Bold"),
        ("BACKGROUND", (1, len(rows) - 1), (-1, len(rows) - 1), colors.HexColor("#E8F5E9")),
    ]
    for ri, c in sw:
        style.append(("BACKGROUND", (0, ri), (0, ri), c))
    t = Table(rows, colWidths=[7 * mm, 26 * mm, None, None, None, None])
    t.setStyle(TableStyle(style))
    out = [_SectionHeader("Czyste składniki z całego planu", A4[0] - 28 * mm),
           Spacer(1, 1 * mm), t]
    if nutr.get("apps_skipped"):
        out.append(Paragraph("Bez składu N/P/K w nazwie (nie wliczone): zabiegi nr "
                             + ", ".join(str(i) for i in nutr["apps_skipped"]) + ".", styles["YCaveat"]))
    return out


def _fert_tables(ferts, stats, styles):
    page_w = A4[0] - 28 * mm
    out = [_SectionHeader("Plan nawożenia", page_w)]
    cell = ParagraphStyle(name="FertCell", parent=styles["YBody"], fontSize=7.8, leading=9.5)
    hcell = ParagraphStyle(name="FertHCell", parent=cell, fontName=_FONT + "-Bold",
                           alignment=TA_CENTER, textColor=colors.HexColor(_C_HEAD_TXT))
    rows = [[Paragraph(h, hcell) for h in ("Nr", "Zabieg", "Termin", "Nawóz", "Strategia",
                                           "Dawka [kg/ha]", "Śr. rzecz.", "Razem [kg]")]]
    for f in ferts:
        rows.append([str(f.get("idx", "")), Paragraph(f.get("label") or "—", cell),
                     Paragraph(f.get("term") or "—", cell), Paragraph(f.get("fert_name") or "—", cell),
                     Paragraph(_STRAT_LABEL.get(f["strategy"], f["strategy"])
                               + (f"<br/><font size=6.5 color='{_C_TEXT_SEC}'>maszyna "
                                  f"{_fmt(f['working_width_m'], ' m')}</font>"
                                  if f.get("working_width_m") else ""), cell),
                     _fmt(f["avg_dose_kg_ha"]), _fmt(f["effective_avg_kg_ha"]),
                     _fmt(f.get("field_total_kg", f["total_kg"]), nd=0)])
    t = Table(rows, colWidths=[9 * mm, 28 * mm, 24 * mm, 34 * mm, 24 * mm, 20 * mm, 19 * mm, 20 * mm])
    style = _modern_table_style(len(rows))
    style += [("ALIGN", (5, 1), (-1, -1), "CENTER"), ("ALIGN", (0, 1), (0, -1), "CENTER")]
    t.setStyle(TableStyle(style))
    out.append(Spacer(1, 1 * mm))
    out.append(t)
    out.append(Spacer(1, 3 * mm))

    # macierz dawek
    name_style = ParagraphStyle(name="FertHead", parent=styles["YBody"], fontName=_FONT + "-Bold",
                                fontSize=7.2, leading=9, alignment=TA_CENTER,
                                textColor=colors.HexColor(_C_HEAD_TXT))
    head = ["", "Strefa"] + [Paragraph(f"{f.get('idx', '')}. {_app_name(f)} [kg/ha]", name_style)
                             for f in ferts]
    rows, swatches = [head], []
    zones = [z for z in stats["zones"] if z["area_ha"]]
    for z in zones:
        swatches.append((len(rows), colors.HexColor(z["color"])))
        row = ["", z["label"]]
        for f in ferts:
            d = next((x for x in f["zones"] if x["zone"] == z["zone"]), None)
            row.append(_fmt(d and d["dose_kg_ha"]))
        rows.append(row)
    edge_ri = None
    if any(f.get("edge_dose_kg_ha") is not None for f in ferts):
        edge_ri = len(rows)
        e_ha = next(f.get("edge_area_ha") for f in ferts if f.get("edge_dose_kg_ha") is not None)
        rows.append(["", Paragraph(f"pas brzegowy<br/><font size=6.5 color='{_C_TEXT_SEC}'>"
                                   f"{_fmt(e_ha, ' ha', 2)} · dawka śr.</font>",
                                   ParagraphStyle(name="EdgeCell", parent=styles["YBody"],
                                                  fontSize=8.5, leading=10))] + [_fmt(f.get("edge_dose_kg_ha")) for f in ferts])
    rows.append(["", "RAZEM [kg]"] + [_fmt(f.get("field_total_kg", f["total_kg"]), nd=0) for f in ferts])

    style = _modern_table_style(len(rows), has_swatch=True)
    style += [("ALIGN", (2, 1), (-1, -1), "CENTER"),
              ("FONTNAME", (0, len(rows) - 1), (-1, len(rows) - 1), _FONT + "-Bold"),
              ("BACKGROUND", (1, len(rows) - 1), (-1, len(rows) - 1), colors.HexColor("#E8F5E9"))]
    for ri, col in swatches:
        style.append(("BACKGROUND", (0, ri), (0, ri), col))
    if edge_ri is not None:
        style.append(("BACKGROUND", (0, edge_ri), (0, edge_ri), colors.HexColor("#bdbdbd")))
    t = Table(rows, colWidths=[7 * mm, 24 * mm] + [None] * len(ferts))
    t.setStyle(TableStyle(style))
    out.append(t)
    return out


def _soil_tables(soil, styles):
    out = []
    zs = soil.get("zone_summary") or []
    if zs:
        page_w = A4[0] - 28 * mm
        out.append(_SectionHeader("Próby glebowe — średnie per strefa", page_w))
        rows = [["Strefa", "n prób", "pH", "P₂O₅", "K₂O", "Mg", "Próchnica"]]
        for r in zs:
            rows.append([r["label"], r["n"], _fmt(r.get("ph"), nd=2), _fmt(r.get("p2o5")),
                        _fmt(r.get("k2o")), _fmt(r.get("mg")), _fmt(r.get("humus"), nd=2)])
        t = Table(rows)
        style = _modern_table_style(len(rows))
        style += [("ALIGN", (1, 1), (-1, -1), "CENTER")]
        t.setStyle(TableStyle(style))
        out.append(Spacer(1, 1 * mm))
        out.append(t)
        n_nozone = sum(1 for s in soil.get("samples", []) if s.get("zone") is None)
        if n_nozone:
            out.append(Spacer(1, 2 * mm))
            out.append(Paragraph(f"⚠ {n_nozone} prób bez współrzędnych w polu — nie przypisano do stref.",
                                 styles["YCaveat"]))
    return out


# ── Budowa raportu ──

def _edge_text(stats: dict) -> str:
    e = stats.get("edge")
    if not e or not e.get("added_ha"):
        return f"Pas brzegowy pola ({ym.EDGE_BUFFER_M:.0f} m) pominięty w analizie."
    lv = e.get("level_pct")
    return ("Przy granicy liczone są tylko piksele leżące w całości w polu "
            f"({_fmt(e['added_ha'], ' ha', 1)}), wyrównane do poziomu najbliższego wnętrza, bo sąsiednie grunty "
            "zniekształcają ich wartość"
            + (f" (tu przed wyrównaniem: {lv:.0f}% wnętrza)" if lv else "")
            + ". Mapa nie pokazuje więc, o ile sam brzeg plonuje słabiej.")


def build_analysis_pdf(analysis: dict) -> str:
    """analysis: słownik z yield_multi_api._public(with_geojson=True)."""
    _register_fonts()
    styles = _styles()
    aid = analysis["id"]
    stats = analysis["stats"] or {}
    adir = os.path.join(ymu.ANALYSES_DIR, str(aid))
    out_path = os.path.join(adir, "raport.pdf")
    story = []
    page_w = A4[0] - 28 * mm  # szerokość robocza

    title = analysis.get("label") or analysis.get("parcel_id") or f"analiza #{aid}"
    report_title = f"Strefy plonu z wielolecia — {title}"

    # ── Tytuł ──
    story.append(Spacer(1, 4 * mm))  # pod nagłówkiem strony
    story.append(Paragraph(f"Strefy plonu z wielolecia", styles["YH1"]))
    story.append(Paragraph(title, ParagraphStyle(name="Subtitle", parent=styles["YBody"],
                                                  fontName=_FONT, fontSize=12,
                                                  textColor=colors.HexColor(_C_TEXT_SEC))))
    story.append(Spacer(1, 1 * mm))
    sub = []
    if analysis.get("parcel_id"):
        sub.append(f"Działki: {analysis['parcel_id']}")
    sub.append(f"Data: {datetime.now().strftime('%Y-%m-%d')}")
    story.append(Paragraph(" · ".join(sub), styles["YCaption"]))
    if analysis.get("note"):              # np. „raport przykładowy — dane zanonimizowane"
        story.append(Spacer(1, 1 * mm))
        story.append(Paragraph(analysis["note"], ParagraphStyle(
            name="Note", parent=styles["YCaption"], textColor=colors.HexColor(_C_WARN))))
    story.append(Spacer(1, 3 * mm))

    # ── KPI ──
    story.append(_kpi_row(stats, page_w))
    story.append(Spacer(1, 4 * mm))
    suit = _suitability_section(adir, stats, styles, page_w)
    if suit:
        story.extend(suit)
        story.append(Spacer(1, 3 * mm))
    story.append(_HRule(page_w))
    story.append(Spacer(1, 2 * mm))

    # ── Płodozmian ──
    story.append(_SectionHeader("Płodozmian i plony", page_w))
    story.append(Spacer(1, 1 * mm))
    rows = [["Rok", "Uprawa", "Plon [t/ha]", "Okno analizy", "Sceny", "Rozrzut", "Status"]]
    for y in stats.get("years", []):
        ok = y.get("status") == "ok"
        status_str = "✓ OK" if ok else f"✗ ({(y.get('error') or '')[:50]})"
        rows.append([y["year"], y.get("crop", "—"), _fmt(y.get("yield_t_ha")),
                     f"{y.get('date_from', '')} – {y.get('date_to', '')}",
                     _fmt(y.get("median_scenes"), nd=0) if ok else "—",
                     _fmt(y.get("cv_pct"), "%") if ok else "—", status_str])
    t = Table(rows)
    style = _modern_table_style(len(rows))
    style += [("ALIGN", (0, 1), (2, -1), "CENTER"), ("ALIGN", (4, 1), (5, -1), "CENTER")]
    # podświetl status ✓/✗
    for ri, y in enumerate(stats.get("years", []), start=1):
        if y.get("status") == "ok":
            style.append(("TEXTCOLOR", (6, ri), (6, ri), colors.HexColor("#2E7D32")))
        else:
            style.append(("TEXTCOLOR", (6, ri), (6, ri), colors.HexColor("#C62828")))
    t.setStyle(TableStyle(style))
    story.append(t)
    story.append(Spacer(1, 4 * mm))
    story.append(_HRule(page_w))

    strip = _strip_frame(analysis) is not None
    # ── Wąskie pole: najpierw zwykły widok mapy (północ u góry, prawdziwe proporcje) ──
    if strip:
        story.append(PageBreak())
        img = _map_png(adir, analysis, "zones", classic=True)
        story.append(KeepTogether([
            _SectionHeader("Mapa stref z wielolecia", page_w),
            Paragraph("Prawdziwe proporcje, północ u góry. Kolory: plon względem średniej pola (=100%) "
                      "w pięciu klasach. Uproszczony podział na odcinki — na dalszej stronie.", styles["YCaption"]),
            Spacer(1, 2 * mm),
            Image(img, width=page_w, height=212 * mm, kind="proportional")]))
        yrs_c = [y for y in stats.get("years", []) if y.get("status") == "ok"]
        if yrs_c:
            story.append(PageBreak())
            story.append(_SectionHeader("Mapy względne z poszczególnych lat", page_w))
            story.append(Paragraph("Od 70% (czerwień) przez 100% (żółty) do 130% (zieleń) średniej pola w danym roku. Północ u góry.",
                                   styles["YCaption"]))
            story.append(Spacer(1, 3 * mm))
            cw = page_w / len(yrs_c)
            cap = ParagraphStyle(name="YYearCap", parent=styles["YBody"], fontSize=7, leading=8.5, alignment=1)
            t = Table([[Paragraph(f"<b>{y['year']}</b><br/>{y.get('crop', '')}"
                                  + (f"<br/>{_fmt(y.get('yield_t_ha'))} t/ha" if y.get("yield_t_ha") else ""), cap)
                        for y in yrs_c],
                       [Image(_map_png(adir, analysis, "rel", y["year"], classic=True, legend=False),
                              width=cw - 1.5 * mm, height=178 * mm, kind="proportional") for y in yrs_c]],
                      colWidths=[cw] * len(yrs_c))
            t.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, 0), "BOTTOM"),
                                   ("VALIGN", (0, 1), (-1, 1), "TOP"),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
            story.append(t)

    # ── Mapa stref ──
    if strip:
        story.append(PageBreak())
    story.append(Spacer(1, 2 * mm))
    img = _map_png(adir, analysis, "zones")
    story.append(KeepTogether([          # nagłówek nie zostaje sam na dole strony
        _SectionHeader("Słabe i mocne odcinki wzdłuż pola" if strip else "Mapa stref z wielolecia", page_w),
        Paragraph("Strefy wyznaczone z uśrednionych map względnych z zaznaczonych lat. "
                  "Skala: od słabej (strefa 1) do mocnej (strefa 5) — "
                  "względem średniej pola (=100%)."
                  if not strip else
                  "Pole jest wąskie, więc pokazujemy, jak zmienia się wzdłuż — od góry do dołu mapy. "
                  "Metry liczone są od górnego końca pola. Procenty: plon względem średniej pola (=100%); "
                  "słabe — poniżej 95%, mocne — powyżej 105%.",
                  styles["YCaption"]),
        Spacer(1, 2 * mm),
        Image(img, width=page_w if strip else 125 * mm, height=(_STRIP_FIG_MM[1] if strip else 90) * mm,
              kind="proportional")]))
    story.append(Spacer(1, 3 * mm))
    if not strip:                        # przy pasach powierzchnie i % są już w opisie mapy
        story.append(KeepTogether([_zone_table(stats, styles)]))

    # ── Plan nawożenia ──
    ferts = stats.get("fertilizers") or ([stats["fertilizer"]] if stats.get("fertilizer") else [])
    if ferts:
        story.append(Spacer(1, 3 * mm))
        story.append(_HRule(page_w))
        story.append(KeepTogether(_fert_tables(ferts, stats, styles)))
        caps = []
        for f in ferts:
            extra = []
            if f.get("dose_min_kg_ha") is not None:
                extra.append(f"min {_fmt(f['dose_min_kg_ha'])}")
            if f.get("dose_max_kg_ha") is not None:
                extra.append(f"max {_fmt(f['dose_max_kg_ha'])}")
            if extra:
                caps.append(f"{f.get('fert_name') or 'nawóz'}: {', '.join(extra)} kg/ha")
        note = ("Zaokrąglenie dawek wg kroku z planu (domyślnie 5 kg); "
                "średnia ważona powierzchnią stref = dawka zadana.")
        if caps:
            note += " Ograniczenia: " + "; ".join(caps) + "."
        if any(f.get("working_width_m") for f in ferts):
            note += (" Dawki liczone na strefach dopasowanych do szerokości roboczej maszyny "
                     "(powierzchnie jak w pliku SHP).")
        merged = [f"{f.get('idx')}. {_app_name(f)} ({_fmt(f['working_width_m'], ' m')}): "
                  + ", ".join(ym.ZONE_LABELS[k - 1] for k in f["merged_zones"])
                  for f in ferts if f.get("merged_zones")]
        if merged:
            note += (" Strefy za małe dla maszyny, wchłonięte przez sąsiednie (w tabeli „—”): "
                     + "; ".join(merged) + ".")
        story.append(Paragraph(note, styles["YCaveat"]))
        nutr = stats.get("nutrients") or ymu.plan_nutrients(ferts)
        if nutr:
            story.append(Spacer(1, 2 * mm))
            story.append(KeepTogether(_nutrient_table(nutr, styles)))
    if stats.get("fertilizer_errors"):
        story.append(Paragraph("⚠ Nie udało się policzyć dawek: " +
                               "; ".join(stats["fertilizer_errors"]), styles["YCaveat"]))

    # ── Próby glebowe ──
    soil = analysis.get("soil")
    if soil:
        parts = _soil_tables(soil, styles)
        if parts:
            story.append(Spacer(1, 2 * mm))
            story.append(_HRule(page_w))
            story.append(KeepTogether(parts))

    # ── Mapy aplikacyjne ──
    if ferts:
        story.append(PageBreak())
        story.append(Spacer(1, 4 * mm))
        story.append(_SectionHeader("Mapy aplikacyjne — dawka nawozu per zabieg", page_w))
        story.append(Paragraph("Kolor = dawka względem średniej zabiegu (jasny ≤80%, ciemny ≥120%). "
                               "Każdej mapie odpowiada plik SHP (atrybut RATE).",
                               styles["YCaption"]))
        story.append(Spacer(1, 3 * mm))
        cells, row = [], []
        for f in ferts:
            img = _map_png(adir, analysis, "dose", fert=f)
            cap = (f"<b>{f.get('idx', '')}. {_app_name(f)}</b>"
                   + (f" — {f['term']}" if f.get("term") else "")
                   + f"<br/>{f.get('fert_name') or 'nawóz'} · śr. {_fmt(f['effective_avg_kg_ha'])} kg/ha"
                   + f" · razem {_fmt(f.get('field_total_kg', f['total_kg']), ' kg', 0)}"
                   + f"<br/><font size=6.5 color='{_C_TEXT_SEC}'>plik: {ymu.app_file_stem(f)}.shp"
                   + (f" · szer. robocza {_fmt(f['working_width_m'], ' m')} · "
                      f"{f.get('n_polygons')} poligonów" if f.get("working_width_m") else "")
                   + "</font>")
            row.append([Image(img, width=84 * mm if strip else 80 * mm, height=(190 if strip else 70) * mm, kind="proportional"),
                        Paragraph(cap, styles["YBody"])])
            if len(row) == 2:
                cells.append(row); row = []
        if row:
            cells.append(row + [""])
        t = Table(cells or [["", ""]], colWidths=[87 * mm, 87 * mm])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
        if cells:
            story.append(t)

    # ── Mapki roczne ──
    yrs = [y for y in stats.get("years", []) if y.get("status") == "ok"]
    if yrs and not strip:                # przy pasach lata są już obok mapy stref
        story.append(PageBreak())
        story.append(Spacer(1, 4 * mm))
        story.append(_SectionHeader("Mapy względne z poszczególnych lat", page_w))
        story.append(Paragraph("Skala wspólna: 70% (czerwień) – 130% (zieleń) średniej pola. "
                               "Mapa pokazuje, GDZIE w polu było lepiej/gorzej — niezależnie od uprawy.",
                               styles["YCaption"]))
        story.append(Spacer(1, 3 * mm))
        cells, row = [], []
        for y in yrs:
            cap = (f"<b>{y['year']}</b> — {y.get('crop', '')}"
                   + (f", {_fmt(y.get('yield_t_ha'))} t/ha" if y.get("yield_t_ha") else ""))
            img = _map_png(adir, analysis, "rel", y["year"])
            row.append([Image(img, width=80 * mm, height=66 * mm, kind="proportional"),
                        Paragraph(cap, styles["YBody"])])
            if len(row) == 2:
                cells.append(row); row = []
        if row:
            cells.append(row + [""])
        t = Table(cells or [["", ""]], colWidths=[87 * mm, 87 * mm])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        if cells:
            story.append(t)

    # ── Zastrzeżenia metodyczne ──
    story.append(Spacer(1, 5 * mm))
    story.append(_HRule(page_w, color=_C_TEXT_SEC, thickness=0.3))
    story.append(Spacer(1, 2 * mm))
    story.append(Paragraph(
        "<b>Metodyka i zastrzeżenia:</b> mapy względne z Sentinel-2 metodą MVI "
        "(mediana EVI2 × 75. percentyl NDMI w oknie sezonu każdej uprawy; średnia pola = plon "
        "zgłoszony przez rolnika). Strefy z wielolecia = średnia map względnych; piksel wymaga "
        "danych z co najmniej połowy lat. Mapa jest WZGLĘDNA — pokazuje rozkład w polu, nie "
        "bezwzględny pomiar plonu; do czasu porównania z mapą z kombajnu wartości traktować "
        "orientacyjnie. Dawki nawozu wyliczone wyłącznie z rozkładu potencjału plonowania wybraną "
        "strategią — nie uwzględniają automatycznie zasobności gleby (tabela prób glebowych służy "
        f"do ręcznej korekty przez agronoma). {_edge_text(stats)} Mapy aplikacyjne i pliki SHP: strefy uogólnione do szerokości "
        "roboczej maszyny — wygładzone granice, bez wypustek węższych niż ok. połowa szerokości "
        "i fragmentów mniejszych niż 2 × szerokość²; granice mogą odbiegać od mapy stref o kilka "
        "metrów, czego rozsiewacz i tak nie odwzoruje.", styles["YCaveat"]))

    def _header_footer(canvas, doc):
        _page_header_footer(canvas, doc, report_title)

    doc = SimpleDocTemplate(out_path, pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm,
                            topMargin=18 * mm, bottomMargin=14 * mm,
                            title=f"Strefy plonu — {title}")
    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    return out_path
