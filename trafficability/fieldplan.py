"""Plan pomiarów w terenie: gdzie mierzyć, żeby kalibracja była jak najwięcej warta.

Punkty wybieramy na terenie otwartym (bez lasu i wody stałej), poza samą drogą, ale nie dalej niż MAX_ROAD_M od
drogi (dojście z penetrometrem). Rozkładamy je równo po zakresie przewidywanej nośności (od najsuchszych do
najmokrzejszych miejsc mapy na wybrany dzień), bo mnożnik kalibracji najlepiej wyznaczyć, gdy pomiary pokrywają
cały zakres, a nie tylko typowe miejsca. W każdym przedziale bierzemy punkt najdalej od już wybranych (co najmniej
MIN_SPACING_M), żeby nie mierzyć kilka razy tego samego pola. Wynik: lista punktów i GPX do nawigacji w telefonie.

Punkty w lesie (L01...): oględziny drzewostanu, żeby sprawdzić klasy roślinności i reguły przejazdu
(vegetation.VEG_RULE). Głównie płaty "młodnika" (największe najpierw), do tego po jednym punkcie w drzewostanie
i w luce/niskiej roślinności jako odniesienie. Punkt 30-60 m w głąb płatu od drogi, nie dalej niż MAX_ROAD_M.
"""
from __future__ import annotations

import json
import os
from datetime import date
from xml.sax.saxutils import escape

import numpy as np

MAX_ROAD_M = 150.0
MIN_SPACING_M = 300.0
BINS = 5
FOREST_DEPTH_M = (30.0, 60.0)
FOREST_MIN_HA = 1.0


def _rci_map(area_id: str, day: str | None):
    from trafficability import area, daily
    d = area._dir(area_id)
    meta = daily.load_meta(area_id)
    if meta and meta.get("days"):
        days = [x["date"] for x in meta["days"]]
        day = day if day in days else days[0]
        p = os.path.join(d, daily.DIRNAME, f"rci_{day}.npy")
        if os.path.exists(p):
            return np.load(p).astype(np.float32), day
    p = os.path.join(d, "rci_last.npy")
    if os.path.exists(p):
        return np.load(p).astype(np.float32), (area.load(area_id).get("summary") or {}).get("ostatnia_scena")
    raise ValueError("obszar nie ma jeszcze mapy nośności")


def candidates(area_id: str, rci: np.ndarray) -> np.ndarray:
    """Maska pikseli, w których warto mierzyć."""
    from scipy.ndimage import distance_transform_edt
    from trafficability import area, s1_archive as s1
    d = area._dir(area_id)
    ok = ~np.load(os.path.join(d, "forest.npy")) & np.isfinite(rci)
    rp = os.path.join(d, "drogi.npz")
    if os.path.exists(rp):
        road = np.load(rp)["road"] > 0
        if road.any():
            dist = distance_transform_edt(~road) * s1.RES_M
            ok &= (dist >= s1.RES_M) & (dist <= MAX_ROAD_M)
    # brzeg obszaru: mapa radarowa wygładzana oknem, piksele z samego brzegu są mniej pewne
    ok[:3, :] = ok[-3:, :] = False
    ok[:, :3] = ok[:, -3:] = False
    return ok


def forest_points(area_id: str, n: int = 6) -> list:
    """Punkty oględzin lasu: [(wiersz, kolumna, klasa, ha płatu)]."""
    from scipy import ndimage as ndi
    from scipy.ndimage import distance_transform_edt
    from trafficability import area, vegetation, s1_archive as s1
    veg = vegetation.load(area_id)
    d = area._dir(area_id)
    rp = os.path.join(d, "drogi.npz")
    if veg is None or n <= 0 or not os.path.exists(rp):
        return []
    forest = np.load(os.path.join(d, "forest.npy"))
    wp = os.path.join(d, "water.npy")
    if os.path.exists(wp):
        forest = forest & ~np.load(wp)
    road = np.load(rp)["road"] > 0
    if not road.any():
        return []
    dist = distance_transform_edt(~road) * s1.RES_M
    k = veg["klasa"]
    inside = area.inside_mask(area.load(area_id), forest.shape)
    want = [(2, max(1, n - 2)), (3, 1), (0, 1)]           # młodnik, drzewostan, luka (albo niska roślinność)
    chosen = []
    min_px = MIN_SPACING_M / s1.RES_M
    for cls, cnt in want:
        mask = forest & inside & ((k == cls) | ((k == 1) if cls == 0 else False))
        lab, nl = ndi.label(mask)
        if not nl:
            continue
        sizes = ndi.sum(mask, lab, range(1, nl + 1)) * (s1.RES_M ** 2) / 10000
        got = 0
        for i in np.argsort(-sizes):
            if got >= cnt or sizes[i] < FOREST_MIN_HA:
                break
            px = np.argwhere((lab == i + 1) & (dist >= FOREST_DEPTH_M[0]) & (dist <= FOREST_DEPTH_M[1]))
            if not len(px):
                continue
            if chosen and min(np.hypot(*(px[len(px) // 2] - np.array(c[:2])) ) for c in chosen) < min_px:
                continue
            r, c = px[len(px) // 2]
            chosen.append((int(r), int(c), int(k[r, c]), round(float(sizes[i]), 1)))
            got += 1
    return chosen


def plan(area_id: str, n: int = 15, day: str | None = None, seed: int = 0, n_las: int = 6, n_dukt: int = 4) -> dict:
    from pyproj import Transformer
    from trafficability import area, daily, mobility
    m = area.load(area_id)
    d = area._dir(area_id)
    rci, day = _rci_map(area_id, day)
    ok = candidates(area_id, rci)
    rr, cc = np.nonzero(ok)
    if rr.size == 0:
        raise ValueError("brak terenu otwartego przy drogach do pomiarów")
    vals = rci[rr, cc]
    edges = np.unique(np.nanpercentile(vals, np.linspace(0, 100, BINS + 1)))
    rng = np.random.default_rng(seed)
    chosen: list = []
    min_px = MIN_SPACING_M / 20.0
    per_bin = [n // (len(edges) - 1) + (1 if i < n % (len(edges) - 1) else 0) for i in range(len(edges) - 1)]
    for b in range(len(edges) - 1):
        lo, hi = edges[b], edges[b + 1]
        idx = np.flatnonzero((vals >= lo) & ((vals < hi) if b < len(edges) - 2 else (vals <= hi)))
        if idx.size == 0:
            continue
        idx = rng.permutation(idx)[:4000]
        for _ in range(per_bin[b]):
            if chosen:
                cr = np.array([(rr[i], cc[i]) for i in chosen], float)
                dd = np.min(np.hypot(rr[idx][:, None] - cr[:, 0], cc[idx][:, None] - cr[:, 1]), axis=1)
                if dd.max() < min_px:
                    break
                k = idx[int(np.argmax(dd))]
            else:
                k = idx[0]
            chosen.append(int(k))
    with open(os.path.join(d, "soil.json"), encoding="utf-8") as fh:
        grid = daily._soil_grid(d, rci.shape, json.load(fh))
    x0, y0, x1, y1 = m["bbox"]
    h, w = rci.shape
    tw = Transformer.from_crs(m["epsg"], 4326, always_xy=True)
    order = sorted(chosen, key=lambda k: -vals[k])               # od najsuchszych do najmokrzejszych
    names = ["mokre", "mokre/średnie", "średnie", "suche/średnie", "suche"]     # przedział 0 = najniższa nośność
    nb = len(edges) - 1
    pts = []
    for i, k in enumerate(order, 1):
        r, c = int(rr[k]), int(cc[k])
        lon, lat = tw.transform(x0 + (c + .5) * (x1 - x0) / w, y1 - (r + .5) * (y1 - y0) / h)
        props = mobility.soil_props(float(grid["sand_pct"][r, c]), float(grid["clay_pct"][r, c]), float(grid["om_pct"][r, c]))
        v = float(rci[r, c])
        b = int(np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2))
        pts.append({"nr": f"P{i:02d}", "lat": round(lat, 6), "lon": round(lon, 6), "rci_mapy": round(v),
                    "zakres": names[round(b * 4 / max(1, nb - 1))],
                    "gleba": props["uscs"],
                    "status": {k_: ["GO", "CAUTION", "NO-GO"][int(mobility.classify(np.array([v]), k_)[0])]
                               for k_ in ("osobowy", "terenowy", "gasienicowy_ciezki")}})
    from trafficability import vegetation
    for i, (r, c, cls, ha) in enumerate(forest_points(area_id, n_las), 1):
        lon, lat = tw.transform(x0 + (c + .5) * (x1 - x0) / w, y1 - (r + .5) * (y1 - y0) / h)
        vd = vegetation.describe(area_id, (r, c), "gasienicowy_ciezki") or {}
        pts.append({"nr": f"L{i:02d}", "typ": "las", "lat": round(lat, 6), "lon": round(lon, 6),
                    "klasa": vd.get("klasa", vegetation.CLASSES[cls]), "wysokosc_m": vd.get("wysokosc_m"),
                    "zrodlo": vd.get("zrodlo"), "plat_ha": ha, "model_ciezki_gasienicowy": vd.get("regula"),
                    "zakres": f"las: {vd.get('klasa', vegetation.CLASSES[cls])}"})
    from trafficability import forest_lines
    for i, (lat, lon, ln) in enumerate(forest_lines.points(area_id, n_dukt), 1):
        pts.append({"nr": f"D{i:02d}", "typ": "dukt", "lat": round(lat, 6), "lon": round(lon, 6), "dlugosc_linii_m": ln,
                    "zakres": "możliwy dukt: linia oddziałowa BDL bez drogi w OSM"})
    return {"obszar": area_id, "dzien_mapy": day, "punkty": pts, "kandydatow_px": int(ok.sum()),
            "zasady": f"teren otwarty, {int(MIN_SPACING_M)} m między punktami, do {int(MAX_ROAD_M)} m od drogi, "
                      f"równo od najsuchszych do najmokrzejszych miejsc mapy",
            "jak_mierzyc": "W każdym punkcie 5 odczytów penetrometru w promieniu ok. 10 m (0-15 cm), zdjęcie gruntu; "
                           "jeśli się da, próbny przejazd obok. Najlepiej jednego dnia, możliwie blisko przelotu radaru. "
                           "Punkty L (las): oględziny w promieniu ok. 20 m: wysokość drzew, typowa pierśnica, odstęp "
                           "między pniami, zdjęcie w głąb drzewostanu i ocena, czy przejechałby ciężki gąsienicowy. "
                           "Punkty D (dukt): czy na linii oddziałowej jest przejezdny dukt, jego szerokość i nawierzchnia, "
                           "zdjęcie wzdłuż linii."}


def gpx(p: dict, name: str) -> str:
    def desc(x):
        if x.get("typ") == "dukt":
            return f'{x["zakres"]}, linia {x.get("dlugosc_linii_m")} m: czy jest przejezdny dukt'
        if x.get("typ") == "las":
            return f'{x["zakres"]}, korony {x.get("wysokosc_m")} m, płat {x.get("plat_ha")} ha: oględziny drzewostanu'
        return f'{x["zakres"]}, RCI mapy {x["rci_mapy"]}, gleba {x["gleba"]}'
    wpts = "".join(f'<wpt lat="{x["lat"]}" lon="{x["lon"]}"><name>{escape(x["nr"])}</name>'
                   f'<desc>{escape(desc(x))}</desc></wpt>\n' for x in p["punkty"])
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<gpx version="1.1" creator="poplon-monitor teren" '
            'xmlns="http://www.topografix.com/GPX/1/1">\n'
            f'<metadata><name>{escape(name)} — plan pomiarów {escape(str(p["dzien_mapy"]))}</name></metadata>\n{wpts}</gpx>\n')
