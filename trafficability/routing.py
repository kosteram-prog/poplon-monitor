"""Najszybsza trasa z A do B dla kategorii pojazdu na wybrany dzień (siatka 20 m, 8 sąsiadów, Dijkstra).

Koszt piksela = czas przejazdu [s]. Prędkości robocze (km/h) dla drogi utwardzonej, gruntowej i terenu poza drogą;
CAUTION wydłuża czas x CAUTION_SLOWDOWN, NO-GO blokuje. Droga gruntowa ma nośność terenu x UNPAVED_RCI_FACTOR
(ubita nawierzchnia). Poza drogą: tylko teren otwarty (las zablokowany). Rzeki i kanały blokują wszystkich;
strumienie i rowy blokują pojazdy drogowe, a terenowym dodają karę czasu (bród, przejazd przez rów).
Mosty z maxweight w OSM blokują cięższe pojazdy. Wszystkie te wartości są robocze, do sprawdzenia.
"""
from __future__ import annotations

import os
from datetime import date

import numpy as np
from trafficability.params import MODEL as _MODEL

RES_M = 20.0
CAUTION_SLOWDOWN = _MODEL["caution_slowdown"].value   # rejestr: params.MODEL
UNPAVED_RCI_FACTOR = _MODEL["unpaved_rci_factor"].value   # rejestr: params.MODEL
GRAVEL_RCI_FACTOR = _MODEL["gravel_rci_factor"].value   # rejestr: params.MODEL
SNAP_PX = 15
# km/h: (utwardzona, gruntowa, teren, szutrowa), masa [t] (mosty), czy pojazd drogowy (cieki blokują)
VEHICLE_ROUTING = {
    "osobowy": ((70, 30, 10, 45), 1.5, True),
    "terenowy": ((70, 40, 20, 50), 3.0, False),
    "ciezarowy_drogowy": ((60, 25, 8, 40), 26.0, True),
    "ciezarowy_terenowy": ((60, 35, 20, 45), 30.0, False),
    "gasienicowy_ciezki": ((40, 30, 20, 35), 60.0, False),
    "gasienicowy_lekki": ((45, 35, 25, 40), 8.0, False),
}
WATER_PENALTY_S = {1: 60.0, 2: 300.0}          # rów, strumień (pojazdy terenowe)
SURF = {0: "teren", 1: "utwardzona", 2: "gruntowa", 3: "szutrowa", 4: "możliwy dukt (BDL)"}
ST = {0: "GO", 1: "CAUTION", 2: "NO-GO"}


def cost_grid(category: str, road: dict, status_off: np.ndarray, status_unpaved: np.ndarray, forest: np.ndarray,
              paved_only: bool = False, status_gravel: np.ndarray | None = None) -> np.ndarray:
    """Czas [s] przejazdu piksela; -1 = nieprzejezdny."""
    speeds, mass, road_vehicle = VEHICLE_ROUTING[category]
    r = road["road"]
    sec = lambda kmh: RES_M * 3.6 / kmh
    c = np.full(r.shape, -1.0)
    # teren poza drogą
    if not paved_only:
        off = (r == 0) & ~forest & (status_off >= 0) & (status_off <= 1)
        c[off] = sec(speeds[2]) * np.where(status_off[off] == 1, CAUTION_SLOWDOWN, 1.0)
        un = (r == 2) & (status_unpaved >= 0) & (status_unpaved <= 1)
        c[un] = sec(speeds[1]) * np.where(status_unpaved[un] == 1, CAUTION_SLOWDOWN, 1.0)
        sg = status_unpaved if status_gravel is None else status_gravel
        gr = (r == 3) & (sg >= 0) & (sg <= 1)
        c[gr] = sec(speeds[3]) * np.where(sg[gr] == 1, CAUTION_SLOWDOWN, 1.0)
        du = road.get("dukt")              # linia oddziałowa bez drogi w OSM: niepewna, zawsze jak CAUTION
        if du is not None:
            ds = du.astype(bool) & (r == 0) & (status_unpaved >= 0) & (status_unpaved <= 1)
            c[ds] = sec(speeds[1]) * CAUTION_SLOWDOWN
    c[r == 1] = sec(speeds[0])
    # cieki: droga nad ciekiem = most/przepust (bez kary); poza drogą blokada albo kara
    w = road["water"]
    nr = r == 0
    c[nr & (w == 3)] = -1
    if road_vehicle:
        c[nr & (w >= 1)] = -1
    else:
        for cls, pen in WATER_PENALTY_S.items():
            sel = nr & (w == cls) & (c > 0)
            c[sel] += pen
    # mosty z ograniczeniem masy
    mw = road["maxweight"]
    c[(mw > 0) & (mw < mass)] = -1
    return c


def _snap(cost: np.ndarray, rc, max_px: int = SNAP_PX) -> tuple | None:
    r, c = rc
    h, w = cost.shape
    if 0 <= r < h and 0 <= c < w and cost[r, c] > 0:
        return (r, c)
    r0, r1, c0, c1 = max(0, r - max_px), min(h, r + max_px + 1), max(0, c - max_px), min(w, c + max_px + 1)
    win = cost[r0:r1, c0:c1]
    ok = np.argwhere(win > 0)
    if ok.size == 0:
        return None
    dd = ((ok[:, 0] + r0 - r) ** 2 + (ok[:, 1] + c0 - c) ** 2)
    k = ok[np.argmin(dd)]
    return (int(k[0] + r0), int(k[1] + c0))


def _candidates(cost: np.ndarray, rc, max_px: int, extra_px: int = 25) -> list:
    """Przejezdne piksele blisko punktu: do (najbliższy + extra_px), nie dalej niż max_px. Kilka kandydatów
    zamiast jednego chroni przed przyciągnięciem do odciętego kawałka terenu."""
    r, c = rc
    h, w = cost.shape
    r0, r1, c0, c1 = max(0, r - max_px), min(h, r + max_px + 1), max(0, c - max_px), min(w, c + max_px + 1)
    ok = np.argwhere(cost[r0:r1, c0:c1] > 0) + [r0, c0]
    if ok.size == 0:
        return []
    dist = np.hypot(ok[:, 0] - r, ok[:, 1] - c)
    keep = (dist <= dist.min() + extra_px) & (dist <= max_px)
    sel = ok[keep][np.argsort(dist[keep])][:400]
    return [tuple(int(v) for v in x) for x in sel]


def route(cost: np.ndarray, start_rc, end_rc, snap_px: int = SNAP_PX):
    """(lista pikseli, czas [s], start, cel) — start/cel w najbliższym przejezdnym miejscu połączonym z drugim końcem."""
    from skimage.graph import MCP_Geometric
    starts, ends = _candidates(cost, start_rc, snap_px), _candidates(cost, end_rc, snap_px)
    if not starts or not ends:
        return None, None, (starts[0] if starts else None), (ends[0] if ends else None)
    mcp = MCP_Geometric(np.where(cost > 0, cost, -1.0), fully_connected=True)
    cum, _ = mcp.find_costs(starts, ends, find_all_ends=True)
    vals = np.array([cum[e] for e in ends])
    if not np.isfinite(vals).any():
        return None, None, starts[0], ends[0]
    e = ends[int(np.argmin(vals))]
    path = mcp.traceback(e)
    return path, float(cum[e]), tuple(path[0]), e


def describe(path, road: dict, status_off, status_unpaved, status_gravel=None) -> list:
    """Odcinki trasy: [(nawierzchnia, status, przeprawa, klasa cieku, piksele)] złączone kolejno."""
    from trafficability.roads import crossing_kind
    segs = []
    sg = status_unpaved if status_gravel is None else status_gravel
    bridge = road.get("bridge")
    du = road.get("dukt")
    for r, c in path:
        surf = int(road["road"][r, c])
        if surf == 0 and du is not None and du[r, c]:
            surf = 4
        st = {1: 0, 2: int(status_unpaved[r, c]), 3: int(sg[r, c]), 4: max(1, int(status_unpaved[r, c]))}.get(surf, int(status_off[r, c]))
        w = int(road["water"][r, c])
        kind = crossing_kind(surf, w, bool(bridge[r, c]) if bridge is not None else False)
        key = (SURF[surf], ST.get(st, "GO"), kind, w if kind else 0)
        if segs and segs[-1][0] == key:
            segs[-1][1].append((r, c))
        else:
            segs.append([key, [(r, c)]])
    return segs


def _length_m(px) -> float:
    a = np.array(px, dtype=float)
    if len(a) < 2:
        return 0.0
    return float(np.sum(np.hypot(*np.diff(a, axis=0).T)) * RES_M)


def grids(area_id: str, category: str, day: str | None = None, passes: int = 1) -> dict:
    """Siatki do tras i dojazdu na dzień: statusy (poza drogą, gruntowa, szutrowa), drogi, las+przeszkody (bez wjazdu
    poza drogą), meta i info dnia. Wspólne dla plan() i access.reachable()."""
    from trafficability import area, daily, mobility, roads
    if category not in VEHICLE_ROUTING:
        raise ValueError(f"nieznany pojazd: {category}")
    m = area.load(area_id)
    d = area._dir(area_id)
    if not day:
        day = daily.get_or_build(area_id)["days"][0]["date"]
    try:
        od, meta, info = daily.locate(area_id, day)
    except FileNotFoundError:
        daily.get_or_build(area_id)
        try:
            od, meta, info = daily.locate(area_id, day)
        except FileNotFoundError:
            raise ValueError(f"brak mapy na dzień {day}")
    rci = np.load(os.path.join(od, f"rci_{day}.npy")).astype(np.float32)
    forest = np.load(os.path.join(d, "forest.npy"))
    import json
    with open(os.path.join(d, "soil.json"), encoding="utf-8") as fh:
        grid = daily._soil_grid(d, rci.shape, json.load(fh))
    props = mobility.soil_props(grid["sand_pct"], grid["clay_pct"], grid["om_pct"])
    fine = ~np.char.startswith(np.asarray(props["uscs"]).astype(str), "S")
    args = (props, max(1, int(passes)), info["rain_mm"], fine, mobility.frost_arg(info), info.get("snow_m"), meta.get("mnoznik_rci", 1.0))
    from trafficability import dem
    relief = dem.load(area_id) if meta.get("nachylenie") else None
    from trafficability import flood, vegetation  # las: wjazd tylko tam, gdzie pozwala roślinność (dla danego pojazdu)
    wp = os.path.join(d, "water.npy")
    water = np.load(wp) if os.path.exists(wp) else None
    veg = vegetation.load(area_id)
    forest0 = forest
    slope = relief["slope_deg"] if relief else None
    fw, _, _ = flood.combined(area_id, day, forest.shape)
    if fw is not None and not fw.any():
        fw = None

    def statuses(r):
        """(poza drogą, gruntowa, szutrowa) dla siatki RCI; ten sam ciąg co mapa dnia (też dla członków zespołu)."""
        so = mobility.status_grid(r, category, *args, slope_deg=slope)
        su = mobility.status_grid(r * UNPAVED_RCI_FACTOR, category, *args)
        sg = mobility.status_grid(r * GRAVEL_RCI_FACTOR, category, *args)
        so, blk = vegetation.apply(area_id, category, so, forest0, water, veg)
        if fw is not None:                                       # woda z radaru: NO-GO, także na drogach gruntowych
            so, su, sg = (np.where(fw & (x >= 0), 2, x).astype(x.dtype) for x in (so, su, sg))
        return so, su, sg, blk
    st_off, st_un, st_gr, forest = statuses(rci)
    lay = dict(roads.ensure(area_id))
    from trafficability import forest_lines
    dm = forest_lines.mask(area_id)             # możliwe dukty (linie oddziałowe BDL)
    if dm is not None and dm.shape == forest.shape:
        lay["dukt"] = dm
    obst = roads.obstacle_mask(area_id)          # zabudowa i tory: nieprzejezdne poza drogami, jak las
    if obst is not None:
        forest = forest | obst
    inside = area.inside_mask(m, forest.shape)

    def member(r):
        """Statusy dla zaburzonej siatki RCI (zespół niepewności, trafficability.risk)."""
        so, su, sg, _ = statuses(r)
        if not inside.all():
            so, su, sg = (np.where(inside, x, -1) for x in (so, su, sg))
        return so, su, sg
    if not inside.all():
        forest = forest | ~inside
        st_off = np.where(inside, st_off, -1)
        st_un = np.where(inside, st_un, -1)
        st_gr = np.where(inside, st_gr, -1)
        lay = {k: (np.where(inside, v, 0) if isinstance(v, np.ndarray) and v.shape == inside.shape else v)
               for k, v in lay.items()}
    return {"m": m, "day": day, "meta": meta, "info": info, "st_off": st_off, "st_un": st_un, "st_gr": st_gr,
            "lay": lay, "forest": forest, "rci": rci, "member": member}


CONFIDENCE_LEVELS = (0.5, 0.8, 0.9, 0.95)


CORRIDOR_LINEAR_M = _MODEL["corridor_linear_m"].value   # rejestr: params.MODEL
MAX_PASSES = 50


def corridor(cost: np.ndarray, road: np.ndarray, width_m: float | None, dukt=None) -> np.ndarray:
    """Koszt z wymaganą szerokością korytarza poza drogami: piksel terenu zostaje, gdy w promieniu width/2 wszystko
    jest przejezdne (dowolną nawierzchnią). Drogi i dukty to obiekty liniowe (CORRIDOR_LINEAR_M), bez zwężania."""
    if not width_m or width_m <= RES_M:
        return cost
    from scipy.ndimage import binary_erosion
    k = int(np.ceil((width_m / 2 - RES_M / 2) / RES_M))
    if k <= 0:
        return cost
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    disk = (yy ** 2 + xx ** 2) <= k * k + 0.5
    ok = binary_erosion(cost > 0, structure=disk, border_value=1)
    off = (np.asarray(road) == 0) & (cost > 0)
    if dukt is not None:
        off &= ~np.asarray(dukt, bool)
    out = cost.copy()
    out[off & ~ok] = -1
    return out


def plan(area_id: str, start_latlon, end_latlon, category: str, day: str | None = None,
         confidence: float | None = None, passes: int = 1, width_m: float | None = None) -> dict:
    """Trasa + trasa tylko po drogach utwardzonych (porównanie) jako GeoJSON w WGS84. Każda trasa dostaje szansę
    przejazdu z zespołu niepewności (trafficability.risk). Z `confidence` (np. 0.9) trasa omija piksele, w których
    szansa NO-GO przekracza 1 - confidence."""
    from pyproj import Transformer
    from trafficability import mobility, risk, roads
    passes = max(1, min(int(passes or 1), MAX_PASSES))
    if width_m is not None and not 0 <= width_m <= 200:
        raise ValueError("szerokość korytarza: od 0 do 200 m")
    g = grids(area_id, category, day, passes)
    m, day, info = g["m"], g["day"], g["info"]
    st_off, st_un, st_gr, lay, forest = g["st_off"], g["st_un"], g["st_gr"], g["lay"], g["forest"]
    ens_off, ens_un, ens_gr, sig = risk.ensemble(g)
    if confidence is not None and not 0.5 <= confidence < 1.0:
        raise ValueError("pewność: od 0,5 do 0,99")
    x0, y0, x1, y1 = m["bbox"]
    h, w = forest.shape
    to_utm = Transformer.from_crs(4326, m["epsg"], always_xy=True)
    to_wgs = Transformer.from_crs(m["epsg"], 4326, always_xy=True)

    def rc(latlon):
        x, y = to_utm.transform(latlon[1], latlon[0])
        return (int((y1 - y) / (y1 - y0) * h), int((x - x0) / (x1 - x0) * w))

    def ll(px):
        a = np.array(px, dtype=float)
        x = x0 + (a[:, 1] + 0.5) * (x1 - x0) / w
        y = y1 - (a[:, 0] + 0.5) * (y1 - y0) / h
        lon, lat = to_wgs.transform(x, y)
        return [[round(float(lo), 6), round(float(la), 6)] for lo, la in zip(lon, lat)]

    out = {"pojazd": category, "dzien": day, "dzien_info": {k: info.get(k) for k in ("rain_mm", "frost", "snow_m")},
           "zrodla": [roads.SOURCE, "Sentinel-1 + bilans wodny (mapa dnia)"],
           "uwaga": "Prędkości, kary za cieki i nośność dróg gruntowych są robocze. Las poza drogami zablokowany. "
                    "Mosty z OSM; brak tagu maxweight nie znaczy, że most uniesie każdy pojazd.",
           "pewnosc": confidence, "niepewnosc": sig, "przejazdy": passes,
           "vci": round(mobility.vci(category, passes)), "szerokosc_m": width_m,
           "szansa_opis": "Szansa przejazdu: udział wariantów mapy (zespół 40 zaburzeń nośności), w których na trasie "
                          "nie ma miejsca NO-GO. Odchylenia robocze, do zawężenia pomiarami w terenie."}
    q_used = None
    if confidence is not None:
        # błąd wspólny sprawia, że piksele zawodzą razem: zaostrzamy próg pikseli, aż cała trasa osiągnie pewność
        for q in sorted({confidence, (1 + confidence) / 2, 0.975, 1.0}):
            so, su, sg = (risk.quantile_status(e_, q) for e_ in (ens_off, ens_un, ens_gr))
            p_, *_ = route(corridor(cost_grid(category, lay, so, su, forest, False, sg), lay["road"], width_m, lay.get("dukt")),
                           rc(start_latlon), rc(end_latlon), SNAP_PX)
            if p_ is None:
                break
            st_off, st_un, st_gr, q_used = so, su, sg, q
            if risk.path_success(p_, lay, ens_off, ens_un, ens_gr) >= confidence:
                break
    out["prog_pikseli"] = q_used
    for key, paved_only in (("trasa", False), ("tylko_utwardzone", True)):
        cost = cost_grid(category, lay, st_off, st_un, forest, paved_only, st_gr)
        cost = corridor(cost, lay["road"], width_m, lay.get("dukt"))
        # tylko utwardzone: start/cel to najbliższy punkt drogi utwardzonej, bez limitu odległości
        path, secs, s, e = route(cost, rc(start_latlon), rc(end_latlon), max(h, w) if paved_only else SNAP_PX)
        if path is None:
            stuck = [n for n, p_ in (("start", rc(start_latlon)), ("cel", rc(end_latlon)))
                     if not (0 <= p_[0] < h and 0 <= p_[1] < w and cost[p_] > 0)]
            why = ("start albo cel w terenie nieprzejezdnym" if s is None or e is None else
                   f"{' i '.join(stuck)} w miejscu nieprzejezdnym tego dnia, a najbliższe przejezdne miejsce nie ma "
                   "połączenia z celem" if stuck else "brak przejazdu przy tych warunkach")
            out[key] = {"znaleziona": False, "powod": why}
            continue
        segs = describe(path, lay, st_off, st_un, st_gr)
        feats, by = [], {}
        weak, crossings = [], []
        from trafficability.roads import CIEK
        for (surf, st, extra, ciek), px in segs:
            ln = _length_m(px)
            by.setdefault(surf, {"GO": 0.0, "CAUTION": 0.0})[st if st in ("GO", "CAUTION") else "GO"] += ln
            coords = ll(px)
            feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords if len(coords) > 1
                                                          else coords * 2},
                          "properties": {"nawierzchnia": surf, "status": st, "brod": extra == "brod",
                                         "przeprawa": extra, "ciek": CIEK.get(ciek), "dlugosc_m": round(ln)}})
            mid = coords[len(coords) // 2]
            if extra:
                crossings.append({"lon": mid[0], "lat": mid[1], "rodzaj": extra, "ciek": CIEK.get(ciek),
                                  "nawierzchnia": surf, "dlugosc_m": round(ln)})
            elif st == "CAUTION":
                weak.append({"lon": mid[0], "lat": mid[1], "dlugosc_m": round(ln), "nawierzchnia": surf,
                             "powod": "nośność na granicy"})
        total = _length_m(path)
        ends = ll([path[0], path[-1]])
        out[key] = {"znaleziona": True, "dlugosc_km": round(total / 1000, 2), "czas_min": round(secs / 60),
                    "poczatek": [ends[0][1], ends[0][0]], "koniec": [ends[1][1], ends[1][0]],
                    "km_wg_nawierzchni": {k: {s_: round(v / 1000, 2) for s_, v in d_.items()} for k, d_ in by.items()},
                    "slabe_miejsca": sorted(weak, key=lambda x: -x["dlugosc_m"])[:10],
                    "przeprawy": crossings,
                    "geojson": {"type": "FeatureCollection", "features": feats},
                    "szansa_przejazdu": round(risk.path_success(path, lay, ens_off, ens_un, ens_gr), 2),
                    "start_przesuniety": s != rc(start_latlon), "cel_przesuniety": e != rc(end_latlon),
                    "dojazd_do_drogi_m": round((np.hypot(*np.subtract(s, rc(start_latlon))) +
                                                np.hypot(*np.subtract(e, rc(end_latlon)))) * RES_M)}
    return out
