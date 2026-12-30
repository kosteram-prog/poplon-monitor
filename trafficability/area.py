"""Obszary terenu (doliny, pasy mokradeł) jako obiekty aplikacji: archiwum Sentinel-1, wilgotność, GO/NO-GO, prognoza.

Uogólnienie pilotażu z Białowieży (pilot_bialowieza.py + mapa GO) na dowolny prostokąt narysowany w aplikacji.

Rejestr: katalog TERRAIN_DIR (domyślnie ./teren_obszary), jeden podkatalog na obszar:
  meta.json      nazwa, geometria (WKT WGS84), bbox UTM, status, postęp, błąd, podsumowanie
  scenes/*.npz   sceny S1 (VV, VH, maska) jak w s1_archive
  *.npy          referencje, maska lasu, okno bezlistne
  warstwy/*.png  nakładki RGBA w WGS84 + warstwy.json (granice do Leaflet imageOverlay)

Zadanie (run): katalog -> pobranie scen -> referencje i maska lasu -> gleba i bilans -> dopasowanie radar->RWC
(wspólne nachylenie, wyraz wolny wg pory roku) -> mapy dla ostatniej użytecznej sceny -> podsumowanie.
Prognoza (forecast): bilans wodny z prognozą Open-Meteo na 10 dni dla gleby obszaru, status wg klasy pojazdu.
Wszystkie wyniki niekalibrowane (oznaczone w podsumowaniu).
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
import uuid
from datetime import date, datetime, timedelta, timezone

import numpy as np
from trafficability.params import MODEL as _MODEL

from trafficability import s1_archive as s1

log = logging.getLogger("trafficability.area")

TERRAIN_DIR = os.environ.get("TERRAIN_DIR", "teren_obszary")
# Copernicus Process API odrzuca obraz szerszy lub wyższy niż 2500 px. Przy pikselu 20 m to 50 km.
PROCESS_MAX_PX = 2500
MIN_SIDE_M, MAX_SIDE_M = 500, s1.RES_M * PROCESS_MAX_PX
# Obszar większy niż MAX_SIDE_M dzielony na kafle (18.12.2026): rdzeń kafla do TILE_M, liczony z zakładką TILE_OVERLAP_M
# (radar, NMT, wysokość nad ciekiem, model wody gruntowej bez błędów krawędzi), oceniany i pokazywany tylko w rdzeniu,
# więc kafle stykają się bez nakładania. Kafle liczone po kolei, żeby nie brakowało pamięci.
TILE_M, TILE_OVERLAP_M = 40_000, 2_000
GROUP_MAX_SIDE_M, GROUP_MAX_TILES = 300_000, 60
GROUPS_DIR = "_grupy"
ARCHIVE_YEARS = 3
LEAF_OFF = ((3, 15), (4, 30))
SUMMER = ((6, 15), (8, 31))
SOILMAP_CACHE = "_mapa_glebowa"      # wspólna pamięć podręczna paczek mapy glebowej (nie jest obszarem)
LEAF_MIN_DB = _MODEL["leaf_min_db"].value   # rejestr: params.MODEL
SEASON = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
STATUS_RGBA = {0: (46, 158, 68, 170), 1: (242, 193, 46, 190), 2: (215, 48, 31, 200)}
_lock = threading.Lock()
_running: dict = {}


# ---------------------------------------------------------------------------------------------- rejestr
def _dir(area_id: str) -> str:
    return os.path.join(TERRAIN_DIR, area_id)


def _meta_path(area_id: str) -> str:
    return os.path.join(_dir(area_id), "meta.json")


def load(area_id: str) -> dict | None:
    p = _meta_path(area_id)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save(meta: dict):
    os.makedirs(_dir(meta["id"]), exist_ok=True)
    tmp = _meta_path(meta["id"]) + ".tmp"
    with _lock:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1, default=str)
        os.replace(tmp, _meta_path(meta["id"]))


def update(area_id: str, **kw):
    m = load(area_id)
    if m is None:
        return
    m.update(kw)
    save(m)


def list_areas() -> list:
    if not os.path.isdir(TERRAIN_DIR):
        return []
    out = []
    for d in sorted(os.listdir(TERRAIN_DIR)):
        m = load(d)
        if m:
            out.append({k: m.get(k) for k in ("id", "name", "status", "progress", "stage", "error", "created_at",
                                              "bbox_wgs", "summary", "grupa", "grupa_nazwa", "kafel")})
    return sorted(out, key=lambda m: m.get("created_at") or "", reverse=True)


def delete(area_id: str) -> bool:
    if not os.path.isdir(_dir(area_id)) or area_id in _running:
        return False
    shutil.rmtree(_dir(area_id))
    return True


def _utm(g):
    from pyproj import Transformer
    c = g.centroid
    epsg = 32600 + int((c.x + 180) // 6) + 1
    return epsg, Transformer.from_crs(4326, epsg, always_xy=True), Transformer.from_crs(epsg, 4326, always_xy=True)


def _new_meta(name: str, g_eval, g_box, extra: dict | None = None) -> dict:
    """Meta obszaru: siatka (radar, NMT) z prostokąta opisanego na g_box, ocena tylko w g_eval (WGS84)."""
    epsg, to, back = _utm(g_box)
    xs, ys = to.transform(*zip(*g_box.envelope.exterior.coords))
    R = s1.RES_M
    bbox = [int(min(xs) // R * R), int(min(ys) // R * R), int(-(-max(xs) // R) * R), int(-(-max(ys) // R) * R)]
    lo, la = back.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
    c = g_eval.centroid
    meta = {"id": uuid.uuid4().hex[:10], "name": (name or "obszar").strip()[:120], "geometry_wkt": g_eval.wkt,
            "epsg": epsg, "bbox": bbox, "bbox_wgs": [min(lo), min(la), max(lo), max(la)],
            "center": [c.y, c.x], "status": "queued", "stage": "w kolejce", "progress": 0.0, "error": None,
            "created_at": datetime.now().isoformat(timespec="seconds"), "summary": None, **(extra or {})}
    save(meta)
    return meta


def create(name: str, geometry_wkt: str) -> dict:
    """Nowy obszar z wielokąta WGS84. Radar i siatka biorą prostokąt opisany; ocena jest tylko wewnątrz wielokąta.
    Obszar dłuższy niż MAX_SIDE_M staje się grupą kafli (zwracana meta grupy z listą "kafle")."""
    from shapely import wkt as shapely_wkt
    g = shapely_wkt.loads(geometry_wkt)
    if g.is_empty or g.geom_type != "Polygon" or len(g.exterior.coords) < 4:
        raise ValueError("Obszar musi być wielokątem o co najmniej 3 narożnikach, w WGS84.")
    if not g.is_valid or g.area <= 0:
        raise ValueError("Wielokąt przecina sam siebie albo nie ma pola. Cofnij punkt i poprowadź krawędź inaczej.")
    _, to, _ = _utm(g)
    xs, ys = to.transform(*zip(*g.envelope.exterior.coords))
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    if min(w, h) < MIN_SIDE_M:
        raise ValueError(f"Krótszy bok prostokąta opisanego musi mieć co najmniej {MIN_SIDE_M} m. "
                         f"Ten ma {w / 1000:.1f} × {h / 1000:.1f} km.")
    if max(w, h) <= MAX_SIDE_M:
        return _new_meta(name, g, g)
    return create_group(name, g)


def create_group(name: str, g) -> dict:
    """Duży obszar jako kafle: siatka w jednym układzie UTM, rdzenie równe i nie większe niż TILE_M."""
    import math
    from shapely.geometry import box
    from shapely.ops import transform as sh_transform
    epsg, to, back = _utm(g)
    gu = sh_transform(to.transform, g)
    x0, y0, x1, y1 = gu.bounds
    if max(x1 - x0, y1 - y0) > GROUP_MAX_SIDE_M:
        raise ValueError(f"Obszar ma {(x1 - x0) / 1000:.0f} × {(y1 - y0) / 1000:.0f} km; dłuższy bok może mieć "
                         f"co najwyżej {GROUP_MAX_SIDE_M / 1000:.0f} km (to i tak kilkadziesiąt kafli).")
    nx, ny = math.ceil((x1 - x0) / TILE_M), math.ceil((y1 - y0) / TILE_M)
    dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
    cells = []
    for j in range(ny):
        for i in range(nx):
            core = box(x0 + i * dx, y0 + j * dy, x0 + (i + 1) * dx, y0 + (j + 1) * dy)
            ev = gu.intersection(core)
            if ev.is_empty or ev.area < 1e6:            # mniej niż 1 km² wielokąta w kafelku: pomijamy
                continue
            if ev.geom_type != "Polygon":               # wielokąt wklęsły może dać kilka kawałków: największy
                ev = max(getattr(ev, "geoms", [ev]), key=lambda q: q.area)
                if ev.geom_type != "Polygon" or ev.area < 1e6:
                    continue
            boxg = core.buffer(TILE_OVERLAP_M, join_style=2).intersection(box(x0, y0, x1, y1).buffer(
                TILE_OVERLAP_M, join_style=2))
            cells.append((j, i, ev, boxg))
    if len(cells) > GROUP_MAX_TILES:
        raise ValueError(f"To {len(cells)} kafli; najwięcej {GROUP_MAX_TILES}. Narysuj mniejszy obszar.")
    gid = "g" + uuid.uuid4().hex[:9]
    gname = (name or "obszar").strip()[:100]
    ids = []
    for k, (j, i, ev, boxg) in enumerate(cells, 1):
        m = _new_meta(f"{gname} – kafel {k}/{len(cells)}", sh_transform(back.transform, ev),
                      sh_transform(back.transform, boxg),
                      {"grupa": gid, "grupa_nazwa": gname, "kafel": f"{k}/{len(cells)}"})
        ids.append(m["id"])
    grp = {"id": gid, "name": gname, "grupa": True, "geometry_wkt": g.wkt, "kafle": ids,
           "siatka": [nx, ny], "kafel_km": [round(dx / 1000, 1), round(dy / 1000, 1)],
           "created_at": datetime.now().isoformat(timespec="seconds")}
    gd = os.path.join(TERRAIN_DIR, GROUPS_DIR)
    os.makedirs(gd, exist_ok=True)
    with open(os.path.join(gd, f"{gid}.json"), "w", encoding="utf-8") as fh:
        json.dump(grp, fh, ensure_ascii=False)
    return grp


def load_group(gid: str) -> dict | None:
    p = os.path.join(TERRAIN_DIR, GROUPS_DIR, f"{os.path.basename(gid)}.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def covers_point(meta: dict, lat: float, lon: float) -> bool:
    """Czy punkt leży w narysowanym wielokącie (nie tylko w prostokącie opisanym)."""
    wkt = meta.get("geometry_wkt")
    if not wkt:
        return True
    from shapely import wkt as shapely_wkt
    from shapely.geometry import Point
    return bool(shapely_wkt.loads(wkt).covers(Point(float(lon), float(lat))))


def inside_mask(meta: dict, shape: tuple) -> np.ndarray:
    """Piksele wewnątrz narysowanego wielokąta. Brak geometrii = cała siatka."""
    h, w = shape
    if not meta.get("geometry_wkt"):
        return np.ones((h, w), dtype=bool)
    from shapely import wkt as shapely_wkt
    from shapely.ops import transform as sh_transform
    from pyproj import Transformer
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    g = shapely_wkt.loads(meta["geometry_wkt"])
    if not g.is_valid:
        g = g.buffer(0)
    g = sh_transform(Transformer.from_crs(4326, int(meta["epsg"]), always_xy=True).transform, g)
    x0, y0, x1, y1 = meta["bbox"]
    painted = rasterize([(g, 1)], out_shape=(h, w), transform=from_bounds(x0, y0, x1, y1, w, h), fill=0, dtype="uint8")
    return painted.astype(bool)


# ---------------------------------------------------------------------------------------------- zadanie
def start(area_id: str, years: int = ARCHIVE_YEARS) -> bool:
    if area_id in _running:
        return False
    t = threading.Thread(target=_run_safe, args=(area_id, years), daemon=True, name=f"teren-{area_id}")
    _running[area_id] = t
    t.start()
    return True


def start_group(gid: str, years: int = ARCHIVE_YEARS) -> bool:
    """Kafle grupy po kolei w jednym wątku (pamięć i limit usługi radarowej). Gotowe kafle pomijane."""
    grp = load_group(gid)
    if grp is None or gid in _running:
        return False

    def go():
        try:
            for tid in grp["kafle"]:
                m = load(tid)
                if m is None or m.get("status") == "done":
                    continue
                _running[tid] = threading.current_thread()
                _run_safe(tid, years)
        finally:
            _running.pop(gid, None)
    t = threading.Thread(target=go, daemon=True, name=f"grupa-{gid}")
    _running[gid] = t
    t.start()
    return True


def resume_groups() -> list:
    """Wznawia grupy kafli przerwane restartem aplikacji (kafle w kolejce albo 'running' bez wątku)."""
    gd = os.path.join(TERRAIN_DIR, GROUPS_DIR)
    out = []
    if not os.path.isdir(gd):
        return out
    for f in sorted(os.listdir(gd)):
        if not f.endswith(".json"):
            continue
        gid = f[:-5]
        grp = load_group(gid)
        if not grp or gid in _running:
            continue
        todo = [t for t in grp["kafle"] if (load(t) or {}).get("status") in ("queued", "running")
                and t not in _running]
        if todo and start_group(gid):
            out.append(gid)
    return out


def _run_safe(area_id: str, years: int):
    try:
        run(area_id, years)
    except Exception as e:                                    # błąd zadania widoczny w aplikacji
        log.exception("obszar %s", area_id)
        update(area_id, status="error", error=str(e)[:400], stage="błąd")
    finally:
        _running.pop(area_id, None)


def _token():
    import core
    return core.cdse_token()


def _in(d, win):
    (m0, d0), (m1, d1) = win
    return (m0, d0) <= (d.month, d.day) <= (m1, d1)


def run(area_id: str, years: int = ARCHIVE_YEARS, today: date | None = None):
    m = load(area_id)
    if m is None:
        raise ValueError("nie ma takiego obszaru")
    today = today or date.today()
    d = _dir(area_id)
    sd = os.path.join(d, "scenes")
    os.makedirs(sd, exist_ok=True)
    update(area_id, status="running", stage="katalog Sentinel-1", progress=0.02, error=None)

    t0 = (today - timedelta(days=365 * years)).isoformat()
    scenes = s1.catalog(m["bbox_wgs"], t0, (today - timedelta(days=1)).isoformat(), _token())
    if not scenes:
        raise RuntimeError("Brak przelotów Sentinel-1 nad obszarem.")
    orbit = s1.pick_orbit(scenes)
    chosen = [s for s in scenes if s["relative_orbit"] == orbit]
    all_passes = scenes                            # do wyboru dodatkowych orbit po analizie
    lat, lon = m["center"]
    flags = s1.scene_flags(lat, lon, [s["datetime"] for s in chosen])
    cat = [{"datetime": s["datetime"].isoformat(), "orbit_state": s["orbit_state"], **f} for s, f in zip(chosen, flags)]
    update(area_id, relative_orbit=orbit, n_scenes=len(cat), stage=f"pobieranie {len(cat)} scen",
           progress=0.05)

    tok, t_tok = _token(), time.time()
    enc = lambda a: np.where(np.isfinite(a), np.round((a + s1.DB_OFFSET) * s1.DB_SCALE), 0).astype(np.uint16)
    for i, s in enumerate(cat):
        f = os.path.join(sd, f"{s['datetime'][:10]}.npz")
        if not os.path.exists(f):
            if time.time() - t_tok > 240:
                tok, t_tok = _token(), time.time()
            try:
                vv, vh, mask = s1.fetch_scene(m["bbox"], m["epsg"], datetime.fromisoformat(s["datetime"]),
                                              s["orbit_state"], tok)
                tmp = f[:-4] + ".part.npz"                # zapis przez plik tymczasowy: przerwanie nie zostawi uszkodzonej sceny
                np.savez_compressed(tmp, vv=enc(vv), vh=enc(vh), mask=mask)
                os.replace(tmp, f)
            except Exception as e:
                log.warning("scena %s: %s", s["datetime"][:10], e)
        if i % 5 == 0:
            update(area_id, stage=f"pobieranie scen {i + 1}/{len(cat)}", progress=0.05 + 0.75 * (i + 1) / len(cat))
    with open(os.path.join(d, "catalog.json"), "w", encoding="utf-8") as fh:
        json.dump(cat, fh)
    update(area_id, stage="rzeźba terenu (NMT)", progress=0.8)
    from trafficability import dem
    dem.ensure(area_id, progress=lambda txt: update(area_id, stage=txt))
    update(area_id, stage="referencje i mapy", progress=0.82)
    summary = analyse(area_id, cat, today)
    update(area_id, stage="stałe przeszkody (las, woda, zabudowa, tory)", progress=0.97)
    try:
        from trafficability import zones
        zones.permanent(area_id)                 # przy okazji pobiera zabudowę i tory z OSM (przeszkody.npz)
        from trafficability import vegetation
        vegetation.ensure(area_id, progress=lambda txt: update(area_id, stage=txt))
        las0 = np.load(os.path.join(d, "las.npy"))
        if (las0 & ~drop_low_vegetation(area_id, las0)).mean() > 0.01:   # niska roślinność w "lesie": przelicz
            update(area_id, stage="referencje i mapy (bez niskiej roślinności w masce lasu)")
            summary = analyse(area_id, cat, today)
        import threading                         # LiDAR długo: w tle, obszar jest już gotowy na modelu Meta/WRI
        threading.Thread(target=vegetation.ensure, args=(area_id,), kwargs={"lidar": True}, daemon=True,
                         name=f"lidar-{area_id}").start()
    except Exception as e:                       # bez OSM obszar i tak działa; przeszkody dociągną się później
        log.warning("stałe przeszkody: %s", e)
    update(area_id, stage="dodatkowe orbity Sentinel-1", progress=0.985)
    try:
        from trafficability import orbits
        orbits.choose(area_id, _token(), all_passes)
        orbits.sync(area_id, _token(), all_passes, budget_s=900)
    except Exception as e:                       # bez dodatkowych orbit mapy działają na jednej
        log.warning("dodatkowe orbity: %s", e)
    update(area_id, stage="woda gruntowa (model zwierciadła, wodowskaz IMGW)", progress=0.99)
    try:
        from trafficability import groundwater
        groundwater.build(area_id, today=today)
        groundwater.recalibrate(area_id)         # poziom radaru dopasowany do modelu jednolitego (etap 3 audytu)
    except Exception as e:                       # bez modelu wody gruntowej mapy działają jak dotąd
        log.warning("woda gruntowa: %s", e)
    update(area_id, status="done", stage="gotowe", progress=1.0, summary=summary,
           finished_at=datetime.now().isoformat(timespec="seconds"))


# Łąki 2z/3z na dnie doliny (HAND < 1 m) traktujemy jak mursz/torf także bez wiosennego wzrostu VV. Test 17.12.2026:
# w dolinie Biebrzy zalane turzycowiska dają wiosną SPADEK VV, więc sam sygnał wiosenny torfu nie wskazywał; AUC częstości
# NO-GO z mokradłami BDOT10k: Biebrza 0,43 -> 0,68, Białowieża 0,81 -> 0,88, Barycz 0,75 -> 0,73.
ORGANIC_HAND_M = _MODEL["organic_hand_m"].value   # rejestr: params.MODEL
LOW_VEG_M = _MODEL["low_veg_m"].value   # rejestr: params.MODEL


def drop_low_vegetation(area_id: str, las: np.ndarray) -> np.ndarray:
    """Maska lasu z radaru bez pikseli z niską roślinnością wg wysokości koron (LiDAR/Meta), gdy są dane.
    Biebrza 17.12.2026: 89% mokradeł BDOT10k w "lesie" z radaru miało korony < 2 m (wysokie turzyce i trzciny latem
    dają silne VH jak las), więc bagna wypadały z oceny nośności."""
    from scipy.ndimage import median_filter
    try:
        from trafficability import vegetation
        veg = vegetation.load(area_id)
    except Exception:
        veg = None
    if veg is None or veg["wysokosc"].shape != las.shape:
        return las
    h = median_filter(np.nan_to_num(veg["wysokosc"].astype(np.float32), nan=99.0), size=3)
    known = np.asarray(veg.get("zrodlo", np.ones(las.shape)), dtype=np.int16) > 0
    return las & ~(known & (h < LOW_VEG_M))


def analyse(area_id: str, cat: list, today: date | None = None) -> dict:
    """Referencje, maska lasu, okno bezlistne, dopasowanie radar->RWC, mapy statusu dla ostatniej sceny."""
    from trafficability import bucket, mobility, soilgrid, soilmap_pl, sources
    from trafficability import params as prm
    m = load(area_id)
    d = _dir(area_id)
    rows, shape = [], None
    for s in cat:
        f = os.path.join(d, "scenes", f"{s['datetime'][:10]}.npz")
        if os.path.exists(f):
            z = np.load(f)
            if z["mask"].mean() >= 0.98:
                rows.append((date.fromisoformat(s["datetime"][:10]), s, f))
                shape = z["vv"].shape
    if len(rows) < s1.MIN_SCENES_REF:
        raise RuntimeError(f"Za mało pełnych scen ({len(rows)}) do referencji.")
    dates = [r[0] for r in rows]
    usable = np.array([bool(r[1].get("usable")) for r in rows])
    leaf = np.array([_in(x, LEAF_OFF) for x in dates]) & usable
    summ = np.array([_in(x, SUMMER) for x in dates]) & usable

    def _strip(st):                               # statystyki po pikselach, pas po pasie (18.12.2026: brak pamięci)
        vv, vh = st["vv"], st["vh"]
        r = s1.references(vv, usable)
        n = vv.shape[1:]
        out = {"dry_db": r["dry_db"], "wet_db": r["wet_db"], "sensitivity_db": r["sensitivity_db"]}
        out["lms"] = (s1._nan_percentiles(vv[leaf], (50,))[0] - s1._nan_percentiles(vv[summ], (50,))[0]
                      ).astype(np.float32) if leaf.any() and summ.any() else np.full(n, np.nan, np.float32)
        out["water"] = s1.permanent_water(vv[usable], vh[usable]) if usable.any() else np.zeros(n, bool)
        out["vh_summer"] = s1._nan_percentiles(vh[summ], (50,))[0].astype(np.float32) if summ.any() \
            else np.full(n, np.nan, np.float32)
        return out
    agg = s1.strip_stats([r[2] for r in rows], ("vv", "vh"), _strip, shape)
    refs = {k: agg[k] for k in ("dry_db", "wet_db", "sensitivity_db")}
    lms, water = agg["lms"], agg["water"]
    las, f_thr = s1.forest_mask_from_vh(agg["vh_summer"], exclude=water) if summ.any() else \
        (np.zeros(shape, bool), float("nan"))
    del agg
    las &= ~water
    las = drop_low_vegetation(area_id, las)
    # "forest" w całym module = poza oceną nośności: las (radar nie widzi gleby) albo stała woda (stawy, jeziora)
    forest = las | water
    barrier = (~forest) & (s1.box_mean(lms, 2) >= LEAF_MIN_DB)
    for k, a in {"dry_db": refs["dry_db"], "wet_db": refs["wet_db"], "sens_db": refs["sensitivity_db"],
                 "forest": forest, "las": las, "water": water, "leafoff_db": lms, "barrier": barrier}.items():
        np.save(os.path.join(d, f"{k}.npy"), a)

    lat, lon = m["center"]
    # gleba się nie zmienia: przy ponownym liczeniu (aktualizacja o nowe sceny) bierzemy ją z dysku
    pt_path, grid_path = os.path.join(d, "soil_point.json"), os.path.join(d, "soil_grid.npz")
    soil_pt, grid = None, None
    if os.path.exists(pt_path):
        with open(pt_path, encoding="utf-8") as fh:
            soil_pt = json.load(fh)
    else:
        try:
            soil_pt = sources.soil_at(lat, lon)
            with open(pt_path, "w", encoding="utf-8") as fh:
                json.dump(soil_pt, fh)
        except Exception as e:                   # REST SoilGrids bywa niedostępne; mapa 250 m to osobna usługa
            log.warning("SoilGrids punkt niedostępny dla %s: %s", area_id, e)
    if os.path.exists(grid_path):
        z = np.load(grid_path)
        grid = {k: z[k] for k in ("sand_pct", "clay_pct", "om_pct")}
        if grid["sand_pct"].shape != forest.shape:
            grid = None
    if grid is None:
        try:
            grid = soilgrid.fetch(m["bbox"], m["epsg"], forest.shape, fallback=soil_pt)
            np.savez_compressed(grid_path, **grid)
        except Exception as e:                   # bez mapy gleb: jeden punkt jak wcześniej
            log.warning("soilgrid failed for %s: %s", area_id, e)
    if soil_pt is None:
        if grid is None:
            raise RuntimeError("SoilGrids niedostępne (punkt i mapa) — spróbuj później")
        soil_pt = {k: round(float(np.median(grid[k])), 1) for k in ("sand_pct", "clay_pct", "om_pct")} | {
            "source": soilgrid.SOURCE + " (mediana obszaru)"}
    kompleks, from_map = None, None
    if grid is not None:
        try:                                     # Polska: mapa glebowo-rolnicza (kompleksy) nadpisuje SoilGrids
            feats = soilmap_pl.features_for_area(m["bbox_wgs"], os.path.join(TERRAIN_DIR, SOILMAP_CACHE),
                                                 progress=lambda txt: update(area_id, stage=txt))
            if feats:
                kompleks = soilmap_pl.rasterize(feats, m["bbox"], m["epsg"], forest.shape)
                valley = None                                  # dno doliny: łąki 2z/3z to tam zwykle mursz albo torf
                from trafficability import dem as _dem
                rel0 = _dem.load(area_id)
                if rel0 is not None and "hand" in rel0:
                    valley = np.nan_to_num(rel0["hand"], nan=99.0) < ORGANIC_HAND_M
                grid, from_map = soilmap_pl.merge_with_grid(kompleks, grid, lms, valley)
                np.save(os.path.join(d, "kompleks.npy"), kompleks.astype(str))
        except Exception as e:
            log.warning("mapa glebowo-rolnicza niedostępna dla %s: %s", area_id, e)
    if grid is not None:                         # bez mapy glebowej: dno doliny jak mursz/torf (SoilGrids nie widzi torfu)
        from trafficability import dem as _dem2
        rel1 = _dem2.load(area_id)
        if rel1 is not None and "hand" in rel1:
            no_map = ~np.asarray(from_map, bool) if from_map is not None else np.ones(forest.shape, bool)
            fb = no_map & ~forest & (np.nan_to_num(rel1["hand"], nan=99.0) < _MODEL["organic_no_map_hand_m"].value)
            if fb.any():
                s2, c2, om2 = soilmap_pl.ORGANIC["2z"]
                grid = {k: np.array(v, dtype=np.float32, copy=True) for k, v in grid.items()}
                grid["sand_pct"][fb], grid["clay_pct"][fb], grid["om_pct"][fb] = s2, c2, om2
    if grid is not None:                         # gleba użyta w mapach (po scaleniu) — dla map dziennych
        np.savez_compressed(os.path.join(d, "soil_used.npz"), **{k: np.asarray(v, np.float32) for k, v in grid.items()})
    src = f"{soilmap_pl.SOURCE} + {soilgrid.SOURCE}" if from_map is not None and from_map.any() else None
    soil = dominant_soil(grid, forest, src) if grid is not None else soil_pt
    with open(os.path.join(d, "soil.json"), "w", encoding="utf-8") as fh:
        json.dump(soil, fh)
    w = sources.weather_for(lat, lon, dates[0], dates[-1])
    b = bucket.run(soil["sand_pct"], soil["clay_pct"], min(soil["om_pct"], mobility.OM_MAX_SR), w)
    wet = mobility.wet_rwc(b, w, soil["sand_pct"], soil["clay_pct"], soil["om_pct"], prm.BUCKET["transient_k"].value)
    idx = {x: i for i, x in enumerate(b["dates"])}
    X, Y, S, keys, dates_fit = [], [], [], [], []
    for x, u in zip(dates, usable):
        if not u or x not in idx:
            continue
        mi = s1.scene_mi(d, x, refs)               # indeks z dysku (uint8), nie 150 map w pamięci
        keys.append(x)
        if np.isfinite(mi[~forest]).any():
            X.append(float(np.nanmedian(mi[~forest])))
            Y.append(float(wet[idx[x], 0]))
            S.append(SEASON[x.month])
            dates_fit.append(x)
    X, Y, S = np.array(X), np.array(Y), np.array(S)
    A = np.column_stack([X] + [(S == k).astype(float) for k in range(4)])
    present = [k for k in range(4) if (S == k).any()]
    coef, *_ = np.linalg.lstsq(A[:, [0] + [k + 1 for k in present]], Y, rcond=None)
    a1 = float(coef[0])
    a0 = {k: float(c) for k, c in zip(present, coef[1:])}
    r = float(np.corrcoef(A[:, [0] + [k + 1 for k in present]] @ coef, Y)[0, 1]) if len(Y) > 2 else float("nan")
    fit = {"a1": a1, "a0_season": a0, "r": r, "n": int(len(Y))}
    if A0_MODEL == "harm" and len(Y) >= 12:
        # wyraz wolny jako gładka funkcja dnia roku (1. harmoniczna) zamiast skoku na granicy pór roku
        doy = np.array([x.timetuple().tm_yday for x in dates_fit], float) * 2 * np.pi / 365.25
        H = np.column_stack([X, np.ones_like(X), np.cos(doy), np.sin(doy)])
        ch, *_ = np.linalg.lstsq(H, Y, rcond=None)
        mid = (np.arange(1, 13) * 30.44 - 15.2) * 2 * np.pi / 365.25
        fit.update({"a1": float(ch[0]), "a0_month": {str(mo): float(ch[1] + ch[2] * np.cos(t) + ch[3] * np.sin(t))
                                                     for mo, t in zip(range(1, 13), mid)},
                    "r": float(np.corrcoef(H @ ch, Y)[0, 1]), "a0_model": "harm"})
        a1 = fit["a1"]
    a0 = load_a0(fit)
    with open(os.path.join(d, "fit.json"), "w", encoding="utf-8") as fh:
        json.dump(fit, fh)

    # wilgotność tła: radar normowany w każdym pikselu osobno nie widzi miejsc stale mokrych (walidacja 10.12.2026)
    from trafficability import dem
    relief = dem.load(area_id)
    if relief is not None and "hand" not in relief:
        # nowy obszar: cieki z OSM (drogi.npz) powstają dopiero teraz, gdy jest siatka; bez nich NMT nie ma HAND
        try:
            from trafficability import roads
            roads.ensure(area_id)
            relief = dem.build(area_id)
        except Exception as e:
            log.warning("HAND niedostępny: %s", e)
    hand = relief.get("hand") if relief else None
    comps = background_components(lms, kompleks, hand, water)
    maps = _SceneMaps(d, keys)
    target = maps.mean([x for x in keys if SEASON[x.month] == BG_REF_SEASON])
    weights = background_weights(comps, target, ~forest)
    bg_w = combine_background(comps, weights)
    np.save(os.path.join(d, "tlo_w.npy"), bg_w.astype(np.float32))
    tlo = fit_background(maps, a0, a1, bg_w, forest)
    tlo["wagi"] = weights
    with open(os.path.join(d, "tlo.json"), "w", encoding="utf-8") as fh:
        json.dump(tlo, fh)

    last = max(maps)
    i = idx[last]
    a0_last = a0_for(a0, last.month)
    rwc = np.where(forest, np.nan, radar_rwc(maps[last], last.month, a0, a1, ~forest)
                   + background_offset(tlo, bg_w, last.month)).astype(np.float32)
    np.save(os.path.join(d, "moisture_last.npy"), maps[last])
    layers = {"wilgotnosc": _rgba_blues(maps[last]), "las": _rgba_mask(las, (60, 110, 60, 110)),
              "woda": _rgba_mask(water, (30, 90, 200, 190)),
              "podtopienia_wiosna": _rgba_diverging(lms), "bariera": _rgba_mask(barrier, (43, 123, 186, 150))}
    if grid is not None:
        props = mobility.soil_props(grid["sand_pct"], grid["clay_pct"], grid["om_pct"])
        layers["gleba"] = _rgba_soil(props["uscs"])
    else:
        props = mobility.soil_props(soil["sand_pct"], soil["clay_pct"], soil["om_pct"])
    th = mobility.theta_from_rwc(rwc, props, prm.BUCKET["transient_k"].value)
    from trafficability.fieldwork import calibration_scale
    rci = (mobility.rci(th, props) * calibration_scale(m)).astype(np.float32)
    np.save(os.path.join(d, "rci_last.npy"), rci)
    fine = ~np.char.startswith(np.asarray(props["uscs"]).astype(str), "S")
    uscs_open = np.broadcast_to(np.asarray(props["uscs"]), forest.shape)[~forest]
    soil_mix = {str(k): round(float(n) / max(1, uscs_open.size) * 100)
                for k, n in zip(*np.unique(uscs_open, return_counts=True))}
    stats = {}
    for cat_key in mobility.CATEGORIES:
        st = mobility.classify(rci, cat_key, 1, b["rain_today_mm"][i], fine)
        layers[f"status_{cat_key}"] = _rgba_status(st)
        op = st >= 0
        stats[cat_key] = {k: round(float(np.mean(st[op] == v)) * 100) if op.any() else None
                          for k, v in (("GO", 0), ("CAUTION", 1), ("NO-GO", 2))}
    write_layers(area_id, layers)
    return {"scen": len(rows), "uzytecznych": int(usable.sum()), "ostatnia_scena": last.isoformat(),
            "las_udzial": round(float(las.mean()), 3), "woda_udzial": round(float(water.mean()), 3), "bariera_km2": round(float(barrier.sum()) * s1.RES_M ** 2 / 1e6, 2),
            "dopasowanie_r": round(r, 2), "tlo_beta": tlo["beta"], "status_teren_otwarty": stats, "gleba": soil, "gleba_uscs": mobility.uscs_from_texture(soil["sand_pct"], soil["clay_pct"], soil["om_pct"]),
            "gleba_mapa": grid is not None, "gleba_udzialy": soil_mix,
            "gleba_zrodlo": ("mapa glebowo-rolnicza + SoilGrids" if from_map is not None and from_map.any()
                             else ("SoilGrids 250 m" if grid is not None else "SoilGrids, punkt")),
            "gleba_z_mapy_pl": round(float(from_map[~forest].mean()) * 100) if from_map is not None and (~forest).any() else 0,
            "kompleksy": _shares(kompleks[~forest]) if kompleks is not None else None,
            "rci_mediana": round(float(np.nanmedian(rci)), 1) if np.isfinite(rci).any() else None,
            "uwaga": "Wyniki niekalibrowane: nośność RCI z równań WES dla klasy gleby, VCI orientacyjne dla klasy pojazdu, bez pomiarów penetrometrem."}


BG_LEAF_FULL_DB = 2.0       # wiosenny wzrost VV, przy którym sygnał podtopień daje pełne 1
BG_HI, BG_LO = 0.5, 0.1     # piksele "stale mokre" i "suche" do kontrastu sezonowego
BG_REF_SEASON = 1           # wiosna (III-V): wtedy radar dobrze rozróżnia mokradła (AUC 0,82 z BDOT10k)


BG_HAND_M = _MODEL["bg_hand_m"].value   # rejestr: params.MODEL


def background_index(leafoff_db, kompleks, forest, hand=None) -> np.ndarray:
    """Wskaźnik stałej wilgotności 0..1 — średnia dostępnych składników: wiosenne podtopienia z radaru, łąki 3z/2z
    z mapy glebowo-rolniczej i wysokość nad ciekiem (HAND z NMT i cieków OSM). BDOT10k celowo nie wchodzi do
    wskaźnika: zostaje niezależnym sprawdzianem (Białowieża: AUC z mokradłami 0,87 bez HAND, 0,94 z HAND)."""
    parts = [np.clip(np.nan_to_num(s1.box_mean(leafoff_db, 2), nan=0.0) / BG_LEAF_FULL_DB, 0.0, 1.0)]
    if kompleks is not None:
        k = np.asarray(kompleks).astype(str)
        parts.append(np.where(k == "3z", 1.0, np.where(k == "2z", 0.6, 0.0)))
    if hand is not None and np.isfinite(hand).any():
        parts.append(np.clip(1.0 - np.nan_to_num(hand, nan=BG_HAND_M) / BG_HAND_M, 0.0, 1.0))
    return np.clip(np.mean(parts, axis=0), 0.0, 1.0).astype(np.float32)


BG_WATER_BUFFER_M = (50.0, 150.0)   # pas przy wodzie stałej: 1 do 50 m od brzegu, liniowo do 0 przy 150 m


def background_components(leafoff_db, kompleks=None, hand=None, water=None) -> dict:
    """Składniki wskaźnika tła (każdy 0..1), te, które są dostępne w obszarze."""
    from scipy.ndimage import distance_transform_edt
    out = {"wiosna": np.clip(np.nan_to_num(s1.box_mean(leafoff_db, 2), nan=0.0) / BG_LEAF_FULL_DB, 0.0, 1.0)}
    if kompleks is not None:
        k = np.asarray(kompleks).astype(str)
        if np.isin(k, ["3z", "2z"]).any():
            out["laki_3z_2z"] = np.where(k == "3z", 1.0, np.where(k == "2z", 0.6, 0.0))
    if hand is not None and np.isfinite(hand).any():
        out["wys_nad_ciekiem"] = np.clip(1.0 - np.nan_to_num(hand, nan=BG_HAND_M) / BG_HAND_M, 0.0, 1.0)
    if water is not None and np.asarray(water).any() and not np.asarray(water).all():
        dist = distance_transform_edt(~np.asarray(water, bool)) * s1.RES_M
        a, b = BG_WATER_BUFFER_M
        out["pas_przy_wodzie"] = np.where(np.asarray(water, bool), 0.0, np.clip((b - dist) / (b - a), 0.0, 1.0))
    return {k: v.astype(np.float32) for k, v in out.items()}


def fit_background_weights(comps: dict, target, open_mask) -> dict:
    """Wagi składników (>= 0, suma 1) dobrane w każdym obszarze tak, żeby wskaźnik odtwarzał wiosenny obraz
    wilgotności z radaru (wiosną detekcja zmian dobrze wskazuje mokradła: AUC 0,82 Białowieża, 0,87 Barycz).
    Nieujemne najmniejsze kwadraty na wartościach standaryzowanych; bez celu albo przy porażce: wagi równe."""
    names = list(comps)
    equal = {k: round(1.0 / len(names), 3) for k in names}
    if target is None or len(names) == 1:
        return equal
    from scipy.optimize import nnls
    ok = np.asarray(open_mask, bool) & np.isfinite(target)
    if ok.sum() < 200:
        return equal
    X = np.stack([comps[k][ok] for k in names], axis=1).astype(np.float64)
    sd = X.std(axis=0)
    keep = sd > 1e-6
    if not keep.any():
        return equal
    y = target[ok].astype(np.float64)
    y = (y - y.mean()) / (y.std() or 1.0)
    Xs = (X[:, keep] - X[:, keep].mean(axis=0)) / sd[keep]
    sub = np.random.default_rng(0).choice(len(y), min(len(y), 50000), replace=False)
    coef, _ = nnls(Xs[sub], y[sub])
    w = np.zeros(len(names))
    w[keep] = coef / sd[keep]                 # z powrotem do skali składnika 0..1
    if w.sum() <= 0:
        return equal
    w = w / w.sum()
    return {k: round(float(x), 3) for k, x in zip(names, w)}


# Zaufanie do przestrzennego obrazu radaru (odchylenia piksela od średniej terenu otwartego) w porach roku.
# Walidacja z BDOT10k (Białowieża, Barycz): poza wiosną układ "gdzie mokro" z detekcji zmian jest słaby albo
# odwrócony (zima Barycz AUC 0,25); przy wadze 0,25 i tle: zima 0,66 / 0,90, lato 0,81 / 0,94, jesień 0,85 / 0,93.
# Średni poziom wilgotności z radaru (dopasowanie do bilansu) zostaje w pełni — zmniejszamy tylko rozrzut przestrzenny.
# 17.12.2026: zimą wzór przestrzenny radaru wyłączony (waga 0). Na czterech obszarach zimowe AUC z mokradłami BDOT10k
# z wagą 0,25 było odwrócone albo słabe (Biebrza 0,31, Kodeń 0,18, Barycz 0,46); z wagą 0: 0,64 / 0,63 / 0,81,
# Białowieża 0,93. Zimą mapy opierają się na poziomie wilgotności z radaru i bilansu oraz na tle.
RADAR_SPATIAL_WEIGHT = _MODEL["radar_spatial_weight"].value   # rejestr: params.MODEL
A0_MODEL = os.environ.get("A0_MODEL", "pora")    # "pora": stały w porze roku; "harm": gładki w ciągu roku (test 17.12.2026: Białowieża i Barycz lepiej wiosną, Biebrza NO-GO AUC 0,69 -> 0,54, więc nie domyślnie)


def load_a0(fit: dict) -> dict:
    """Wyrazy wolne dopasowania radar -> RWC: pory roku (klucze 0-3) i, jeśli są, miesiące (klucze 101-112)."""
    a0 = {int(k): float(v) for k, v in fit["a0_season"].items()}
    for k, v in (fit.get("a0_month") or {}).items():
        a0[100 + int(k)] = float(v)
    return a0


def a0_for(a0: dict, month: int) -> float:
    if 100 + month in a0:
        return a0[100 + month]
    seas = [v for k, v in a0.items() if k < 100]
    return a0.get(SEASON[month], float(np.mean(seas)) if seas else 0.0)


def radar_rwc(mi, month: int, a0: dict, a1: float, open_mask=None, mi_mean: float | None = None):
    """RWC z indeksu radarowego: poziom z dopasowania (a0 pory roku + a1 * średnia), rozrzut przestrzenny
    tłumiony poza wiosną (RADAR_SPATIAL_WEIGHT). mi_mean podany z zewnątrz, gdy liczymy pojedynczy piksel."""
    s_ = SEASON[month]
    a0s = a0_for(a0, month)
    mi = np.asarray(mi, dtype=float)
    if mi_mean is None:
        sel = mi[np.asarray(open_mask, bool)] if open_mask is not None else mi
        mi_mean = float(np.nanmean(sel)) if np.isfinite(sel).any() else 0.0
    lam = RADAR_SPATIAL_WEIGHT.get(s_, 1.0)
    return a0s + a1 * (mi_mean + lam * (mi - mi_mean))


BG_SPRING_SHARE = _MODEL["bg_spring_share"].value   # rejestr: params.MODEL


def background_weights(comps: dict, target, open_mask) -> dict:
    """Wagi wskaźnika tła: sygnał wiosenny ma stały udział BG_SPRING_SHARE, a składniki spoza radaru (łąki, HAND,
    pas przy wodzie) dzielą resztę wg dopasowania do wiosennego obrazu radaru. Dobieranie wag wszystkich składników
    naraz premiowało sygnał wiosenny, bo pochodzi z tych samych scen co cel (Białowieża: AUC z BDOT 0,83 zamiast
    0,94). Ten wariant: Białowieża 0,94, Barycz 0,85 (wagi równe: 0,94 i 0,82)."""
    rest = {k: v for k, v in comps.items() if k != "wiosna"}
    if not rest:
        return {"wiosna": 1.0}
    wr = fit_background_weights(rest, target, open_mask)
    return {"wiosna": BG_SPRING_SHARE, **{k: round((1 - BG_SPRING_SHARE) * x, 3) for k, x in wr.items()}}


def combine_background(comps: dict, weights: dict) -> np.ndarray:
    tot = sum(weights.values()) or 1.0
    w = sum(weights[k] * comps[k] for k in comps) / tot
    return np.clip(w, 0.0, 1.0).astype(np.float32)


class _SceneMaps:
    """Mapy indeksu wilgotności scen czytane z dysku na żądanie (s1.scene_mi), z interfejsem słownika."""
    def __init__(self, area_dir: str, keys: list):
        self.d, self.keys = area_dir, list(keys)

    def __getitem__(self, x):
        return s1.scene_mi(self.d, x)

    def __iter__(self):
        return iter(self.keys)

    def __len__(self):
        return len(self.keys)

    def items(self):
        for x in self.keys:
            yield x, self[x]

    def mean(self, keys):
        if not keys:
            return None
        acc, cnt = None, None
        for x in keys:
            a = self[x]
            ok = np.isfinite(a)
            acc = np.where(ok, a, 0.0) if acc is None else acc + np.where(ok, a, 0.0)
            cnt = ok.astype(np.int32) if cnt is None else cnt + ok
        with np.errstate(all="ignore"):
            return np.where(cnt > 0, acc / cnt, np.nan).astype(np.float32)


def fit_background(maps, a0: dict, a1: float, bg_w, forest) -> dict:
    """Przesunięcie RWC dla pikseli stale mokrych w każdej porze roku: tyle, żeby kontrast mokre-suche był co najmniej
    taki jak wiosną (wtedy radar widzi go dobrze). beta[pora] mnoży wskaźnik tła (0..1)."""
    op = ~np.asarray(forest, bool)
    hi, lo = op & (bg_w >= BG_HI), op & (bg_w < BG_LO)
    contrast = {}
    if hi.sum() >= 50 and lo.sum() >= 50:
        acc: dict = {}
        for x, mi in maps.items():
            s_ = SEASON[x.month]
            rwc = radar_rwc(mi, x.month, a0, a1, op)
            if np.isfinite(rwc[hi]).any() and np.isfinite(rwc[lo]).any():
                acc.setdefault(s_, []).append(float(np.nanmean(rwc[hi]) - np.nanmean(rwc[lo])))
        contrast = {s_: float(np.mean(v)) for s_, v in acc.items()}
    ref = contrast.get(BG_REF_SEASON)
    beta = {str(s_): round(max(0.0, ref - c), 3) if ref is not None else 0.0 for s_, c in contrast.items()}
    return {"beta": beta, "kontrast": {str(k): round(v, 3) for k, v in contrast.items()},
            "piksele_mokre": int(hi.sum()), "piksele_suche": int(lo.sum())}


def background_offset(tlo: dict | None, bg_w, month: int):
    if not tlo:
        return 0.0
    return float(tlo["beta"].get(str(SEASON[month]), 0.0)) * np.asarray(bg_w, dtype=np.float32)


def load_background(area_dir: str):
    """(tlo.json, wskaźnik) albo (None, 0) dla obszarów liczonych przed poprawką."""
    p, w = os.path.join(area_dir, "tlo.json"), os.path.join(area_dir, "tlo_w.npy")
    if not (os.path.exists(p) and os.path.exists(w)):
        return None, 0.0
    with open(p, encoding="utf-8") as fh:
        return json.load(fh), np.load(w)


def dominant_soil(grid: dict, forest, source: str | None = None) -> dict:
    """Gleba reprezentatywna dla terenu otwartego: najczęstsza klasa USCS poza lasem i mediana tekstury w niej.
    Ta gleba napędza bilans wodny, dopasowanie radaru i prognozę."""
    from trafficability import mobility, soilgrid
    open_ = ~np.asarray(forest, dtype=bool)
    if not open_.any():
        open_ = np.ones_like(open_)
    u = np.asarray(mobility.uscs_from_texture(grid["sand_pct"], grid["clay_pct"], grid["om_pct"]))
    codes, counts = np.unique(u[open_], return_counts=True)
    top = codes[np.argmax(counts)]
    sel = open_ & (u == top)
    return {k: round(float(np.median(grid[k][sel])), 1) for k in ("sand_pct", "clay_pct", "om_pct")} | {
        "source": (source or soilgrid.SOURCE) + f"; mediana dla klasy {top} na terenie otwartym ({round(sel.sum() / open_.sum() * 100)}%)"}


def _shares(a) -> dict:
    a = np.asarray(a).astype(str)
    a = a[a != ""]
    if a.size == 0:
        return {}
    k, n = np.unique(a, return_counts=True)
    return {str(x): round(float(c) / a.size * 100) for x, c in zip(k, n) if c / a.size >= 0.005}


SOIL_RGBA = {"SP": (237, 214, 150), "SM": (222, 190, 120), "SM-SC": (205, 170, 110), "SC": (190, 150, 100),
             "ML": (200, 200, 160), "CL-ML": (175, 160, 130), "CL": (160, 120, 90), "CH": (130, 90, 70),
             "MH": (150, 140, 120), "OL": (110, 100, 70), "OH": (60, 45, 35), "SW": (240, 220, 160)}


def _rgba_soil(uscs):
    out = np.zeros(np.shape(uscs) + (4,), np.uint8)
    for k, rgb in SOIL_RGBA.items():
        out[uscs == k] = rgb + (170,)
    return out


# ---------------------------------------------------------------------------------------------- nakładki
def _rgba_blues(m):
    v = np.clip(np.nan_to_num(m, nan=-1), -1, 1)
    out = np.zeros(m.shape + (4,), np.uint8)
    ok = np.isfinite(m)
    out[..., 0] = np.where(ok, 230 - 200 * v, 0)
    out[..., 1] = np.where(ok, 240 - 140 * v, 0)
    out[..., 2] = np.where(ok, 255 - 60 * v, 0)
    out[..., 3] = np.where(ok, 190, 0)
    return out


def _rgba_diverging(a, lim=4.0):
    v = np.clip(np.nan_to_num(a, nan=0) / lim, -1, 1)
    out = np.zeros(a.shape + (4,), np.uint8)
    out[..., 0] = np.where(v > 0, 255, 255 * (1 + v))
    out[..., 1] = 255 * (1 - np.abs(v))
    out[..., 2] = np.where(v < 0, 255, 255 * (1 - v))
    out[..., 3] = np.where(np.isfinite(a), (np.abs(v) * 220).astype(int), 0)
    return out


def _rgba_mask(mask, rgba):
    out = np.zeros(mask.shape + (4,), np.uint8)
    out[mask] = rgba
    return out


def _rgba_status(st):
    out = np.zeros(st.shape + (4,), np.uint8)
    for k, rgba in STATUS_RGBA.items():
        out[st == k] = rgba
    return out


def write_layers(area_id: str, layers: dict, out_dir: str | None = None):
    """RGBA w siatce UTM obszaru -> PNG w WGS84 (najbliższy sąsiad) + granice dla Leaflet."""
    import rasterio
    from PIL import Image
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, calculate_default_transform, reproject
    m = load(area_id)
    x0, y0, x1, y1 = m["bbox"]
    h, w = next(iter(layers.values())).shape[:2]
    src_tr = from_origin(x0, y1, (x1 - x0) / w, (y1 - y0) / h)
    dst_tr, dw, dh = calculate_default_transform(f"EPSG:{m['epsg']}", "EPSG:4326", w, h, x0, y0, x1, y1)
    od = os.path.join(_dir(area_id), "warstwy")
    os.makedirs(od, exist_ok=True)
    for name, rgba in layers.items():
        dst = np.zeros((4, dh, dw), np.uint8)
        for k in range(4):
            reproject(np.ascontiguousarray(rgba[..., k]), dst[k], src_transform=src_tr, src_crs=f"EPSG:{m['epsg']}",
                      dst_transform=dst_tr, dst_crs="EPSG:4326", resampling=Resampling.nearest)
        Image.fromarray(np.moveaxis(dst, 0, -1), "RGBA").save(os.path.join(out_dir or od, f"{name}.png"))
    if out_dir:
        return
    west, north = dst_tr.c, dst_tr.f
    east, south = west + dst_tr.a * dw, north + dst_tr.e * dh
    with open(os.path.join(od, "warstwy.json"), "w", encoding="utf-8") as fh:
        json.dump({"bounds": [[south, west], [north, east]], "layers": sorted(layers)}, fh)


# ---------------------------------------------------------------------------------------------- prognoza
def forecast(area_id: str, category: str, passes: int = 1, days: int = 10) -> dict:
    """Status na najbliższe dni dla gleby obszaru (bilans wodny + prognoza pogody) i kategorii pojazdu."""
    from trafficability import mobility, sources
    import weather as _w
    m = load(area_id)
    if m is None:
        raise ValueError("nie ma takiego obszaru")
    p = os.path.join(_dir(area_id), "soil.json")
    lat, lon = m["center"]
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            soil = json.load(fh)
    else:
        soil = sources.soil_at(lat, lon)
    today = date.today()
    first = today - timedelta(days=2)
    rows = sources.weather_for(lat, lon, first, today, days)
    fc = {r["date"].isoformat() for r in rows if r.get("is_forecast")}
    from trafficability import frost as frost_mod
    try:
        fr, fr_note = frost_mod.fetch(lat, lon, first, today, days), None
    except Exception as e:                       # bez temperatury gleby: liczymy jak dotąd, z adnotacją
        log.warning("frost fetch failed: %s", e)
        fr, fr_note = None, "Brak danych o temperaturze gleby i śniegu: zmarzlina i śnieg nieuwzględnione."
    from trafficability.fieldwork import calibration_scale
    out = mobility.assess_series(soil, rows, category, passes, first_day=first, frost=fr, rci_scale=calibration_scale(m))
    for d_ in out:
        d_["is_forecast"] = d_["date"] in fc
    props = mobility.soil_props(soil["sand_pct"], soil["clay_pct"], soil.get("om_pct", 2.0))
    return {"area": m["id"], "pojazd": category, "kategoria": mobility.CATEGORIES[category], "przejazdy": passes,
            "vci": round(mobility.vci(category, passes)), "gleba_uscs": props["uscs"], "soil": soil,
            "sources": [soil.get("source", "SoilGrids"), _w.OPEN_METEO_ATTRIBUTION] + ([frost_mod.SOURCE] if fr else []),
            "days": out, "uwaga_mroz": fr_note,
            "uwaga": "Bilans wodny dla gleby obszaru (jeden punkt SoilGrids); mapa z radaru pokazuje, gdzie jest mokrzej. "
                     "RCI i VCI orientacyjne, do sprawdzenia penetrometrem."}
