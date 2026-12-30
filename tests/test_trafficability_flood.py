"""Woda z radaru na bieżąco (trafficability/flood.py) — bez sieci."""
import json
import os
from datetime import date, timedelta

import numpy as np
import pytest

from trafficability import area, daily, flood, routing, s1_archive as s1
from tests.test_trafficability_area import tmp_dir  # noqa: F401  (fixture autouse)
from tests.test_trafficability_fieldwork import _setup


def _enc(db):
    return np.round((np.asarray(db, np.float32) + s1.DB_OFFSET) * s1.DB_SCALE).astype(np.uint16)


def test_detect_excludes_forest_permanent_and_specks():
    vv = np.full((20, 20), -10.0, np.float32); vh = np.full((20, 20), -16.0, np.float32)
    vv[2:6, 2:6] = -22; vh[2:6, 2:6] = -28          # rozlewisko 16 px
    vv[10, 10] = -22; vh[10, 10] = -28              # pojedynczy piksel: szum
    vv[14:17, 14:17] = -22; vh[14:17, 14:17] = -28  # pod lasem
    las = np.zeros((20, 20), bool); las[14:17, 14:17] = True
    perm = np.zeros((20, 20), bool); perm[2:4, 2:6] = True
    w = flood.detect(vv, vh, las, perm)
    assert w.sum() == 8 and w[4:6, 2:6].all() and not w[10, 10] and not w[14:17, 14:17].any()


def _scene(aid, day, water_box=None, usable=True):
    d = area._dir(aid)
    shape = np.load(os.path.join(d, "forest.npy")).shape
    vv = np.full(shape, -10.0); vh = np.full(shape, -16.0)
    if water_box:
        r0, r1, c0, c1 = water_box
        vv[r0:r1, c0:c1] = -22; vh[r0:r1, c0:c1] = -28
    os.makedirs(os.path.join(d, "scenes"), exist_ok=True)
    np.savez_compressed(os.path.join(d, "scenes", f"{day}.npz"), vv=_enc(vv), vh=_enc(vh), mask=np.ones(shape, bool))
    p = os.path.join(d, "catalog.json")
    cat = json.load(open(p)) if os.path.exists(p) else []
    cat = [c for c in cat if c["datetime"][:10] != day] + [{"datetime": f"{day}T05:00:00+00:00", "usable": usable}]
    json.dump(cat, open(p, "w"))
    return shape


def _open_box(aid, size=6, day=None):
    """Prostokąt terenu otwartego z oceną (bez lasu i wody stałej, w wielokącie)."""
    d = area._dir(aid)
    ok = ~np.load(os.path.join(d, "forest.npy"))
    if day:
        ok &= daily.status_day(aid, day, "gasienicowy_lekki") >= 0
    h, w = ok.shape
    for r in range(0, h - size, 2):
        for c in range(0, w - size, 2):
            if ok[r:r + size, c:c + size].all():
                return r, r + size, c, c + size
    raise AssertionError("brak terenu otwartego")


def test_scene_selection_and_maps(monkeypatch):
    aid, scene, pts, _ = _setup(monkeypatch)
    day = scene.isoformat()
    box = _open_box(aid)
    later = (scene + timedelta(days=1)).isoformat()
    _scene(aid, later, box)
    _scene(aid, (scene + timedelta(days=2)).isoformat(), None, usable=False)       # mróz/śnieg: pomijana
    assert flood.scene_for(aid, (scene + timedelta(days=5)).isoformat()) == later
    assert flood.scene_for(aid, (scene + timedelta(days=1 + flood.MAX_AGE_D + 1)).isoformat()) is None
    t = (scene + timedelta(days=3)).isoformat()
    w, s = flood.current(aid, t)
    assert s == later and w[box[0]:box[1], box[2]:box[3]].all() and w.sum() == 36
    st = np.zeros(w.shape, np.int8); st[-1, -1] = -1
    a, b = flood.apply(aid, t, st, st.copy())
    assert (a[w] == 2).all() and (a[~w & (st >= 0)] == 0).all() and a[-1, -1] == -1 and (b == a).all()
    g = flood.geojson(aid, t)
    assert g["scena"] == later and g["ha"] == pytest.approx(36 * 0.04, rel=0.05) and len(g["features"]) == 1
    assert flood.geojson(aid, day)["features"] == []                               # scena z wodą jest późniejsza


def test_status_day_and_routing_use_radar_water(monkeypatch):
    aid, scene, pts, _ = _setup(monkeypatch)
    day = scene.isoformat()
    box = _open_box(aid, day=day)
    _scene(aid, day, box)
    st = daily.status_day(aid, day, "gasienicowy_lekki")
    assert (st[box[0]:box[1], box[2]:box[3]] == 2).all()
    d = area._dir(aid)
    shape = st.shape
    np.savez_compressed(os.path.join(d, "drogi.npz"), road=np.zeros(shape, np.uint8), bridge=np.zeros(shape, bool),
                        maxweight=np.zeros(shape, np.float32), water=np.zeros(shape, np.uint8))
    g = routing.grids(aid, "gasienicowy_lekki", day)
    assert (g["st_off"][box[0]:box[1], box[2]:box[3]] == 2).all() and (g["st_un"][box[0]:box[1], box[2]:box[3]] == 2).all()
    so, su, sg = g["member"](g["rci"])
    assert (so[box[0]:box[1], box[2]:box[3]] == 2).all()
    from pyproj import Transformer
    m = area.load(aid)
    x0, y0, x1, y1 = m["bbox"]
    lon, lat = Transformer.from_crs(m["epsg"], 4326, always_xy=True).transform(x0 + (box[2] + 2.5) * 20, y1 - (box[0] + 2.5) * 20)
    from trafficability import point
    e = point.explain(aid, day, "osobowy", lat, lon)
    assert e["status"] == "NO-GO" and "radarowym" in e["powody"][0]


def test_api_radar_water(monkeypatch):
    from fastapi.testclient import TestClient
    import app as appmod
    aid, scene, pts, _ = _setup(monkeypatch)
    _scene(aid, scene.isoformat(), _open_box(aid))
    c = TestClient(appmod.app)
    j = c.get(f"/api/teren/obszary/{aid}/woda_radar/{scene.isoformat()}.geojson").json()
    assert j["scena"] == scene.isoformat() and j["features"]
    assert c.get(f"/api/teren/obszary/{aid}/woda_radar/zle.geojson").status_code == 422


def test_stage_water_floods_valley_floor_below_river_level(monkeypatch):
    """Zalew ze stanu rzeki: HAND poniżej (stan - percentyl STAGE_Q)/100 m; niski stan = brak zalewu."""
    from trafficability import groundwater
    m = area.create("Dolina", "POLYGON((23.80 52.70,23.86 52.70,23.86 52.74,23.80 52.74,23.80 52.70))")
    d = area._dir(m["id"])
    hand = np.tile(np.linspace(0, 3, 10, dtype=np.float32), (5, 1))
    np.savez(os.path.join(d, "teren_dem.npz"), hand=hand)
    os.makedirs(os.path.join(os.path.dirname(d), "_imgw"), exist_ok=True)
    stany = {(date(2021, 1, 1) + timedelta(days=i)).isoformat(): 200.0 + (i % 100) for i in range(400)}
    with open(os.path.join(os.path.dirname(d), "_imgw", "imgw_1.json"), "w") as fh:
        json.dump({"stany": stany}, fh)
    monkeypatch.setattr(groundwater, "_load", lambda _d: {"info": {"rzeka": {"id": "1"}}})
    q = float(np.percentile(list(stany.values()), flood.STAGE_Q))
    monkeypatch.setattr(groundwater, "river_now", lambda a, day: {"nazwa": "X", "rzeka": "R", "stan_cm": q + 100, "data": day})
    w, info = flood.stage_water(m["id"], "2024-03-20", hand.shape)
    assert info["poziom_m"] == pytest.approx(1.0) and w.sum() == (hand < 1.0).sum() and not w[:, -1].any()
    monkeypatch.setattr(groundwater, "river_now", lambda a, day: {"nazwa": "X", "rzeka": "R", "stan_cm": q - 10, "data": day})
    w, info = flood.stage_water(m["id"], "2024-03-21", hand.shape)
    assert w is None and info["poziom_m"] < 0
    st = np.zeros(hand.shape, np.int8); st[0, 0] = -1
    monkeypatch.setattr(groundwater, "river_now", lambda a, day: {"nazwa": "X", "rzeka": "R", "stan_cm": q + 100, "data": day})
    out = flood.apply(m["id"], "2024-03-20", st)
    fl = hand < 1.0; fl[0, 0] = False
    assert out[0, 0] == -1 and (out[fl] == 2).all() and out[1, -1] == 0          # las/brak oceny zostaje -1


def test_stage_water_stops_at_dike(monkeypatch):
    """Wał z BDOT10k: teren za wałem, nisko nad ciekiem, nie jest zalewany ze stanu rzeki."""
    from trafficability import groundwater, roads
    m = area.create("Dolina", "POLYGON((23.80 52.70,23.86 52.70,23.86 52.74,23.80 52.74,23.80 52.70))")
    d = area._dir(m["id"])
    hand = np.full((5, 10), 0.3, np.float32); hand[:, 0] = 0.0          # koryto w kolumnie 0, płaskie dno
    np.savez(os.path.join(d, "teren_dem.npz"), hand=hand)
    dk = np.zeros((5, 10), bool); dk[:, 4] = True                       # wał wzdłuż kolumny 4
    np.save(os.path.join(d, "waly.npy"), dk)
    os.makedirs(os.path.join(os.path.dirname(d), "_imgw"), exist_ok=True)
    stany = {(date(2021, 1, 1) + timedelta(days=i)).isoformat(): 200.0 + (i % 100) for i in range(400)}
    with open(os.path.join(os.path.dirname(d), "_imgw", "imgw_1.json"), "w") as fh:
        json.dump({"stany": stany}, fh)
    monkeypatch.setattr(groundwater, "_load", lambda _d: {"info": {"rzeka": {"id": "1"}}})
    q = float(np.percentile(list(stany.values()), flood.STAGE_Q))
    monkeypatch.setattr(groundwater, "river_now", lambda a, day: {"nazwa": "X", "rzeka": "R", "stan_cm": q + 100, "data": day})
    w, info = flood.stage_water(m["id"], "2024-03-20", hand.shape)
    assert info["waly"] and w[:, :4].all() and not w[:, 4:].any()


def test_stage_water_disabled_when_valley_floods_almost_entirely(monkeypatch):
    """Gdy przy stanie z 95. percentyla zalewa się > STAGE_MAX_SHARE terenu (Barycz), reguła jest wyłączona."""
    from trafficability import groundwater
    m = area.create("Dolina", "POLYGON((23.80 52.70,23.86 52.70,23.86 52.74,23.80 52.74,23.80 52.70))")
    d = area._dir(m["id"])
    np.savez(os.path.join(d, "teren_dem.npz"), hand=np.zeros((5, 10), np.float32))
    os.makedirs(os.path.join(os.path.dirname(d), "_imgw"), exist_ok=True)
    stany = {(date(2021, 1, 1) + timedelta(days=i)).isoformat(): 200.0 + (i % 100) for i in range(400)}
    with open(os.path.join(os.path.dirname(d), "_imgw", "imgw_1.json"), "w") as fh:
        json.dump({"stany": stany}, fh)
    monkeypatch.setattr(groundwater, "_load", lambda _d: {"info": {"rzeka": {"id": "1"}}})
    monkeypatch.setattr(groundwater, "river_now", lambda a, day: {"nazwa": "X", "rzeka": "R", "stan_cm": 400.0, "data": day})
    w, info = flood.stage_water(m["id"], "2024-03-20", (5, 10))
    assert w is None and info["wylaczona"] and info["udzial_przy_q95"] == 1.0
