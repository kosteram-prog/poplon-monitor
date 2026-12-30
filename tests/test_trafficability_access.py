"""Gdzie da się wjechać (trafficability/access.py) — bez sieci."""
import os

import numpy as np
import pytest

from trafficability import access, area, daily, routing
from tests.test_trafficability_area import tmp_dir  # noqa: F401  (fixture autouse)
from tests.test_trafficability_fieldwork import _setup


def _fake_grids(aid, day, shape):
    m = area.load(aid)
    h, w = shape
    st = np.full(shape, 2, np.int8)              # wszędzie NO-GO
    road = np.zeros(shape, np.uint8)
    road[10, :] = 1                               # droga utwardzona w poprzek
    st[11:30, 20:40] = 0                          # płat A przy drodze (19 x 20 px)
    st[11:15, 30:40] = 1                          # część CAUTION
    st[60:80, 60:80] = 0                          # płat B odcięty (wokół NO-GO)
    st[40:44, 100:103] = 0                        # płat C za mały (12 px < 1 ha)
    st[11:14, 100:103] = 0
    forest = np.zeros(shape, bool)
    lay = {"road": road, "bridge": np.zeros(shape, bool), "maxweight": np.zeros(shape, np.float32),
           "water": np.zeros(shape, np.uint8)}
    return {"m": m, "day": day, "meta": {}, "info": {}, "st_off": st, "st_un": st, "st_gr": st, "lay": lay,
            "forest": forest, "rci": np.zeros(shape, np.float32)}


def test_reachable_patches_from_road(monkeypatch):
    aid, scene, pts, _ = _setup(monkeypatch)
    day = scene.isoformat()
    shape = np.load(os.path.join(area._dir(aid), "forest.npy")).shape
    monkeypatch.setattr(routing, "grids", lambda a, c, d=None: _fake_grids(a, day, shape))
    monkeypatch.setattr(area, "inside_mask", lambda m, s: np.ones(s, bool))
    monkeypatch.setattr(access, "_stable_mask", lambda a, c, s: None)
    r = access.reachable(aid, day, "osobowy")
    assert len(r["features"]) == 1                # B odcięty, C za mały
    p = r["features"][0]["properties"]
    assert p["nr"] == 1 and p["ha"] == pytest.approx(19 * 20 * 0.04, rel=0.01)
    assert p["caution_pct"] == round(40 / 380 * 100)
    assert 1 <= p["czas_min"] <= 3 and r["zrodlo"] == "drogi utwardzone"
    lat, lon = p["wjazd"]
    lo, la, hi, ha = area.load(aid)["bbox_wgs"]
    assert la <= lat <= ha and lo <= lon <= hi
    assert r == access.reachable(aid, day, "osobowy")          # z pamięci podręcznej


def test_stable_flag(monkeypatch):
    aid, scene, pts, _ = _setup(monkeypatch)
    day = scene.isoformat()
    shape = np.load(os.path.join(area._dir(aid), "forest.npy")).shape
    monkeypatch.setattr(routing, "grids", lambda a, c, d=None: _fake_grids(a, day, shape))
    monkeypatch.setattr(area, "inside_mask", lambda m, s: np.ones(s, bool))
    stable = np.zeros(shape, bool); stable[11:30, 20:40] = True
    monkeypatch.setattr(access, "_stable_mask", lambda a, c, s: stable)
    monkeypatch.setattr(daily, "load_meta", lambda a: {"days": [{"date": day}]})
    r = access.reachable(aid, day, "osobowy", min_ha=0.5)
    assert r["features"][0]["properties"]["pewny"] is True and r["pewne"] == 1 and r["stabilnosc"]


def test_reachable_real_grids_and_api(monkeypatch):
    from fastapi.testclient import TestClient
    import app as app_module
    from trafficability import roads
    aid, scene, pts, _ = _setup(monkeypatch)
    d = area._dir(aid)
    shape = np.load(os.path.join(d, "forest.npy")).shape
    road = np.zeros(shape, np.uint8); road[:, 5] = 1
    np.savez_compressed(os.path.join(d, "drogi.npz"), road=road, bridge=np.zeros(shape, bool),
                        maxweight=np.zeros(shape, np.float32), water=np.zeros(shape, np.uint8))
    monkeypatch.setattr(roads, "obstacles", lambda *a, **k: None)
    r = access.reachable(aid, scene.isoformat(), "terenowy")
    for f in r["features"]:
        assert f["properties"]["ha"] >= access.MIN_HA and f["properties"]["czas_min"] >= 1
    assert [f["properties"]["czas_min"] for f in r["features"]] == sorted(f["properties"]["czas_min"] for f in r["features"])
    c = TestClient(app_module.app)
    a = c.get(f"/api/teren/obszary/{aid}/dojazd/{scene.isoformat()}/terenowy.geojson")
    assert a.status_code == 200 and a.json()["type"] == "FeatureCollection"
    assert c.get(f"/api/teren/obszary/{aid}/dojazd/{scene.isoformat()}/x.geojson").status_code == 422


def test_dirt_track_does_not_split_patch(monkeypatch):
    aid, scene, pts, _ = _setup(monkeypatch)
    day = scene.isoformat()
    shape = np.load(os.path.join(area._dir(aid), "forest.npy")).shape

    def grids(a, c, d=None):
        g = _fake_grids(a, day, shape)
        g["lay"]["road"][11:30, 30] = 2           # droga gruntowa przez środek płatu A
        return g
    monkeypatch.setattr(routing, "grids", grids)
    monkeypatch.setattr(area, "inside_mask", lambda m, s: np.ones(s, bool))
    monkeypatch.setattr(access, "_stable_mask", lambda a, c, s: None)
    r = access.reachable(aid, day, "osobowy")
    assert len(r["features"]) == 1 and r["features"][0]["properties"]["ha"] == pytest.approx(19 * 19 * 0.04, rel=0.01)
