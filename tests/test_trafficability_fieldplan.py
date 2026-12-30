"""Plan pomiarów (trafficability/fieldplan.py) — bez sieci."""
import os

import numpy as np

from trafficability import area, daily, fieldplan
from tests.test_trafficability_area import _analysed_area, tmp_dir  # noqa: F401


def test_plan_spreads_points_over_rci_range_and_near_roads(monkeypatch):
    aid, weather = _analysed_area(monkeypatch)
    d = area._dir(aid)
    forest = np.load(os.path.join(d, "forest.npy"))
    road = np.zeros(forest.shape, np.uint8); road[::25, :] = 2; road[:, ::25] = 1
    np.savez_compressed(os.path.join(d, "drogi.npz"), road=road, water=np.zeros_like(road),
                        bridge=np.zeros(road.shape, bool), maxweight=np.zeros(road.shape, np.float32))
    rci = np.tile(np.linspace(10, 200, forest.shape[1], dtype=np.float32), (forest.shape[0], 1))
    np.save(os.path.join(d, "rci_last.npy"), rci)
    p = fieldplan.plan(aid, n=10)
    pts = p["punkty"]
    assert 5 <= len(pts) <= 10 and pts[0]["rci_mapy"] > pts[-1]["rci_mapy"]
    assert pts[0]["zakres"] == "suche" and pts[-1]["zakres"] == "mokre"
    ok = fieldplan.candidates(aid, rci)
    assert not (ok & (road > 0)).any() and not (ok & forest).any()
    g = fieldplan.gpx(p, "Dolina")
    assert g.count("<wpt") == len(pts) and "P01" in g


def test_plan_without_map_raises(monkeypatch):
    import pytest
    m = area.create("X", "POLYGON((23.80 52.70,23.86 52.70,23.86 52.74,23.80 52.74,23.80 52.70))")
    with pytest.raises(ValueError):
        fieldplan.plan(m["id"])
