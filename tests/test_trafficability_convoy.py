"""Kolumna pojazdów (wiele przejazdów) i szerokość korytarza w trasach — bez sieci."""
import numpy as np
import pytest

from trafficability import mobility, routing
from tests.test_trafficability_area import tmp_dir  # noqa: F401  (fixture autouse)
from tests.test_trafficability_fieldwork import _setup
from tests.test_trafficability_risk import _ll, _roads


def test_corridor_narrows_offroad_only():
    cost = np.full((9, 12), 1.0)
    cost[0, :] = -1; cost[8, :] = -1
    cost[2:7, 5] = -1                                   # przeszkoda w środku
    road = np.zeros(cost.shape, np.uint8); road[4, :] = 2   # droga przecina przeszkodę
    cost[4, 5] = 1.0
    out = routing.corridor(cost, road, 40.0)
    assert out[1, 3] < 0 and out[1, 5] < 0               # przy krawędzi nieprzejezdnego: za wąsko
    assert out[4, 3] > 0 and out[4, 5] > 0               # droga zostaje (obiekt liniowy)
    assert out[3, 4] < 0 and out[3, 2] > 0               # przy przeszkodzie zwężone, dalej wolne
    du = np.zeros(cost.shape, bool); du[1, :] = True
    assert routing.corridor(cost, road, 40.0, du)[1, 3] > 0  # dukt jak droga
    assert (routing.corridor(cost, road, None) == cost).all() and (routing.corridor(cost, road, 20.0) == cost).all()
    assert (routing.corridor(cost, road, 100.0) <= routing.corridor(cost, road, 40.0)).all()


def test_vci_grows_with_passes():
    assert mobility.vci("terenowy", 1) == 30 and 30 < mobility.vci("terenowy", 10) < 65 and mobility.vci("terenowy", 50) == 65


def test_plan_with_convoy_and_corridor(monkeypatch):
    aid, scene, pts, _ = _setup(monkeypatch)
    h, w = _roads(aid)
    day = scene.isoformat()
    a, b = _ll(aid, h // 2, 3), _ll(aid, h // 2, w - 4)
    one = routing.plan(aid, a, b, "terenowy", day)
    many = routing.plan(aid, a, b, "terenowy", day, passes=20, width_m=40)
    assert one["przejazdy"] == 1 and many["przejazdy"] == 20 and many["vci"] > one["vci"] and many["szerokosc_m"] == 40
    if one["trasa"]["znaleziona"] and many["trasa"]["znaleziona"]:
        assert many["trasa"]["szansa_przejazdu"] <= one["trasa"]["szansa_przejazdu"] + 1e-9
    assert routing.plan(aid, a, b, "terenowy", day, passes=999)["przejazdy"] == routing.MAX_PASSES
    with pytest.raises(ValueError):
        routing.plan(aid, a, b, "terenowy", day, width_m=500)


def test_api_convoy_params(monkeypatch):
    from fastapi.testclient import TestClient
    import app as appmod
    aid, scene, pts, _ = _setup(monkeypatch)
    h, w = _roads(aid)
    body = {"start": _ll(aid, h // 2, 3), "cel": _ll(aid, h // 2, w - 4), "pojazd": "terenowy", "dzien": scene.isoformat()}
    c = TestClient(appmod.app)
    r = c.post(f"/api/teren/obszary/{aid}/trasa", json={**body, "przejazdy": 10, "szerokosc_m": 60})
    assert r.status_code == 200 and r.json()["przejazdy"] == 10 and r.json()["szerokosc_m"] == 60
    assert c.post(f"/api/teren/obszary/{aid}/trasa", json={**body, "przejazdy": 0}).status_code == 422
