"""Monitor barier wodnych (trafficability/barriers.py) — bez sieci."""
import json
import os
from datetime import date, timedelta

import numpy as np
import pytest

from trafficability import area, barriers, daily
from tests.test_trafficability_area import tmp_dir  # noqa: F401  (fixture autouse)
from tests.test_trafficability_fieldwork import _setup


def _wet_patch(aid, size=10):
    d = area._dir(aid)
    forest = np.load(os.path.join(d, "forest.npy"))
    bw = np.zeros(forest.shape, np.float32)
    ok = ~forest
    h, w = ok.shape
    for r in range(0, h - size):
        for c in range(0, w - size):
            if ok[r:r + size, c:c + size].all():
                bw[r:r + size, c:c + size] = 0.9
                np.save(os.path.join(d, "tlo_w.npy"), bw)
                return r, c
    raise AssertionError("brak terenu otwartego")


def test_bei_counts_nogo_share():
    lab = np.array([[1, 1, 2, 0], [1, 1, 2, 0]])
    st = np.array([[2, 2, 0, 2], [0, -1, 2, 2]])
    b = barriers.bei(st, lab, 3)
    assert b[0] == pytest.approx(2 / 3) and b[1] == pytest.approx(0.5) and np.isnan(b[2])


def test_objects_history_report_alerts(monkeypatch):
    aid, scene, pts, _ = _setup(monkeypatch)
    r0, c0 = _wet_patch(aid)
    monkeypatch.setattr(area, "inside_mask", lambda m, s: np.ones(s, bool))
    lab, info = barriers.objects(aid)
    assert len(info) >= 1 and info[0]["nr"] == 1 and lab[r0 + 5, c0 + 5] == 1
    assert info[0]["ha"] >= barriers.OBJ_MIN_HA
    lab2, _ = barriers.objects(aid)                                   # z pliku
    assert (lab2 == lab).all()
    # historia: dwa lata, ten sam miesiąc co dziś; obiekt typowo nieprzejezdny
    m0 = date.fromisoformat(daily.load_meta(aid)["days"][0]["date"]).month
    n = len(info)
    sc = [{"data": f"{y}-{m0:02d}-{d_:02d}", "bei": [0.95] * n, "woda": [0.0] * n} for y in (2023, 2024, 2025) for d_ in (3, 15)]
    sc += [{"data": f"{y}-04-10", "bei": [v] * n, "woda": [0.0] * n} for y, v in ((2023, 0.9), (2023, 0.9), (2024, 0.7), (2024, 0.7),
                                                                                     (2025, 0.5), (2025, 0.5), (2026, 0.3), (2026, 0.3))]
    hist = {"tag": barriers._tag(aid), "sceny": sc}
    monkeypatch.setattr(daily, "status_day", lambda a, d, c: np.zeros(lab.shape, np.int8))   # dziś wszystko GO
    rep = barriers.report(aid, "osobowy", hist)
    o = rep["obiekty"][0]
    typy = {a["typ"] for a in o["alerty"]}
    assert o["bei_dzis"] == 0.0 and o["typowo_mies"] == 0.95 and {"luka", "slabsza", "wysychanie"} <= typy
    assert o["wiosna_lata"] == {"2023": 0.9, "2024": 0.7, "2025": 0.5, "2026": 0.3} or o["wiosna_lata"] == {2023: 0.9, 2024: 0.7, 2025: 0.5, 2026: 0.3}
    assert len(o["prognoza"]) == len(daily.load_meta(aid)["days"])
    g = barriers.geojson(aid, "osobowy", hist)
    assert g["features"] and g["features"][0]["properties"]["nr"] == 1 and g["historia"] is True
    # alerty nowe tylko raz
    monkeypatch.setattr(barriers, "history", lambda a, c=barriers.REF_VEHICLE: hist)
    first = barriers.alerts_new(aid, "osobowy")
    assert any(x["typ"] == "bariera_luka" for x in first) and barriers.alerts_new(aid, "osobowy") == []


def test_zmarzlina_alert(monkeypatch):
    aid, scene, pts, _ = _setup(monkeypatch)
    _wet_patch(aid)
    monkeypatch.setattr(area, "inside_mask", lambda m, s: np.ones(s, bool))
    meta = daily.load_meta(aid)
    meta["days"][1]["frost"] = "zmarzlina"; meta["days"][1]["zmarzlina_cm"] = 30.0
    monkeypatch.setattr(daily, "load_meta", lambda a: meta)
    lab, _ = barriers.objects(aid)
    monkeypatch.setattr(daily, "status_day", lambda a, d, c: np.full(lab.shape, 2, np.int8))
    o = barriers.report(aid, "gasienicowy_ciezki")["obiekty"][0]
    assert any(a["typ"] == "zmarzlina" for a in o["alerty"]) and o["bei_dzis"] == 1.0 and o["prognoza"][1]["zmarzlina"]
    assert not any(a["typ"] == "luka" for a in o["alerty"])


def test_api_barriers(monkeypatch):
    from fastapi.testclient import TestClient
    import app as appmod
    aid, scene, pts, _ = _setup(monkeypatch)
    _wet_patch(aid)
    calls = []
    monkeypatch.setattr(barriers, "history", lambda a, c=barriers.REF_VEHICLE: calls.append(c))
    c = TestClient(appmod.app)
    j = c.get(f"/api/teren/obszary/{aid}/bariery.geojson?pojazd=terenowy").json()
    assert "features" in j and j["pojazd"] == "terenowy" and j["historia"] is False
    import time
    for _ in range(50):
        if calls:
            break
        time.sleep(0.02)
    assert calls == ["terenowy"]
    assert c.get(f"/api/teren/obszary/{aid}/bariery.geojson?pojazd=czolg").status_code == 422
