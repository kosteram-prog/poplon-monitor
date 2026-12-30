"""Dodatkowe orbity Sentinel-1 (trafficability/orbits.py)."""
import json
from datetime import date, datetime

import numpy as np

from trafficability import orbits


def test_blend_single_scene_equals_decay_times_anomaly():
    a = np.array([0.2, -0.1])
    assert np.allclose(orbits.blend([(0.6, a)]), 0.6 * a)
    assert orbits.blend([]) == 0.0


def test_blend_weights_fresher_scene_more():
    old, new = np.array([0.3]), np.array([-0.3])
    out = orbits.blend([(0.2, old), (0.9, new)])
    assert out[0] < 0


def test_choose_takes_only_full_cover_same_direction(tmp_path, monkeypatch):
    from trafficability import area
    d = tmp_path / "ob"
    d.mkdir()
    monkeypatch.setattr(area, "_dir", lambda a: str(d))
    monkeypatch.setattr(area, "load", lambda a: {"bbox": [0, 0, 100, 100], "epsg": 32634})
    t = datetime(2026, 5, 1, 16)
    cat = ([{"datetime": t, "relative_orbit": 131, "orbit_state": "ascending"}] * 3
           + [{"datetime": t, "relative_orbit": 29, "orbit_state": "ascending"}] * 40
           + [{"datetime": t, "relative_orbit": 80, "orbit_state": "ascending"}] * 40
           + [{"datetime": t, "relative_orbit": 51, "orbit_state": "descending"}] * 200)
    cat[0:0] = [{"datetime": t, "relative_orbit": 131, "orbit_state": "ascending"}] * 300   # główna: najwięcej

    def fetch(bbox, epsg, when, state, token):
        cover = 1.0 if fetch.orb == 29 else 0.5
        return np.zeros((5, 5)), np.zeros((5, 5)), np.arange(25).reshape(5, 5) < 25 * cover
    calls = []

    def fake_fetch(m, s, token, f=None):
        fetch.orb = s["relative_orbit"]
        calls.append(s["relative_orbit"])
        return fetch(None, None, None, None, None)
    monkeypatch.setattr(orbits, "_fetch", fake_fetch)
    cfg = orbits.choose("x", "tok", cat)
    assert cfg["glowna"] == 131 and cfg["dodatkowe"] == [29]
    assert 51 not in calls                       # orbity zstępujące nie są sprawdzane
    assert json.load(open(d / "orbity.json"))["dodatkowe"] == [29]
