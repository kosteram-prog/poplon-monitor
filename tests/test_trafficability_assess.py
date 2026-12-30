"""Testy trafficability/assess.py i sources.py (adaptery do soil_water i weather poplon-monitor)."""
from datetime import date, timedelta

import pytest

from trafficability import assess
from trafficability import params as prm

LOAM = dict(sand_pct=40.0, clay_pct=20.0, om_pct=2.0)
RANK = {"GO": 0, "CAUTION": 1, "NO-GO": 2}


def weather(precip, start=date(2016, 9, 1), et0=1.5, tmax=15.0):
    return [{"date": start + timedelta(days=i), "precip_mm": float(p), "et0_mm": et0, "tmax_c": tmax}
            for i, p in enumerate(precip)]


WET_THEN_DRY = [0.0] * 30 + [25.0] + [0.0] * 20


def series(vehicle, precip=WET_THEN_DRY, **kw):
    return assess.assess_series(LOAM, weather(precip, **kw), vehicle)


def test_machine_matches_status_engine_and_carries_stress_info():
    days = series({"kind": "machine", "machine_id": "M2"})
    assert len(days) == len(WET_THEN_DRY)
    rain_day = days[30]
    assert rain_day["status"] == "NO-GO" and rain_day["load_class"] == "L2"
    assert rain_day["stress"]["assessed"] is True                                 # informacja, status bez zmian
    assert any(c == "default_tyre_pressure" for c, _ in rain_day["reasons"])
    assert days[-1]["status"] == "GO"                                             # 20 dni suszy później


def test_tyre_pressure_given_removes_the_default_note():
    d = series({"kind": "machine", "machine_id": "M2", "inflation_bar": 0.9})[-1]
    assert not any(c == "default_tyre_pressure" for c, _ in d["reasons"])
    assert d["stress"]["inflation_bar"] == 0.9


def test_heavier_than_reference_uses_the_physical_path_and_is_never_better_than_l5():
    heavy = series({"kind": "wheel", "axle_t": 16.0, "inflation_bar": 3.0})
    l5 = series({"kind": "wheel", "axle_t": 11.0, "inflation_bar": 3.0})
    for h, l in zip(heavy, l5):
        assert RANK[h["status"]] >= RANK[l["status"]]
    assert any(c == "above_reference_class" for c, _ in heavy[-1]["reasons"])
    assert not any(c == "above_reference_class" for c, _ in l5[-1]["reasons"])


def test_tracks_status_from_subsoil_class_plus_rain_rules():
    days = series({"kind": "track", "mass_t": 20.0, "track_length_m": 4.0, "track_width_m": 0.5})
    assert days[30]["status"] == "NO-GO"                                         # 25 mm dziś
    d = days[-1]
    exp = {"green": "GO", "yellow": "CAUTION", "red": "NO-GO"}[d["stress"]["subsoil"]]
    assert d["status"] == exp and d["reasons"][0][0] == "track_stress"


def test_frozen_ground_carries_tracks():
    d = series({"kind": "track", "mass_t": 20.0, "track_length_m": 4.0, "track_width_m": 0.5},
               precip=[0.0] * 10, tmax=-3.0)[-1]
    assert d["status"] == "GO" and any(c == "frozen_carries" for c, _ in d["reasons"])


def test_extra_passes_are_stricter_for_wheels_and_flagged_for_tracks():
    one = series({"kind": "machine", "machine_id": "M3", "passes": 1})
    four = series({"kind": "machine", "machine_id": "M3", "passes": 4})
    assert all(RANK[b["status"]] >= RANK[a["status"]] for a, b in zip(one, four))
    assert any(RANK[b["status"]] > RANK[a["status"]] for a, b in zip(one, four))
    t = series({"kind": "track", "mass_t": 20.0, "track_length_m": 4.0, "track_width_m": 0.5, "passes": 3})[-1]
    assert any(c == "extra_passes_not_modelled" for c, _ in t["reasons"])


def test_first_day_skips_the_spinup_and_unknown_vehicle_raises():
    w = weather(WET_THEN_DRY)
    days = assess.assess_series(LOAM, w, {"kind": "machine", "machine_id": "M1"}, first_day=w[40]["date"])
    assert days[0]["date"] == w[40]["date"].isoformat() and len(days) == len(w) - 40
    with pytest.raises(ValueError):
        assess.assess_series(LOAM, w, {"kind": "hovercraft"})


# ---------------------------------------------------------------- sources (poplon-monitor)
PROFILE = [{"top": 0, "bottom": 5, "sand": 30.0, "clay": 20.0, "om": 3.0, "coarse": 0.0},
           {"top": 5, "bottom": 15, "sand": 40.0, "clay": 20.0, "om": 2.0, "coarse": 0.0},
           {"top": 15, "bottom": 30, "sand": 50.0, "clay": 20.0, "om": 1.0, "coarse": 0.0},
           {"top": 30, "bottom": 60, "sand": 90.0, "clay": 5.0, "om": 0.5, "coarse": 0.0}]


def test_topsoil_is_the_thickness_weighted_0_30_cm_layer():
    pytest.importorskip("soil_water")
    from trafficability import sources
    s = sources.topsoil_from_profile(PROFILE)
    assert s["sand_pct"] == pytest.approx((30 * 5 + 40 * 10 + 50 * 15) / 30, abs=0.1)
    assert s["clay_pct"] == pytest.approx(20.0) and "SoilGrids" in s["source"]
    assert sources.topsoil_from_profile([]) is None


def test_assess_point_with_mocked_soilgrids_and_weather(monkeypatch):
    soil_water = pytest.importorskip("soil_water")
    weather_mod = pytest.importorskip("weather")
    from trafficability import sources
    calls = {}

    def fake_series(geom, t_start, t_end):
        calls["start"], calls["end"] = t_start, t_end
        n = (t_end - t_start).days + 1
        return [{"date": t_start + timedelta(days=i), "precip_mm": 0.0, "et0_mm": 2.0, "tmax_c": 18.0}
                for i in range(n)]

    monkeypatch.setattr(soil_water, "fetch_soilgrids", lambda lat, lon, **kw: PROFILE)
    monkeypatch.setattr(weather_mod, "fetch_weather_series", fake_series)
    first, last = date(2024, 4, 10), date(2024, 4, 12)
    r = sources.assess_point(52.0, 17.0, {"kind": "machine", "machine_id": "M5"}, first, last)
    assert calls["start"] == first - timedelta(days=prm.BUCKET["spinup_days"].value) and calls["end"] == last
    assert [d["date"] for d in r["days"]] == ["2024-04-10", "2024-04-11", "2024-04-12"]
    assert all(d["status"] in RANK for d in r["days"]) and not any(d["is_forecast"] for d in r["days"])
    assert len(r["sources"]) == 2


def test_weather_gap_keeps_the_last_continuous_run_or_raises(monkeypatch):
    pytest.importorskip("weather")
    from trafficability import sources
    rows = [{"date": date(2024, 1, 1) + timedelta(days=i), "precip_mm": 0.0, "et0_mm": 1.0, "tmax_c": 5.0}
            for i in range(10)]
    rows[3]["et0_mm"] = None
    kept = sources._complete(rows)
    assert kept[0]["date"] == date(2024, 1, 5) and len(kept) == 6
