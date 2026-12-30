"""Testy trafficability/status.py — przypadki akceptacyjne z FieldGo (tests/test_status.py), bez pandas."""
import numpy as np
import pytest

from trafficability import status

RANK = {"GO": 0, "CAUTION": 1, "NO-GO": 2}
LOAM = dict(clay_pct=20.0, sand_pct=40.0)        # bez korekty na uziarnienie
DRY = dict(rain_today_mm=0.0, rain_prev24h_mm=0.0, tmax_c=12.0)


def day(rwc, cls="L2", passes=1, operation="transit", **kw):
    a = {**LOAM, **DRY, **kw}
    return status.classify_day(rwc, a["clay_pct"], a["sand_pct"], a["rain_today_mm"], a["rain_prev24h_mm"],
                               a["tmax_c"], cls, passes, operation, taw_mm=a.get("taw_mm"))


def codes(r):
    return [c for c, _ in r["reasons"]]


@pytest.mark.parametrize("cls", ["L1", "L2", "L3", "L4", "L5"])
def test_5_mm_rain_today_is_no_go_for_any_machine(cls):
    r = day(0.30, cls, rain_today_mm=5.0)
    assert r["status"] == "NO-GO" and "rain_today" in codes(r)


def test_heavier_class_is_never_less_strict():
    for rwc in np.arange(0.60, 1.25, 0.01):
        ranks = [RANK[day(rwc, c)["status"]] for c in ("L1", "L2", "L3", "L4", "L5")]
        assert ranks == sorted(ranks), (round(rwc, 2), ranks)


def test_wetter_soil_is_never_better():
    for cls in ("L1", "L2", "L3", "L4", "L5"):
        ranks = [RANK[day(rwc, cls)["status"]] for rwc in np.arange(0.60, 1.25, 0.01)]
        assert ranks == sorted(ranks)


@pytest.mark.parametrize("rwc,expected", [(0.95, "GO"), (0.96, "CAUTION"), (1.05, "CAUTION"), (1.06, "NO-GO")])
def test_l2_thresholds_on_loam(rwc, expected):
    assert day(rwc, "L2")["status"] == expected


def test_texture_adjustment():
    assert day(0.92, "L2", clay_pct=30.0, sand_pct=20.0)["status"] == "CAUTION"
    assert day(0.99, "L2", clay_pct=5.0, sand_pct=70.0)["status"] == "GO"


def test_clay_at_field_capacity_with_light_drill_is_caution():
    assert day(1.00, "L2", clay_pct=45.0, sand_pct=20.0)["status"] == "CAUTION"


def test_rain_previous_24h_caps_at_caution():
    assert day(0.50, "L2", rain_prev24h_mm=10.0)["status"] == "CAUTION"
    assert day(0.50, "L2", rain_prev24h_mm=9.9)["status"] == "GO"


def test_frozen_soil_carries_light_traffic_but_never_fertilising():
    assert day(1.20, "L2", tmax_c=-1.0)["status"] == "GO"
    assert day(1.20, "L5", tmax_c=-1.0)["status"] == "NO-GO"
    assert day(0.50, "L2", tmax_c=-1.0, operation="fertilising")["status"] == "NO-GO"


def test_each_extra_pass_tightens_thresholds_by_0_03():
    assert day(0.94, "L2", passes=1)["status"] == "GO"
    r = day(0.94, "L2", passes=2)
    assert r["status"] == "CAUTION" and "extra_passes" in codes(r)


def test_risk_score_range_and_order():
    r = [day(x, "L2")["risk"] for x in (0.5, 0.9, 1.0, 1.1)]
    assert all(0 <= v <= 100 for v in r) and r == sorted(r)
    assert day(0.30, "L2", rain_today_mm=8.0)["risk"] >= 65


@pytest.mark.parametrize("machine,load,expected", [("M2", 100, "L2"), ("M3", 100, "L3"), ("M5", 100, "L5"),
                                                   ("M1", 0, "L1")])
def test_axle_load_class(machine, load, expected):
    assert status.axle_load_class(machine, load)[0] == expected


@pytest.mark.parametrize("axle,cls", [(3.0, "L1"), (4.0, "L1"), (5.5, "L2"), (8.0, "L3"), (10.0, "L4"),
                                      (10.5, "L5"), (25.0, "L5")])
def test_load_class_for_axle(axle, cls):
    assert status.load_class_for_axle(axle) == cls


def test_heavy_traffic_needs_a_10_mm_soil_moisture_deficit():
    small = day(0.70, "L5", taw_mm=25.0)                     # SMD 7,5 mm
    big = day(0.70, "L5", taw_mm=50.0)                       # SMD 15 mm
    assert small["status"] == "CAUTION" and big["status"] == "GO"
    assert "smd_heavy_traffic" in codes(small)
    assert day(0.70, "L5")["status"] == "GO"                 # bez TAW reguła nie działa
    assert day(0.70, "L2", taw_mm=25.0)["status"] == "GO"    # lekki ruch: nie dotyczy


def test_vector_classify_matches_classify_day():
    rwc = np.array([0.80, 1.00, 1.08, np.nan])
    clay = np.array([45.0, 45.0, 8.0, 20.0])
    sand = np.array([20.0, 20.0, 75.0, 40.0])
    rain = np.array([0.0, 6.0, 0.0, 0.0])
    prev = np.array([0.0, 0.0, 12.0, 0.0])
    c = status.classify(rwc, clay, sand, rain, prev, np.full(4, 10.0), "L2")
    for i in range(3):
        exp = status.classify_day(rwc[i], clay[i], sand[i], rain[i], prev[i], 10.0, "L2")["status"]
        assert status.STATUSES[c["status"][i]] == exp
    assert c["status"][3] == -1                              # brak wilgotności: brak danych, nie zgadujemy
    assert status.classify_day(np.nan, 20.0, 40.0, 0.0, 0.0, 10.0, "L2")["status"] == "not available"


def test_missing_tmax_does_not_break_the_day():
    assert status.classify_day(0.9, 20.0, 40.0, 0.0, 0.0, None, "L2")["status"] == "GO"
