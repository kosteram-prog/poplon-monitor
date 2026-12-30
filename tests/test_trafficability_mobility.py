"""Nośność RCI i statusy kategorii pojazdów (trafficability/mobility.py)."""
from datetime import date, timedelta

import numpy as np
import pytest

from trafficability import mobility as m


@pytest.mark.parametrize("sand,clay,om,cls", [
    (92, 3, 1, "SP"), (75, 5, 2, "SM"), (60, 18, 2, "SC"), (65, 10, 2, "SM-SC"),
    (20, 45, 3, "CH"), (30, 25, 2, "CL"), (40, 12, 2, "CL-ML"), (30, 5, 2, "ML"), (40, 10, 12, "CL-ML"), (20, 5, 40, "OH"),
])
def test_uscs_from_texture(sand, clay, om, cls):
    assert m.uscs_from_texture(sand, clay, om) == cls


def test_rci_matches_mason_baylot_equation():
    p = {"uscs": "CL", "bd": 1.5}
    assert float(m.rci(0.30, p)) == pytest.approx(np.exp(15.506 - 3.530 * np.log(20.0)), rel=1e-6)


@pytest.mark.parametrize("soil", [(40, 20, 2), (75, 5, 2), (20, 45, 3), (30, 5, 40)])
def test_wetter_soil_is_weaker(soil):
    p = m.soil_props(*soil)
    r = m.rci(m.theta_from_rwc(np.array([0.3, 0.7, 1.0, 1.05, 1.1]), p), p)
    assert np.all(np.diff(r) <= 1e-9) and r[-1] < r[0]
    assert float(m.rci(m.theta_from_rwc(1.0, p, saturated=True), p)) == pytest.approx(r[-1], rel=1e-6)


def test_vci_interpolates_between_1_and_50_passes():
    assert m.vci("terenowy", 1) == 30 and m.vci("terenowy", 50) == 65 and m.vci("terenowy", 500) == 65
    assert 30 < m.vci("terenowy", 5) < m.vci("terenowy", 20) < 65


def test_classify_thresholds_margin_and_slippery():
    r = np.array([100.0, 55.0, 45.0, np.nan])
    assert m.classify(r, "osobowy").tolist() == [0, 1, 2, -1]
    assert m.classify(np.array([100.0]), "osobowy", rain_today_mm=15).tolist() == [1]
    assert m.classify(np.array([100.0]), "osobowy", rain_today_mm=15, fine_soil=False).tolist() == [0]
    assert m.classify(np.array([100.0]), "terenowy", rain_today_mm=15).tolist() == [0]


def test_category_ordering_on_saturated_loam():
    p = m.soil_props(40, 20, 2)
    r = m.rci(m.theta_from_rwc(1.1, p), p)
    st = {k: int(m.classify(r, k)) for k in m.CATEGORIES}
    assert st["osobowy"] == 2 and st["gasienicowy_lekki"] == 0
    assert st["osobowy"] >= st["terenowy"] >= st["gasienicowy_lekki"]


def test_assess_series_dry_vs_wet():
    soil = {"sand_pct": 40.0, "clay_pct": 20.0, "om_pct": 2.0}
    d0 = date(2026, 6, 1)
    dry = [{"date": d0 + timedelta(days=i), "precip_mm": 0.0, "et0_mm": 4.0, "tmax_c": 25.0} for i in range(120)]
    wet = [{"date": d0 + timedelta(days=i), "precip_mm": 25.0, "et0_mm": 0.5, "tmax_c": 8.0} for i in range(120)]
    a = m.assess_series(soil, dry, "osobowy", first_day=d0 + timedelta(days=100))
    b = m.assess_series(soil, wet, "osobowy", first_day=d0 + timedelta(days=100))
    assert len(a) == 20 and a[-1]["status"] == "GO" and b[-1]["status"] == "NO-GO"
    assert b[-1]["rci"] < a[-1]["rci"] and "nosnosc_ponizej_VCI" in b[-1]["reasons"]
    with pytest.raises(ValueError):
        m.assess_series(soil, dry, "L3")


def test_more_organic_matter_never_makes_wet_soil_stronger():
    for rwc in (0.9, 1.0, 1.05, 1.1):
        r = [float(m.rci(m.theta_from_rwc(rwc, p), p)) for p in (m.soil_props(68, 9, o) for o in (1, 4, 8, 12, 19))]
        assert all(a >= b - 1e-9 for a, b in zip(r, r[1:])), (rwc, r)


def test_ksat_ordering():
    from trafficability import hydraulics as h
    ks = [float(h.ksat_mm_h(s, c, 2)) for s, c in ((90, 3), (65, 10), (40, 20), (20, 40))]
    assert all(a > b for a, b in zip(ks, ks[1:])) and 50 < ks[0] < 300 and 1 < ks[-1] < 20


def test_excess_water_after_storm_drains_faster_in_sand():
    from trafficability import bucket
    d0 = date(2026, 10, 1)
    rain = {60: 40.0}
    w = [{"date": d0 + timedelta(days=i), "precip_mm": rain.get(i, 1.0), "et0_mm": 0.5, "tmax_c": 10.0} for i in range(70)]
    sand, clay, om = np.array([88.0, 35.0]), np.array([3.0, 25.0]), np.array([1.5, 2.0])
    b = bucket.run(sand, clay, om, w)
    x = m.excess_water(b, w, sand, clay, om)
    assert x[59].max() < 0.05 and x[60, 1] > 0.2                       # po ulewie glina ma nadmiar
    assert x[60, 0] < x[60, 1] and x[63, 1] < x[60, 1]                  # piasek odprowadza szybciej, glina z czasem
    wr = m.wet_rwc(b, w, sand, clay, om)
    assert np.all(wr <= 1.1 + 1e-9) and wr[60, 1] > 1.0
    # zwykły 12-milimetrowy deszcz nie robi z gliny bagna
    w2 = [dict(r, precip_mm=12.0 if i == 60 else 1.0) for i, r in enumerate(w)]
    b2 = bucket.run(sand, clay, om, w2)
    x2 = m.excess_water(b2, w2, sand, clay, om)
    assert x2[60, 1] < 0.6 and x2[60, 0] < x2[60, 1]
