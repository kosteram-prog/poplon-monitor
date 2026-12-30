"""Testy trafficability/hydraulics.py i bucket.py — przeniesione z FieldGo (tests/test_soil.py), bez pandas."""
import math
from datetime import date, timedelta

import numpy as np
import pytest

from trafficability import bucket, hydraulics
from trafficability import params as prm

LOAM = dict(sand_pct=40.0, clay_pct=20.0, om_pct=2.5)


def weather(precip, et0=None, start="2016-01-01", tmax=15.0):
    d0 = date.fromisoformat(start)
    et0 = [1.0] * len(precip) if et0 is None else et0
    return [{"date": d0 + timedelta(days=i), "precip_mm": float(p), "et0_mm": float(e), "tmax_c": tmax}
            for i, (p, e) in enumerate(zip(precip, et0))]


def run(precip, et0=None, start="2016-01-01", soil=LOAM, **kw):
    return bucket.run(soil["sand_pct"], soil["clay_pct"], soil["om_pct"], weather(precip, et0, start), **kw)


# ---------------------------------------------------------------- Saxton & Rawls
def test_fc_above_wp_for_all_textures():
    s, c = np.meshgrid(np.arange(5, 91, 5), np.arange(5, 61, 5))
    mask = (s + c) <= 100
    wp, fc = hydraulics.saxton_rawls(s[mask], c[mask], 2.0)
    assert (fc > wp).all()


def test_saxton_rawls_reference_values():
    wp, fc = hydraulics.saxton_rawls(15.0, 54.8, 2.5)
    assert wp == pytest.approx(0.3207, abs=0.002) and fc == pytest.approx(0.4373, abs=0.002)
    wp, fc = hydraulics.saxton_rawls(77.6, 8.0, 1.5)
    assert wp == pytest.approx(0.0593, abs=0.002) and fc == pytest.approx(0.1267, abs=0.002)


def test_same_coefficients_as_poplon_soil_water_at_33_kpa():
    soil_water = pytest.importorskip("soil_water")
    for s, c, om in [(15.0, 54.8, 2.5), (77.6, 8.0, 1.5), (40.0, 20.0, 2.0)]:
        fc33, wp = soil_water.saxton_rawls(s, c, om)
        wp2, t33 = hydraulics.saxton_rawls(s, c, om)
        assert float(wp2) == pytest.approx(wp) and float(t33) == pytest.approx(fc33)


def test_bucket_field_capacity_is_european_minus_10_kpa():
    assert prm.SAXTON_RAWLS["fc_kpa"].value == 10


@pytest.mark.parametrize("sand, clay, om", [(15.0, 54.8, 2.5), (77.6, 8.0, 1.5), (40.0, 20.0, 2.0), (90.0, 3.0, 1.0)])
def test_field_capacity_extends_the_saxton_rawls_power_law(sand, clay, om):
    wp, t33 = (float(x) for x in hydraulics.saxton_rawls(sand, clay, om))
    b = math.log(1500 / 33) / math.log(t33 / wp)
    expected = t33 * (33 / 10) ** (1 / b)
    fc10 = float(hydraulics.field_capacity(sand, clay, om, kpa=10))
    assert fc10 == pytest.approx(min(expected, float(hydraulics.saturation(sand, clay, om))))
    assert t33 < fc10 < float(hydraulics.saturation(sand, clay, om))


def test_layer_mm_and_missing_texture_is_nan():
    h = hydraulics.layer(15.0, 54.8, 2.5)
    assert float(h["wp_mm"]) == pytest.approx(0.3207 * 300, abs=0.7)
    assert float(h["taw_mm"]) == pytest.approx(float(h["fc_mm"] - h["wp_mm"]))
    assert np.isnan(hydraulics.layer(np.nan, 20.0, 2.0)["fc_mm"])


# ---------------------------------------------------------------- bilans
def test_contract_shapes():
    b = run([0] * 5)
    assert b["RWC"].shape == (5, 1) and len(b["dates"]) == 5 and b["origin"] == "modelled"


def test_rain_brings_loam_to_field_capacity_and_above():
    b = run([0, 0, 0, 0, 0, 20, 0, 0, 0])
    assert b["RWC_eff"][5, 0] >= 1.0 and b["RWC_eff"][6, 0] >= 1.0
    assert np.nanmax(b["RWC"]) <= 1.0 + 1e-9


def test_drying_is_monotonic_after_wet_spell():
    p = [25] + [0] * 11
    b = run(p, et0=[3.0] * len(p))
    dry = b["RWC_eff"][2:, 0]
    assert (np.diff(dry) < 0).all() and b["RWC"][-1, 0] < b["RWC"][0, 0]


def test_water_stays_between_wp_and_fc_and_saturation_flag():
    p = [0] * 3 + [12, 0, 40, 0] + [0] * 60
    b = run(p, et0=[4.0] * len(p))
    assert (b["W_mm"][:, 0] >= b["wp_mm"][0] - 1e-9).all() and (b["W_mm"][:, 0] <= b["fc_mm"][0] + 1e-9).all()
    assert b["saturated"][:, 0].any() and (b["rain_today_mm"][b["saturated"][:, 0]] >= 10).all()


def test_rain_windows():
    b = run([1, 2, 3, 4, 5])
    assert b["rain_today_mm"].tolist() == [1, 2, 3, 4, 5]
    assert b["rain_prev24h_mm"].tolist() == [0, 1, 2, 3, 4]
    assert b["rain_prev48h_mm"].tolist() == [1, 3, 5, 7, 9]


def test_many_points_at_once_heavier_soil_holds_more_water():
    b = bucket.run([90.0, 10.0], [5.0, 50.0], [1.0, 3.0], weather([0] * 40, et0=[3.0] * 40))
    assert b["RWC"].shape == (40, 2) and b["RWC"][-1, 0] < b["RWC"][-1, 1]


def test_missing_or_gappy_weather_raises():
    w = weather([0, 1, 2])
    with pytest.raises(ValueError):
        bucket.run(40, 20, 2, [w[0], w[2]])
    w[1]["precip_mm"] = None
    with pytest.raises(ValueError):
        bucket.run(40, 20, 2, w)


def test_point_without_texture_gives_nan_not_zero():
    b = bucket.run([np.nan, 40.0], [np.nan, 20.0], [np.nan, 2.5], weather([0, 5, 0]))
    assert np.isnan(b["RWC_eff"][:, 0]).all() and np.isfinite(b["RWC"][:, 1]).all()


def test_initial_rwc_sets_the_start_and_is_forgotten_after_spinup():
    dry_start = run([0] * 3, initial_rwc=0.3)
    assert dry_start["RWC"][0, 0] < 0.4
    p = [2.0] * 120
    a, b = run(p, et0=[2.5] * 120), run(p, et0=[2.5] * 120, initial_rwc=0.2)
    assert abs(a["RWC"][-1, 0] - b["RWC"][-1, 0]) < 0.01                       # rozbieg zapomina stan startowy
    assert prm.BUCKET["spinup_days"].value >= 60


def test_fao56_equals_beta_outside_bare_soil_months_and_dries_slower_in_winter():
    a, b = run([0] * 30, start="2016-06-01"), run([0] * 30, start="2016-06-01", evaporation="fao56")
    assert np.allclose(a["W_mm"], b["W_mm"])
    a, b = run([0] * 60), run([0] * 60, evaporation="fao56")
    assert b["W_mm"][-1, 0] > a["W_mm"][-1, 0]
    with pytest.raises(ValueError):
        run([0] * 5, evaporation="xyz")
