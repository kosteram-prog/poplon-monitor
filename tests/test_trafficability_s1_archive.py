"""Testy trafficability/s1_archive.py (funkcje bez sieci; Katalog i Open-Meteo podstawione)."""
from datetime import datetime, timezone

import numpy as np
import pytest

from trafficability import s1_archive as s1


def test_tile_bbox_is_square_on_the_pixel_grid_in_utm_34n():
    bbox, epsg, wgs = s1.tile_bbox(52.735, 23.845, 10000)
    assert epsg == 32634
    assert bbox[2] - bbox[0] == 10000 and bbox[3] - bbox[1] == 10000
    assert bbox[0] % s1.RES_M == 0 and bbox[1] % s1.RES_M == 0
    assert wgs[0] < 23.845 < wgs[2] and wgs[1] < 52.735 < wgs[3]


def test_decode_roundtrip_and_zero_is_nodata():
    db = np.array([-25.0, -12.345, 0.0])
    enc = np.round((db + s1.DB_OFFSET) * s1.DB_SCALE).astype(np.uint16)
    out = s1.decode(np.append(enc, 0))
    assert np.allclose(out[:3], db, atol=1e-3) and np.isnan(out[3])


def _stack():
    rng = np.random.default_rng(1)
    n = 40
    field = -14 + 6 * rng.random((n, 1, 1)) + 0.1 * rng.standard_normal((n, 1, 1))   # łąka: zakres 6 dB
    forest = -9 + 1.0 * rng.random((n, 1, 1))                                         # las: zakres 1 dB
    return np.concatenate([field, forest], axis=2).astype(np.float32), n


def test_references_and_moisture_index_hide_pixels_where_radar_sees_no_change():
    st, n = _stack()
    refs = s1.references(st, np.ones(n, bool))
    assert refs["sensitivity_db"][0, 0] > s1.SENSITIVITY_MIN_DB > refs["sensitivity_db"][0, 1]
    m = s1.moisture_index(np.array([[-8.5, -8.5]], np.float32), refs)
    assert 0.0 <= m[0, 0] <= 1.0 and np.isnan(m[0, 1])
    lo = s1.moisture_index(refs["dry_db"] - 3, refs)
    hi = s1.moisture_index(refs["wet_db"] + 3, refs)
    assert lo[0, 0] == 0.0 and hi[0, 0] == 1.0


def test_unusable_scenes_are_left_out_and_too_few_scenes_give_nan():
    st, n = _stack()
    usable = np.ones(n, bool)
    st[0, 0, 0] = -40.0                                   # zamarznięta scena, skrajnie sucha
    usable[0] = False
    refs = s1.references(st, usable)
    assert refs["dry_db"][0, 0] > -20
    few = s1.references(st[:5], np.ones(5, bool))
    assert np.isnan(few["dry_db"]).all()


def test_open_water_needs_both_polarisations_dark():
    vv = np.array([-20.0, -20.0, -10.0])
    vh = np.array([-26.0, -20.0, -26.0])
    assert s1.open_water(vv, vh).tolist() == [True, False, False]


def test_catalog_merges_frames_of_one_pass_and_keeps_dual_pol_only(monkeypatch):
    def feat(t, orbit=131, pol="DV", plat="sentinel-1a"):
        return {"properties": {"datetime": t, "sat:relative_orbit": orbit, "sat:orbit_state": "ascending",
                               "platform": plat, "s1:polarization": pol}}
    page = {"features": [feat("2024-04-01T16:10:05Z"), feat("2024-04-01T16:10:30Z"),
                         feat("2024-04-07T16:10:05Z", plat="sentinel-1c"),
                         feat("2024-04-02T04:30:00Z", orbit=80), feat("2024-04-03T16:10:00Z", pol="SH")],
            "context": {}}

    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return page

    monkeypatch.setattr(s1.requests, "post", lambda *a, **k: R())
    sc = s1.catalog([0, 0, 1, 1], "2024-04-01", "2024-04-30", "tok")
    assert len(sc) == 3
    assert sc[0]["datetime"] == datetime(2024, 4, 1, 16, 10, 5, tzinfo=timezone.utc)
    assert s1.pick_orbit(sc) == 131


def test_scene_flags_exclude_frost_and_snow():
    times = [datetime(2024, 1, 10, 16, 10), datetime(2024, 4, 10, 16, 10), datetime(2024, 2, 1, 16, 10)]
    hours = ["2024-01-10T16:00", "2024-04-10T16:00", "2024-02-01T16:00"]

    def fake(kind, params, ttl):
        return {"hourly": {"time": hours, "temperature_2m": [-3.0, 12.0, 2.0], "snow_depth": [0.1, 0.0, 0.2]}}
    f = s1.scene_flags(52.7, 23.8, times, om_get=fake)
    assert [x["usable"] for x in f] == [False, True, False]


def test_box_mean_and_otsu_forest_mask():
    a = np.full((20, 20), -20.0, np.float32)
    a[:, 10:] = -12.0
    a[3, 3] = np.nan
    m = s1.box_mean(a, 1)
    assert m.shape == a.shape and np.isfinite(m[3, 3]) and m[5, 2] == pytest.approx(-20.0)
    mask, thr = s1.forest_mask_from_vh(a, smooth_px=0)
    assert -20 < thr < -12 and mask[:, 12:].all() and not mask[:, :8].any()


def test_forest_mask_ignores_water_and_permanent_water():
    n = 60
    vh = np.full((n, n), -20.0); vh[:, :20] = -14.0; vh[:, 40:] = -30.0       # las | łąka | staw
    vv = np.full((5, n, n), -10.0); vv[:, :, 40:] = -22.0
    vhs = np.full((5, n, n), -20.0); vhs[:, :, 40:] = -28.0
    water = s1.permanent_water(vv, vhs)
    assert water[:, 45:].all() and not water[:, :35].any()
    f_bad, _ = s1.forest_mask_from_vh(vh, smooth_px=0)
    f_ok, _ = s1.forest_mask_from_vh(vh, smooth_px=0, exclude=water)
    assert f_bad[:, 25].all()                       # bez wykluczenia łąka trafia do "lasu" (próg między wodą a lądem)
    assert f_ok[:, 5].all() and not f_ok[:, 25].any() and not f_ok[:, 50].any()


def test_scene_flags_frozen_soil():
    times = [datetime(2024, 12, 10, 16, 10), datetime(2024, 12, 22, 16, 10)]
    hours = ["2024-12-10T16:00", "2024-12-22T16:00"]

    def fake(kind, params, ttl):
        assert "soil_temperature_0_to_7cm" in params["hourly"]
        return {"hourly": {"time": hours, "temperature_2m": [2.0, 3.0], "snow_depth": [0.0, 0.0],
                           "soil_temperature_0_to_7cm": [0.2, 3.5]}}
    f = s1.scene_flags(52.7, 23.8, times, om_get=fake)
    assert [x["usable"] for x in f] == [False, True] and f[0]["soil_temp_c"] == 0.2
