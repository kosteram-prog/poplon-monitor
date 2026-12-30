"""SoilGrids w siatce obszaru (trafficability/soilgrid.py) — bez sieci."""
import numpy as np

from trafficability import mobility, soilgrid


def test_depth_average_skips_missing_layers():
    a = np.array([[10.0, np.nan]]); b = np.array([[20.0, 30.0]]); c = np.array([[np.nan, np.nan]])
    out = soilgrid.depth_average([(5, a), (10, b), (15, c)])
    assert out[0, 0] == np.float32((10 * 5 + 20 * 10) / 15) and out[0, 1] == 30


def test_fetch_units_and_gap_fill():
    vals = {"sand": 600.0, "clay": 150.0, "soc": 500.0}      # g/kg, g/kg, dg/kg

    def reader(var, depth, bbox, epsg, shape):
        a = np.full(shape, vals[var], np.float32)
        a[0, 0] = np.nan
        return a
    g = soilgrid.fetch((0, 0, 100, 100), 32634, (3, 4), reader=reader)
    assert np.allclose(g["sand_pct"], 60) and np.allclose(g["clay_pct"], 15)
    assert np.allclose(g["om_pct"], 5 * 1.724) and np.isfinite(g["om_pct"]).all()


def test_vector_props_match_scalar():
    sand = np.array([[40, 75], [30, 20]], float); clay = np.array([[20, 5], [10, 5]], float)
    om = np.array([[2, 2], [30, 9]], float)
    p = mobility.soil_props(sand, clay, om)
    th = mobility.theta_from_rwc(np.full((2, 2), 1.05), p)
    r = mobility.rci(th, p)
    for i in range(2):
        for j in range(2):
            q = mobility.soil_props(sand[i, j], clay[i, j], om[i, j])
            assert r[i, j] == np.float64(mobility.rci(mobility.theta_from_rwc(1.05, q), q))
    st = mobility.classify(r, "osobowy", 1, 15.0, ~np.char.startswith(p["uscs"].astype(str), "S"))
    assert st.shape == (2, 2)
