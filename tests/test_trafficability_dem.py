"""Rzeźba terenu (trafficability/dem.py) i limity nachylenia — bez sieci."""
import io

import numpy as np
import pytest

from trafficability import dem, mobility


def test_slope_of_plane():
    y, x = np.mgrid[0:50, 0:50].astype(float)
    z = x * 5.0 * np.tan(np.radians(10))            # 10° w kierunku x, piksel 5 m
    assert np.allclose(dem.slope_deg(z, 5.0)[5:-5, 5:-5], 10.0, atol=1e-3)


def test_fill_and_twi_valley_wetter_than_ridge():
    y, x = np.mgrid[0:60, 0:60].astype(float)
    z = np.abs(x - 30) * 0.5 + (60 - y) * 0.05     # dolina wzdłuż x=30 opadająca na południe
    z[20, 30] -= 3.0                                 # zagłębienie
    zf = dem.fill_depressions(z)
    assert zf[20, 30] >= z[20, 30] + 2.5 and np.all(zf >= z - 1e-9)
    t = dem.twi(z, 20.0)
    assert t[50, 30] > t[50, 5] + 2 and t[55, 30] > t[10, 30]


def test_fetch_2180_mosaic_and_missing_tiles(monkeypatch):
    monkeypatch.setattr(dem.time, "sleep", lambda s: None)
    import rasterio
    from rasterio.transform import from_origin
    calls = []

    def fake_get(params):
        calls.append(params["BBOX"])
        n = params["WIDTH"]
        buf = io.BytesIO()
        with rasterio.open(buf, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32", crs="EPSG:2180",
                           transform=from_origin(0, 0, 5, 5)) as ds:
            ds.write(np.full((1, n, n), float(len(calls)), np.float32))
        class R: status_code = 200; content = buf.getvalue()
        return R()
    z, b = dem.fetch_2180((23.80, 52.70, 23.83, 52.72), get=fake_get)
    assert z.shape == ((b[3] - b[1]) / 5, (b[2] - b[0]) / 5) and np.isfinite(z).all() and len(calls) >= 4
    with pytest.raises(RuntimeError):
        dem.fetch_2180((23.80, 52.70, 23.81, 52.71), get=lambda p: type("R", (), {"status_code": 503, "content": b""})())


def test_slope_status_and_grid():
    s = np.array([5.0, 7.0, 10.0, 20.0, np.nan])
    assert mobility.slope_status(s, "osobowy", False).tolist() == [0, 0, 0, 2, -1]
    assert mobility.slope_status(s, "osobowy", True).tolist() == [0, 1, 2, 2, -1]
    assert mobility.slope_status(s, "gasienicowy_ciezki", True).tolist() == [0, 0, 0, 1, -1]
    p = mobility.soil_props(40, 20, 2)
    r = np.array([200.0, 200.0, 40.0])
    st = mobility.status_grid(r, "terenowy", p, slope_deg=np.array([5.0, 35.0, 20.0]))
    assert st.tolist() == [0, 2, 2]                 # stok 35° NO-GO; 20° na mokrym (40 < 1,5 x 30) też
    assert mobility.status_grid(r, "terenowy", p).tolist()[:2] == [0, 0]


def test_hand_height_above_stream():
    z = np.tile(np.abs(np.arange(30) - 15).astype(float), (20, 1)) + 100
    drains = np.zeros_like(z, bool); drains[:, 15] = True
    h = dem.hand(z, drains)
    assert h[5, 15] == 0 and h[5, 25] == 10 and dem.hand(z, np.zeros_like(drains)).shape == z.shape
