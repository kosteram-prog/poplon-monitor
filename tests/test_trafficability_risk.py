"""Zespół niepewności: szansa NO-GO i szansa przejazdu trasy (trafficability/risk.py) — bez sieci."""
import os

import numpy as np
import pytest

from trafficability import area, risk, routing
from tests.test_trafficability_area import tmp_dir  # noqa: F401  (fixture autouse)
from tests.test_trafficability_fieldwork import _setup


def test_sigmas_grow_with_lead_and_shrink_after_calibration():
    a = risk.sigmas({"scene": "2026-12-05"}, {"radar_waga": 1.0}, "2026-12-05")
    b = risk.sigmas({"scene": "2026-12-05"}, {"radar_waga": 0.0}, "2026-12-25")
    c = risk.sigmas({"scene": "2026-12-05", "mnoznik_rci": 1.3}, {"radar_waga": 1.0}, "2026-12-05")
    assert a["wspolny"] == risk.SIGMA_BIAS and a["lokalny"] == risk.SIGMA_LOCAL and a["dni_od_sceny"] == 0
    assert b["wspolny"] > a["wspolny"] and b["lokalny"] == risk.SIGMA_LOCAL_NO_RADAR and b["dni_od_sceny"] == 20
    assert c["wspolny"] == risk.SIGMA_BIAS_CALIBRATED and c["skalibrowane"]
    assert risk.sigmas({}, {}, "2026-12-05")["dni_od_sceny"] == 0


def test_factors_antithetic_and_spread():
    sig = {"wspolny": 0.3, "lokalny": 0.2}
    f = risk.factors((60, 70), sig, 20.0, n=40)
    lf = np.log(f)
    assert f.shape == (40, 60, 70) and abs(lf.mean()) < 1e-5            # pary antytetyczne
    assert np.std(lf.mean(axis=(1, 2))) == pytest.approx(0.3, rel=0.35)  # błąd wspólny
    assert np.allclose(lf[0], -lf[1], atol=1e-5)
    assert (risk.factors((60, 70), sig, 20.0, n=40) == f).all()          # powtarzalne


def test_quantile_and_p_nogo():
    st = np.zeros((10, 1, 3), np.int8)
    st[:2, 0, 0] = 2                     # 20% członków NO-GO
    st[:, 0, 1] = 1
    st[:, 0, 2] = -1
    p = risk.p_nogo(st)
    assert p[0, 0] == pytest.approx(0.2) and p[0, 1] == 0 and np.isnan(p[0, 2])
    assert risk.quantile_status(st, 0.5)[0].tolist() == [0, 1, -1]
    assert risk.quantile_status(st, 0.9)[0].tolist() == [2, 1, -1]      # 90% pewności: 20% ryzyka to za dużo
    assert risk.quantile_status(st, 0.8)[0].tolist() == [0, 1, -1]


def test_path_success_uses_surface_and_correlation():
    n = 10
    off = np.zeros((n, 1, 4), np.int8); un = np.zeros_like(off); gr = np.zeros_like(off)
    off[:3, 0, 0] = 2                    # teren: 3 z 10 zawodzi
    un[2:5, 0, 1] = 2                    # gruntowa: 3 z 10, jeden wspólny z terenem
    off[:, 0, 2] = 2                     # utwardzona: status terenu nie ma znaczenia
    lay = {"road": np.array([[0, 2, 1, 0]], np.uint8)}
    path = [(0, 0), (0, 1), (0, 2)]
    assert risk.path_success(path, lay, off, un, gr) == pytest.approx(0.5)   # zawodzą członkowie 0..4
    lay["dukt"] = np.array([[True, False, False, False]])                    # dukt liczony jak gruntowa
    assert risk.path_success(path, lay, off, un, gr) == pytest.approx(0.7)
    assert np.isnan(risk.path_success([], lay, off, un, gr))


def _roads(aid):
    d = area._dir(aid)
    shape = np.load(os.path.join(d, "forest.npy")).shape
    road = np.zeros(shape, np.uint8); road[shape[0] // 2, :] = 2
    np.savez_compressed(os.path.join(d, "drogi.npz"), road=road, bridge=np.zeros(shape, bool),
                        maxweight=np.zeros(shape, np.float32), water=np.zeros(shape, np.uint8))
    return shape


def _ll(aid, r, c):
    from pyproj import Transformer
    m = area.load(aid)
    x0, y0, x1, y1 = m["bbox"]
    lon, lat = Transformer.from_crs(m["epsg"], 4326, always_xy=True).transform(x0 + (c + .5) * 20, y1 - (r + .5) * 20)
    return [lat, lon]


def test_plan_reports_success_and_confidence(monkeypatch):
    aid, scene, pts, _ = _setup(monkeypatch)
    h, w = _roads(aid)
    day = scene.isoformat()
    a, b = _ll(aid, h // 2, 3), _ll(aid, h // 2, w - 4)
    r = routing.plan(aid, a, b, "gasienicowy_ciezki", day)
    t = r["trasa"]
    assert t["znaleziona"] and 0 <= t["szansa_przejazdu"] <= 1 and r["pewnosc"] is None
    assert r["niepewnosc"]["wspolny"] > 0 and "Szansa przejazdu" in r["szansa_opis"]
    r9 = routing.plan(aid, a, b, "gasienicowy_ciezki", day, confidence=0.95)
    if r9["trasa"]["znaleziona"]:
        assert r9["trasa"]["szansa_przejazdu"] >= t["szansa_przejazdu"] - 1e-9
    with pytest.raises(ValueError):
        routing.plan(aid, a, b, "osobowy", day, confidence=0.3)


def test_prob_map_png_and_api(monkeypatch):
    from fastapi.testclient import TestClient
    import app as appmod
    aid, scene, pts, _ = _setup(monkeypatch)
    _roads(aid)
    day = scene.isoformat()
    pm, sig = risk.prob_map(aid, day, "osobowy")
    ok = np.isfinite(pm)
    assert ok.any() and (pm[ok] >= 0).all() and (pm[ok] <= 1).all() and sig["wspolny"] > 0
    pm2, _ = risk.prob_map(aid, day, "osobowy")                       # z pliku
    assert np.allclose(np.nan_to_num(pm2, nan=-1), np.nan_to_num(pm.astype(np.float16).astype(np.float32), nan=-1))
    img = risk.rgba(np.array([[0.0, 1.0, np.nan]], np.float32))
    assert tuple(img[0, 0, :3]) == (46, 158, 68) and tuple(img[0, 1, :3]) == (128, 0, 38) and img[0, 2, 3] == 0
    c = TestClient(appmod.app)
    rr = c.get(f"/api/teren/obszary/{aid}/ryzyko/{day}/osobowy.png")
    assert rr.status_code == 200 and rr.content[:4] == b"\x89PNG"
    assert c.get(f"/api/teren/obszary/{aid}/ryzyko/{day}/czolg.png").status_code == 422
    assert c.get(f"/api/teren/obszary/{aid}/ryzyko/1999-01-01/osobowy.png").status_code in (404, 422)
