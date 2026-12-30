"""Walidacja map (trafficability/validation.py) — bez sieci."""
import numpy as np
import pytest

from trafficability import validation as v


def test_auc_and_spearman():
    assert v.auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert v.auc(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 0.0
    assert v.auc(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.5
    assert v.auc(np.array([]), np.array([1.0])) is None
    a = np.arange(100.0)
    assert v.spearman(a, a ** 2) == pytest.approx(1.0) and v.spearman(a[:10], a[:10]) is None


def test_compare_bdot_wetland_more_often_nogo():
    n = 40
    status = np.zeros((10, n, n), np.int8)
    status[:8, :10, :] = 2                          # pas mokradła NO-GO w 80% scen
    status[:2, 10:20, :] = 2                        # łąka w 20%
    forest = np.zeros((n, n), bool)
    masks = {k: np.zeros((n, n), bool) for k in ("mokradlo", "trawiasta", "orna", "woda")}
    masks["mokradlo"][:10] = True; masks["trawiasta"][10:20] = True; masks["orna"][20:] = True
    out = v.compare_bdot(status, forest, masks)
    assert out["czestosc_nogo"] == {"mokradlo": 80.0, "trawiasta": 20.0, "orna": 0.0}
    assert out["auc_mokradlo"] == 1.0 and out["auc_trawiasta_vs_orna"] == 1.0


def test_compare_s2_hit_rate():
    n = 100
    status = np.zeros((n, n), np.int8); status[:20] = 2
    forest = np.zeros((n, n), bool)
    s2 = {"clear": np.ones((n, n), bool), "water": np.zeros((n, n), bool)}
    s2["water"][:10, :50] = True
    perm = np.zeros((n, n), bool)
    out = v.compare_s2(status, forest, s2, perm)
    assert out["nogo_na_wodzie_pct"] == 100.0 and out["nogo_ogolem_pct"] == 20.0 and out["przewaga"] == 5.0
    perm[:10] = True
    assert v.compare_s2(status, forest, s2, perm) is None


def test_bdot_masks_from_shapefile(tmp_path):
    import shapefile
    from pyproj import Transformer
    t = Transformer.from_crs(32634, 2180, always_xy=True)
    bbox = (500000, 5800000, 501000, 5801000)
    def poly(x0, y0, x1, y1):
        return [[list(t.transform(x, y)) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]]
    for name, recs in (("OIMK_A", [("bagno", poly(500000, 5800500, 501000, 5801000))]),
                       ("PTTR_A", [("roślinność trawiasta", poly(500000, 5800000, 500500, 5800500)),
                                   ("uprawa na gruntach ornych", poly(500500, 5800000, 501000, 5800500))])):
        w = shapefile.Writer(str(tmp_path / f"x__OT_{name}"), shapeType=shapefile.POLYGON)
        w.field("RODZAJ", "C", 50)
        for rodzaj, p in recs:
            w.poly(p); w.record(rodzaj)
        w.close()
    m = v.bdot_masks(str(tmp_path), bbox, 32634, (50, 50))
    assert m["mokradlo"][10, 25] and not m["mokradlo"][40, 25]
    assert m["trawiasta"][40, 10] and m["orna"][40, 40] and not m["woda"].any()
