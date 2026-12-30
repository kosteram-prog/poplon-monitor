"""Linie oddziałowe BDL jako możliwe dukty (trafficability/forest_lines.py) — bez sieci."""
import os

import numpy as np
import pytest

from trafficability import area, fieldplan, fieldwork, forest_lines as fl, routing
from tests.test_trafficability_area import tmp_dir  # noqa: F401  (fixture autouse)
from tests.test_trafficability_fieldwork import _setup


def test_keys_and_layer_names():
    assert fl.oddzial_key("01-02-1-01-429C  -i   -00") == "01-02-1-01-429C"
    assert fl._layer("BIAŁYSTOK") == "BDL:RDLP_Białystok_wydzielenia"
    assert fl._layer("ZIELONA GÓRA") == "BDL:RDLP_Zielona_Góra_wydzielenia"


def _squares(aid):
    """Dwa oddziały obok siebie w EPSG:2180 w środku obszaru; lewy z dwóch wydzieleń."""
    from pyproj import Transformer
    m = area.load(aid)
    x0, y0, x1, y1 = m["bbox"]
    cx, cy = Transformer.from_crs(m["epsg"], 2180, always_xy=True).transform((x0 + x1) / 2, (y0 + y1) / 2)
    s = 400.0

    def sq(a, b, c, d, adr):
        return {"type": "Feature", "properties": {"adr_for": adr},
                "geometry": {"type": "Polygon", "coordinates": [[[a, b], [c, b], [c, d], [a, d], [a, b]]]}}
    return [sq(cx - s, cy - s, cx, cy, "01-02-1-01-100A  -a   -00"), sq(cx - s, cy, cx, cy + s, "01-02-1-01-100A  -b   -00"),
            sq(cx, cy - s, cx + s, cy + s, "01-02-1-01-101A  -a   -00")], cx, cy, s


def _fake_get(feats):
    class R:
        def __init__(self, j): self.j = j
        def raise_for_status(self): pass
        def json(self): return self.j

    def get(url, params=None, timeout=None):
        if params["typeNames"] == "BDL:RDLP":
            return R({"features": [{"properties": {"region_name": "BIAŁYSTOK"}}]})
        assert params["typeNames"] == "BDL:RDLP_Białystok_wydzielenia"
        return R({"features": feats if params["startIndex"] == 0 else []})
    return get


def _roads(aid, road_col=None):
    d = area._dir(aid)
    shape = np.load(os.path.join(d, "forest.npy")).shape
    road = np.zeros(shape, np.uint8)
    if road_col is not None:
        road[:, road_col] = 2
    np.savez_compressed(os.path.join(d, "drogi.npz"), road=road, bridge=np.zeros(shape, bool),
                        maxweight=np.zeros(shape, np.float32), water=np.zeros(shape, np.uint8))
    return shape


def test_fetch_boundaries_mask_points_and_plan(monkeypatch):
    aid, scene, pts, _ = _setup(monkeypatch)
    shape = _roads(aid)
    feats, cx, cy, s = _squares(aid)
    z = fl.fetch(aid, get=_fake_get(feats))
    assert z["rdlp"] == ["BIAŁYSTOK"] and z["wydzielen"] == 3 and z["lp_ha"] == pytest.approx(64, abs=1)
    assert len(z["features"]) == 1                             # tylko granica między oddziałami (bez wydzieleń i obwodu)
    p = z["features"][0]["properties"]
    assert p["nowa"] and p["poza_drogami_pct"] == 100 and p["dlugosc_m"] == pytest.approx(2 * s, rel=0.05)
    mk = fl.mask(aid)
    assert mk.shape == shape and 30 <= mk.sum() <= 60          # ok. 800 m przy 20 m
    assert fl.geojson(aid)["pobrane"] and fl.tag(aid).startswith("o")
    [(lat, lon, ln)] = fl.points(aid, 4)
    assert ln == p["dlugosc_m"]
    pl = fieldplan.plan(aid, n=5, n_las=0)
    d = [x for x in pl["punkty"] if x.get("typ") == "dukt"]
    assert len(d) == 1 and d[0]["nr"] == "D01" and "dukt" in fieldplan.gpx(pl, "t")


def test_line_on_existing_road_is_not_new(monkeypatch):
    aid, scene, pts, _ = _setup(monkeypatch)
    m = area.load(aid)
    feats, cx, cy, s = _squares(aid)
    from pyproj import Transformer
    x, _ = Transformer.from_crs(2180, m["epsg"], always_xy=True).transform(cx, cy)
    w = np.load(os.path.join(area._dir(aid), "forest.npy")).shape[1]
    x0, _, x1, _ = m["bbox"]
    _roads(aid, int((x - x0) / (x1 - x0) * w))
    z = fl.fetch(aid, get=_fake_get(feats))
    assert not z["features"][0]["properties"]["nowa"] and fl.mask(aid).sum() == 0 and fl.points(aid) == []
    assert fl.geojson(aid)["features"] == [] and len(fl.geojson(aid, only_new=False)["features"]) == 1


def test_no_file():
    assert fl.load("nie_ma") is None and fl.points("nie_ma") == [] and fl.tag("nie_ma") == ""
    assert fl.geojson("nie_ma") == {"type": "FeatureCollection", "features": [], "pobrane": False}


def test_cost_grid_and_describe_dukt():
    shape = (5, 6)
    road = np.zeros(shape, np.uint8); road[0, :] = 1
    du = np.zeros(shape, bool); du[1:, 2] = True
    lay = {"road": road, "bridge": np.zeros(shape, bool), "maxweight": np.zeros(shape, np.float32),
           "water": np.zeros(shape, np.uint8), "dukt": du}
    st = np.zeros(shape, np.int8)
    forest = np.ones(shape, bool)                                # las: bez duktu nie wjedzie
    c = routing.cost_grid("osobowy", lay, st, st, forest)
    assert (c[1:, 2] > 0).all() and (c[1:, [0, 1, 3, 4, 5]] < 0).all()
    assert c[1, 2] == pytest.approx(routing.RES_M * 3.6 / 30 * routing.CAUTION_SLOWDOWN)
    st_un = st.copy(); st_un[3, 2] = 2                          # błoto na dukcie: NO-GO jak droga gruntowa
    assert routing.cost_grid("osobowy", lay, st, st_un, forest)[3, 2] < 0
    lay["water"][2, 2] = 2                                       # strumień bez mostu blokuje pojazd drogowy
    assert routing.cost_grid("osobowy", lay, st, st, forest)[2, 2] < 0
    lay["water"][2, 2] = 0
    segs = routing.describe([(0, 2), (1, 2), (2, 2)], lay, st, st)
    assert [k[0] for k, _ in segs] == ["utwardzona", "możliwy dukt (BDL)"] and segs[1][0][1] == "CAUTION"
    lay2 = {**lay, "dukt": np.where(np.ones(shape, bool), du, 0)}   # po masce wielokąta: int zamiast bool
    assert (routing.cost_grid("osobowy", lay2, st, st, forest)[1:, 2] > 0).all()


def test_fieldwork_dukt(monkeypatch):
    aid, scene, pts, _ = _setup(monkeypatch)
    lat, lon = pts[0]
    r = fieldwork.add(aid, {"rodzaj": "dukt", "lat": lat, "lon": lon, "dzien": scene.isoformat(),
                            "ocena": "przesieka_terenowym", "szerokosc_m": "3,5", "nawierzchnia": "trawa"})
    assert r["mapa"] is None and r["szerokosc_m"] == 3.5 and r["nawierzchnia"] == "trawa"
    assert "przesieka_terenowym" in fieldwork.csv_rows(aid)
    for bad in ({"ocena": "?"}, {"ocena": "brak_duktu", "nawierzchnia": "lawa"}, {"ocena": "brak_duktu", "szerokosc_m": "99"}):
        with pytest.raises(ValueError):
            fieldwork.add(aid, {"rodzaj": "dukt", "lat": lat, "lon": lon, **bad})
    fieldwork.refresh_predictions(aid)
    assert fieldwork.proposal(aid)["pomiarow"] >= 0


def test_api_dukty(monkeypatch):
    from fastapi.testclient import TestClient
    import app as appmod
    from trafficability import api
    aid, scene, pts, _ = _setup(monkeypatch)
    _roads(aid)
    feats, *_ = _squares(aid)
    started = []
    real_fetch = fl.fetch
    monkeypatch.setattr(fl, "fetch", lambda a, get=None: started.append(a))
    c = TestClient(appmod.app)
    j = c.get(f"/api/teren/obszary/{aid}/dukty_bdl.geojson").json()
    assert j["pobrane"] is False
    import time
    for _ in range(50):
        if started:
            break
        time.sleep(0.02)
    assert started == [aid]
    real_fetch(aid, get=_fake_get(feats))
    j = c.get(f"/api/teren/obszary/{aid}/dukty_bdl.geojson").json()
    assert j["pobrane"] and len(j["features"]) == 1 and j["w_toku"] is False
