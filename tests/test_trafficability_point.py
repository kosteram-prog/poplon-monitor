"""Wyjaśnienie statusu piksela (trafficability/point.py) i strony /teren — bez sieci."""
import os

import numpy as np
import pytest

from trafficability import area, mobility, point
from tests.test_trafficability_area import tmp_dir  # noqa: F401  (fixture autouse)
from tests.test_trafficability_fieldwork import _setup


def _inside(aid, pts):
    """Punkty wewnątrz narysowanego wielokąta (siatka bierze prostokąt opisany, odrobinę większy)."""
    m = area.load(aid)
    return [p for p in pts if area.covers_point(m, *p)]


def _forest_ll(aid):
    from pyproj import Transformer
    m = area.load(aid)
    forest = np.load(os.path.join(area._dir(aid), "forest.npy"))
    cand = np.argwhere(forest & area.inside_mask(m, forest.shape))
    r, c = cand[len(cand) // 2]              # z dala od krawędzi wielokąta
    x0, y0, x1, y1 = m["bbox"]
    lon, lat = Transformer.from_crs(m["epsg"], 4326, always_xy=True).transform(x0 + (c + .5) * 20, y1 - (r + .5) * 20)
    return lat, lon


def test_explain_open_pixel_matches_daily_map(monkeypatch):
    aid, scene, pts, _ = _setup(monkeypatch)
    pts = _inside(aid, pts)
    lat, lon = pts[0]
    for cat in mobility.CATEGORIES:
        e = point.explain(aid, scene.isoformat(), cat, lat, lon)
        assert e["w_obszarze"] and e["ocena"] and e["status"] in ("GO", "CAUTION", "NO-GO")
        assert e["vci"] == pytest.approx(mobility.vci(cat)) and e["rci"] > 0
        assert e["gleba"]["uscs"] and e["powody"][0].startswith("nośność RCI")
    heavy = point.explain(aid, scene.isoformat(), "gasienicowy_lekki", lat, lon, passes=50)
    assert "50 przejazdów" in heavy["powody"][0]


def test_explain_forest_outside_and_errors(monkeypatch):
    aid, scene, pts, _ = _setup(monkeypatch)
    pts = _inside(aid, pts)
    lat, lon = _forest_ll(aid)
    e = point.explain(aid, scene.isoformat(), "osobowy", lat, lon)
    assert e["ocena"] is False and e["status"] == "NO-GO" and e["stale"] and "las" in e["powody"][0]
    assert point.explain(aid, scene.isoformat(), "osobowy", 10.0, 10.0) == {"w_obszarze": False}
    with pytest.raises(ValueError):
        point.explain(aid, scene.isoformat(), "czolg", *pts[0])
    with pytest.raises(FileNotFoundError):
        point.explain(aid, "2001-01-01", "osobowy", *pts[0])


def test_api_point_and_pages(monkeypatch):
    from fastapi.testclient import TestClient
    import app as app_module
    aid, scene, pts, _ = _setup(monkeypatch)
    pts = _inside(aid, pts)
    c = TestClient(app_module.app)
    lat, lon = pts[0]
    r = c.get(f"/api/teren/obszary/{aid}/punkt", params={"lat": lat, "lon": lon, "dzien": scene.isoformat(), "pojazd": "osobowy"})
    assert r.status_code == 200 and r.json()["status"] in ("GO", "CAUTION", "NO-GO")
    assert c.get(f"/api/teren/obszary/{aid}/punkt", params={"lat": lat, "lon": lon, "dzien": scene.isoformat(), "pojazd": "x"}).status_code == 422
    assert c.get(f"/api/teren/obszary/{aid}/punkt", params={"lat": lat, "lon": lon, "dzien": "2001-01-01"}).status_code == 404
    new, old = c.get("/teren"), c.get("/teren/stary")
    assert new.status_code == old.status_code == 200
    assert 'id="sheet"' in new.text and 'id="map"' in old.text and "nowa wersja" in old.text


def test_zones_match_status_grid(monkeypatch):
    from trafficability import daily, zones
    aid, scene, pts, _ = _setup(monkeypatch)
    pts = _inside(aid, pts)
    day = scene.isoformat()
    m = area.load(aid)
    shape = np.load(os.path.join(area._dir(aid), "forest.npy")).shape
    pix = (m["bbox"][2] - m["bbox"][0]) / shape[1]
    st = np.zeros(shape, int)
    st[20:60, 20:60] = 2                    # duża strefa NO-GO
    st[30:35, 30:35] = 0                    # mała dziura: zostaje wypełniona
    st[20:60, 60:70] = 1                    # pas CAUTION obok
    st[100, 100] = 2                        # pojedynczy piksel: znika
    monkeypatch.setattr(daily, "status_day", lambda *a, **k: st)
    np.save(os.path.join(area._dir(aid), "water.npy"), np.zeros(shape, bool))
    z = zones.build(aid, day, "osobowy", min_ha=0.5)
    ng = [f for f in z["features"] if f["properties"]["status"] == "NO-GO"]
    ca = [f for f in z["features"] if f["properties"]["status"] == "CAUTION"]
    assert len(ng) == 1 and len(ca) == 1
    assert ng[0]["properties"]["ha"] == pytest.approx(40 * 40 * pix ** 2 / 10000, rel=0.05)
    assert ca[0]["properties"]["ha"] == pytest.approx(40 * 10 * pix ** 2 / 10000, rel=0.08)
    assert z["features"][-1]["properties"]["status"] == "NO-GO"           # NO-GO rysowane na wierzchu
    lon, lat = ng[0]["geometry"]["coordinates"][0][0][:2]
    lo, la, hi, ha = m["bbox_wgs"]
    assert lo - .01 < lon < hi + .01 and la - .01 < lat < ha + .01
    w = np.zeros(shape, bool); w[150:170, 150:170] = True
    np.save(os.path.join(area._dir(aid), "water.npy"), w)
    z2 = zones.permanent(aid, min_ha=0.5, fetch=False)               # woda jest teraz wśród stałych przeszkód
    assert any(f["properties"]["rodzaj"] == "woda" for f in z2["features"])
    assert not any(f["properties"]["rodzaj"] == "woda" for f in zones.build(aid, day, "osobowy", min_ha=0.5)["features"])
    assert zones.build(aid, day, "osobowy") == zones.build(aid, day, "osobowy")       # z pamięci podręcznej
    monkeypatch.undo()


def test_zones_missing_day(monkeypatch):
    from trafficability import zones
    aid, scene, pts, _ = _setup(monkeypatch)
    pts = _inside(aid, pts)
    with pytest.raises(FileNotFoundError):
        zones.build(aid, "2001-01-01", "osobowy")


def test_clean_removes_specks_and_fills_holes():
    from trafficability.zones import _clean
    m = np.zeros((40, 40), bool); m[5:30, 5:30] = True; m[15, 15] = False; m[36, 36] = True
    c = _clean(m, 10)
    assert c[15, 15] and not c[36, 36] and c[5:30, 5:30].all()


def test_api_zones(monkeypatch):
    from fastapi.testclient import TestClient
    import app as app_module
    aid, scene, pts, _ = _setup(monkeypatch, rain_every=1)
    pts = _inside(aid, pts)
    c = TestClient(app_module.app)
    r = c.get(f"/api/teren/obszary/{aid}/strefy/{scene.isoformat()}/osobowy.geojson")
    assert r.status_code == 200 and r.json()["type"] == "FeatureCollection"
    assert c.get(f"/api/teren/obszary/{aid}/strefy/{scene.isoformat()}/x.geojson").status_code == 422
    assert c.get(f"/api/teren/obszary/{aid}/strefy/2001-01-01/osobowy.geojson").status_code == 404


def test_build_chosen_past_date_uses_older_scene(monkeypatch):
    from datetime import timedelta
    from trafficability import daily, zones
    aid, scene, pts, _ = _setup(monkeypatch)
    pts = _inside(aid, pts)
    sc = daily.usable_scenes(aid)
    assert len(sc) > 3 and sc[-1] == scene
    target = sc[len(sc) // 2] + timedelta(days=2)
    meta = daily.build_date(aid, target, today=scene, frost_days={})
    assert meta["wybrany_dzien"] == target.isoformat() and date_le(meta["scene"], target) and meta["dni_od_sceny"] >= 0
    assert meta["scene"] != scene.isoformat()
    day = meta["days"][0]
    assert day["date"] == target.isoformat() and not day["is_forecast"]
    od, m2, info = daily.locate(aid, target.isoformat())
    assert od.endswith(os.path.join("daty", target.isoformat())) and info["date"] == target.isoformat()
    st = daily.status_day(aid, target.isoformat(), "osobowy")
    assert st.shape == np.load(os.path.join(area._dir(aid), "forest.npy")).shape
    assert os.path.exists(daily.png(aid, target.isoformat(), "osobowy"))
    e = point.explain(aid, target.isoformat(), "osobowy", *pts[0])
    assert e["ocena"] and e["rci"] > 0
    assert zones.build(aid, target.isoformat(), "osobowy")["dzien"] == target.isoformat()
    daily.build(aid, 2, today=scene, frost_days={})                 # przeliczenie map na 10 dni nie kasuje wybranej daty
    assert daily.locate(aid, target.isoformat())[0] == od
    with pytest.raises(ValueError):
        daily.build_date(aid, sc[0] - timedelta(days=5), today=scene, frost_days={})
    with pytest.raises(ValueError):
        daily.build_date(aid, scene + timedelta(days=40), today=scene, frost_days={})
    r = daily.date_range(aid, today=scene)
    assert r["od"] == sc[0].isoformat() and r["do"] == (scene + timedelta(days=daily.FORECAST_MAX_D)).isoformat()


def date_le(a, b):
    from datetime import date
    return date.fromisoformat(a) <= b


def test_api_chosen_day(monkeypatch):
    from datetime import timedelta
    from fastapi.testclient import TestClient
    import app as app_module
    from trafficability import daily, frost
    aid, scene, pts, _ = _setup(monkeypatch)
    pts = _inside(aid, pts)
    monkeypatch.setattr(frost, "fetch", lambda *a, **k: {})
    c = TestClient(app_module.app)
    sc = daily.usable_scenes(aid)
    t = (sc[2] + timedelta(days=1)).isoformat()
    r = c.get(f"/api/teren/obszary/{aid}/mapa_na_dzien", params={"dzien": t})
    assert r.status_code == 200, r.text
    assert r.json()["days"][0]["date"] == t
    assert c.get(f"/api/teren/obszary/{aid}/mapa_na_dzien", params={"dzien": t}).json()["generated_at"] == r.json()["generated_at"]
    assert c.get(f"/api/teren/obszary/{aid}/mapa_dzienna/{t}/osobowy.png").status_code == 200
    assert c.get(f"/api/teren/obszary/{aid}/strefy/{t}/osobowy.geojson").status_code == 200
    assert c.get(f"/api/teren/obszary/{aid}/mapa_na_dzien", params={"dzien": "1990-01-01"}).status_code == 422
    assert c.get(f"/api/teren/obszary/{aid}/mapa_na_dzien", params={"dzien": "zle"}).status_code == 400
    assert c.get(f"/api/teren/obszary/{aid}/zakres_dat").json()["od"] == sc[0].isoformat()


def test_combine_anomalies_weights_and_age():
    from datetime import date
    from trafficability import daily
    sc = [date(2026, 1, 1), date(2026, 1, 7), date(2026, 1, 13), date(2026, 3, 1)]
    an = [np.full((2, 2), v, float) for v in (1.0, 2.0, 3.0, 10.0)]
    a, used = daily.combine_anomalies(sc[:3], an[:3], 1, 10.0, 30)
    assert used == [sc[2]] and a[0, 0] == 3.0
    a, used = daily.combine_anomalies(sc[:3], an[:3], 3, 10.0, 30)
    w = np.array([1.0, 0.5 ** 0.6, 0.5 ** 1.2])
    assert a[0, 0] == pytest.approx((3 * w[0] + 2 * w[1] + 1 * w[2]) / w.sum()) and len(used) == 3
    a, used = daily.combine_anomalies(sc, an, 3, 10.0, 30)           # starsze niż 30 dni od najnowszej odpadają
    assert used == [sc[3]] and a[0, 0] == 10.0


def test_anomaly_smoothing_runs(monkeypatch):
    from trafficability import validation
    aid, scene, pts, weather = _setup(monkeypatch)
    pts = _inside(aid, pts)
    shape = np.load(os.path.join(area._dir(aid), "forest.npy")).shape
    mk = np.zeros(shape, bool); mk[:, : shape[1] // 3] = True
    r = validation.anomaly_smoothing(aid, {"mokradlo": mk, "woda": np.zeros(shape, bool)}, variants=((1, 10.0), (3, 10.0)))
    assert r["sceny"] > 3 and set(r["warianty"]) == {"k=1, T½=10 d", "k=3, T½=10 d"}
    for v in r["warianty"].values():
        assert v["prognoza"]["n"] > 0 and v["prognoza"]["rmse"] >= 0 and "cały rok" in v["bdot"]
    assert r["sam bilans (prognoza)"]["rmse"] >= 0


def test_permanent_obstacles_forest_buildings_rail(monkeypatch):
    from trafficability import roads, zones
    aid, scene, pts, _ = _setup(monkeypatch)
    d = area._dir(aid)
    forest = np.load(os.path.join(d, "forest.npy"))
    shape = forest.shape
    z0 = zones.permanent(aid, fetch=False)                    # bez OSM: sam las (i woda, jeśli jest)
    assert z0["przeszkody_osm"] is False and z0["suma_ha"]["las"] > 0
    assert not os.path.exists(os.path.join(d, f"stale_v{zones.PERMANENT_VERSION}_x_wszystkie.json"))   # bez OSM nie zapamiętuje
    zab = np.zeros(shape, bool); zab[60:64, 60:64] = True
    tory = np.zeros(shape, bool); tory[100, 10:150] = True
    np.savez_compressed(os.path.join(d, "przeszkody.npz"), zabudowa=zab, tory=tory)
    z = zones.permanent(aid)
    kinds = {f["properties"]["rodzaj"] for f in z["features"]}
    assert {"las", "zabudowa", "tory"} <= kinds and all(f["properties"]["stale"] for f in z["features"])
    assert z["suma_ha"]["zabudowa"] == pytest.approx(16 * 0.04, rel=0.3)
    assert os.path.exists(os.path.join(d, f"stale_v{zones.PERMANENT_VERSION}_x_wszystkie.json"))
    assert roads.obstacle_mask(aid)[100, 50]
    # piksel zabudowy: wyjaśnienie mówi "zabudowa", a nie gleba
    from pyproj import Transformer
    m = area.load(aid)
    x0, y0, x1, y1 = m["bbox"]
    lon, lat = Transformer.from_crs(m["epsg"], 4326, always_xy=True).transform(x0 + 61.5 * 20, y1 - 61.5 * 20)
    if area.covers_point(m, lat, lon) and not forest[61, 61]:
        e = point.explain(aid, scene.isoformat(), "osobowy", lat, lon)
        assert e["status"] == "NO-GO" and e["powody"] == ["zabudowa"]


def test_rasterize_obstacles_polygons_and_lines():
    from trafficability import roads
    bbox = (500000.0, 5800000.0, 501000.0, 5801000.0)
    from pyproj import Transformer
    t = Transformer.from_crs(32634, 4326, always_xy=True)
    ll = lambda x, y: t.transform(x, y)
    house = [ll(500100, 5800900), ll(500130, 5800900), ll(500130, 5800870), ll(500100, 5800870), ll(500100, 5800900)]
    rail = [ll(500000, 5800500), ll(501000, 5800500)]
    lay = roads.rasterize_obstacles([("zabudowa", house), ("tory", rail)], bbox, 32634, (50, 50))
    assert 2 <= lay["zabudowa"].sum() <= 9
    assert lay["tory"].sum() >= 49 and lay["tory"].any(axis=1).sum() <= 2


def test_api_permanent(monkeypatch):
    from fastapi.testclient import TestClient
    import app as app_module
    from trafficability import roads
    aid, scene, pts, _ = _setup(monkeypatch)
    calls = []
    monkeypatch.setattr(roads, "obstacles", lambda *a, **k: calls.append(k.get("fetch")) or None)
    monkeypatch.setattr(roads, "bdot_fetch", lambda *a, **k: [])             # bez sieci
    r = TestClient(app_module.app).get(f"/api/teren/obszary/{aid}/strefy_stale.geojson")
    assert r.status_code == 200 and r.json()["suma_ha"]["las"] > 0 and r.json()["przeszkody_w_toku"]
    import time
    for _ in range(50):
        if True in calls:
            break
        time.sleep(0.05)
    assert calls[0] is False and True in calls             # odpowiedź od razu, pobranie OSM w tle


def test_vegetation_classes_and_rules():
    from trafficability import vegetation as v
    mean = np.array([[1.0, 3.0, 8.0, 20.0, np.nan]], np.float32)
    gap = np.array([[0.9, 0.1, 0.1, 0.1, np.nan]], np.float32)
    k = v.classify(mean, gap)
    assert k.tolist() == [[0, 1, 2, 3, -1]]
    fine = np.full((10, 10), 20.0, np.float32); fine[:5, :5] = 1.0
    m, g = v.aggregate(fine, 5)
    assert m[0, 0] == 1.0 and g[0, 0] == 1.0 and m[1, 1] == 20.0 and g[1, 1] == 0.0
    veg = {"klasa": np.array([[0, 1, 2, 3, -1, 0]], np.int8)}
    forest = np.array([[1, 1, 1, 1, 1, 0]], bool)
    soil = np.array([[0, 0, 0, 0, 0, 2]], np.int8)
    st, block = v.apply("x", "gasienicowy_ciezki", soil, forest, veg=veg)
    assert st.tolist() == [[0, 0, 1, -1, -1, 2]] and block.tolist() == [[0, 0, 0, 1, 1, 0]]
    st, block = v.apply("x", "osobowy", soil, forest, veg=veg)
    assert st.tolist() == [[0, -1, -1, -1, -1, 2]] and block.tolist() == [[0, 1, 1, 1, 1, 0]]
    wet = np.array([[2, 2, 2, 2, 2, 2]], np.int8)
    st, block = v.apply("x", "terenowy", wet, forest, veg=veg)
    assert st.tolist() == [[2, 2, -1, -1, -1, 2]]          # luka i niski las: NO-GO z gruntu, ale nie zablokowane
    st, block = v.apply("x", "osobowy", soil, forest, water=np.array([[1, 0, 0, 0, 0, 0]], bool), veg=veg)
    assert block[0, 0] and st[0, 0] == -1
    st, block = v.apply("x", "osobowy", soil, forest, veg=None)                       # bez danych: jak dotąd
    if v.load("x") is None:
        assert block.tolist() == forest.tolist()
    assert v.quadkeys((23.85, 52.73, 23.86, 52.74)) == ["120300223"]


def test_vegetation_in_status_routing_and_permanent(monkeypatch):
    from trafficability import daily, vegetation, zones
    aid, scene, pts, _ = _setup(monkeypatch)
    pts = _inside(aid, pts)
    d = area._dir(aid)
    forest = np.load(os.path.join(d, "forest.npy"))
    day = scene.isoformat()
    st0 = daily.status_day(aid, day, "gasienicowy_ciezki")
    assert (st0[forest] == -1).all()
    np.savez_compressed(os.path.join(d, "roslinnosc.npz"), wysokosc=np.full(forest.shape, 2.0, np.float16),
                        luki=np.zeros(forest.shape, np.float16))                  # cały obszar: niski podrost
    st1 = daily.status_day(aid, day, "gasienicowy_ciezki")
    assert (st1[forest] >= 0).mean() > 0.9                                        # ciężki gąsienicowy wjeżdża
    st2 = daily.status_day(aid, day, "osobowy")
    assert (st2[forest] == -1).all()                                              # osobówka nie
    pz = zones.permanent(aid, fetch=False, category="gasienicowy_ciezki")
    po = zones.permanent(aid, fetch=False, category="osobowy")
    assert pz["roslinnosc"] and pz["suma_ha"]["las"] < 0.1 * po["suma_ha"]["las"]
    fr = np.argwhere(forest & area.inside_mask(area.load(aid), forest.shape))
    r, c = fr[len(fr) // 2]
    from pyproj import Transformer
    m = area.load(aid)
    x0, y0, x1, y1 = m["bbox"]
    lon, lat = Transformer.from_crs(m["epsg"], 4326, always_xy=True).transform(x0 + (c + .5) * 20, y1 - (r + .5) * 20)
    e = point.explain(aid, day, "gasienicowy_ciezki", lat, lon)
    assert e["ocena"] and "niska roślinność" in e["powody"][0]
    e2 = point.explain(aid, day, "osobowy", lat, lon)
    assert e2["status"] == "NO-GO" and "nieprzejezdne" in e2["powody"][0]


def test_stand_level_drops_specks():
    from trafficability import vegetation as v
    h = np.full((60, 60), 20.0, np.float32)
    h[10:20, 10:20] = 8.0                       # 100 px młodnika = 4 ha: zostaje
    h[40, 40] = 3.0; h[45, 47] = 8.0            # pojedyncze piksele: drzewostan
    k = v.stand_level(h, np.zeros_like(h))
    assert (k[12:18, 12:18] == 2).all() and k[40, 40] == 3 and k[45, 47] == 3 and (k == 3).mean() > 0.9


def test_nmpt_sheet_index_parsing():
    from trafficability import vegetation as v

    class R:
        def __init__(self, t): self.text = t

    def feat(y, g, url, src="Skaning laserowy", res="1.00 m"):
        return (f"<gugik:SkorowidzNMPT{y} gml:id='x'><gugik:godlo>{g}</gugik:godlo><gugik:char_przestrz>{res}</gugik:char_przestrz>"
                f"<gugik:zrodlo_danych>{src}</gugik:zrodlo_danych><gugik:url_do_pobrania>{url}</gugik:url_do_pobrania>"
                f"</gugik:SkorowidzNMPT{y}>")

    def get(url, q):
        y = int(q["TYPENAMES"][-4:])
        if y == 2025:
            return R("<wfs>" + feat(2025, "A", "http://x/a25.asc") + "</wfs>")
        if y == 2021:
            return R("<wfs>" + feat(2021, "A", "http://x/a21.asc") + feat(2021, "B", "http://x/b21.asc")
                     + feat(2021, "C", "http://x/c.asc", src="Zdjęcia lotnicze") + "</wfs>")
        return R("<wfs></wfs>")
    s = v.nmpt_sheets((23.8, 52.7, 23.9, 52.78), get=get)
    assert s == [(2025, "A", "http://x/a25.asc"), (2021, "B", "http://x/b21.asc")]


def test_fetch_lidar_and_overlay(monkeypatch, tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    from pyproj import Transformer
    from trafficability import dem, vegetation as v
    aid, scene, pts, _ = _setup(monkeypatch)
    m = area.load(aid)
    d = area._dir(aid)
    shape = np.load(os.path.join(d, "forest.npy")).shape
    t = Transformer.from_crs(4326, 2180, always_xy=True)
    lo, la, hi, ha = m["bbox_wgs"]
    xs, ys = t.transform([lo, hi], [la, ha])
    cx, cy = (xs[0] + xs[1]) / 2, (ys[0] + ys[1]) / 2
    # arkusz 600 x 600 m (1 m) w środku obszaru: teren 100 m, korony 30 m (stary las) i 8 m (młodnik) w lewej połowie
    dsm = np.full((600, 600), 130.0, np.float32); dsm[:, :300] = 108.0
    asc = tmp_path / "s.asc"
    with rasterio.open(asc, "w", driver="AAIGrid", width=600, height=600, count=1, dtype="float32",
                       transform=from_origin(cx - 300, cy + 300, 1, 1), nodata=-9999) as dst:
        dst.write(dsm, 1)
    monkeypatch.setattr(dem, "fetch_2180", lambda *a, **k: (np.full((400, 400), 100.0, np.float32),
                                                           (cx - 1000, cy - 1000, cx + 1000, cy + 1000)))
    monkeypatch.setattr(v, "_download", lambda url, path, get=None: str(asc))
    monkeypatch.setattr(os, "remove", lambda p: None)                       # nie kasuj pliku testowego
    fine, f, y0, y1 = v.fetch_lidar(aid, shape, sheets=[(2025, "X", "http://x/s.asc")])
    assert y0 == y1 == 2025 and np.isfinite(fine).mean() < 0.2
    mean, gap = v.aggregate(fine, f)
    ok = np.isfinite(mean)
    vals = np.round(mean[ok])
    assert set(np.unique(vals)) <= {8.0, 30.0} or (np.abs(vals - 8) < 3).any()
    # nakładka na plik z modelu Meta: tam gdzie LiDAR, źródło = 2
    np.savez_compressed(os.path.join(d, "roslinnosc.npz"), wysokosc=np.full(shape, 15.0, np.float16),
                        luki=np.zeros(shape, np.float16), zrodlo=np.full(shape, v.SRC_META, np.uint8))
    monkeypatch.setattr(v, "fetch_lidar", lambda *a, **k: (fine, f, 2025, 2025))
    veg = v.ensure(aid, lidar=True)
    assert int(veg["lidar_pct"]) > 0 and (veg["zrodlo"] == v.SRC_LIDAR).sum() == ok.sum()
    assert v.status_info(aid)["lidar_sprawdzony"] and v.status_info(aid)["lidar_lata"] == [2025, 2025]
    assert v.ensure(aid, lidar=True) is not None                       # drugi raz: bez pobierania


def test_field_plan_forest_points_and_forest_record(monkeypatch):
    from trafficability import fieldplan, fieldwork, vegetation
    aid, scene, pts, _ = _setup(monkeypatch)
    d = area._dir(aid)
    forest = np.load(os.path.join(d, "forest.npy"))
    shape = forest.shape
    road = np.zeros(shape, np.uint8); road[:, shape[1] // 2] = 1; road[shape[0] // 2, :] = 1
    np.savez_compressed(os.path.join(d, "drogi.npz"), road=road, bridge=np.zeros(shape, bool),
                        maxweight=np.zeros(shape, np.float32), water=np.zeros(shape, np.uint8))
    h = np.full(shape, 25.0, np.float32)
    h[forest] = 8.0                                         # cały las: młodnik
    np.savez_compressed(os.path.join(d, "roslinnosc.npz"), wysokosc=h.astype(np.float16), luki=np.zeros(shape, np.float16))
    p = fieldplan.plan(aid, n=5, n_las=4)
    las = [x for x in p["punkty"] if x.get("typ") == "las"]
    assert las and all(x["nr"].startswith("L") and x["klasa"] == "młodnik" for x in las)
    assert "oględziny drzewostanu" in fieldplan.gpx(p, "t")
    x = las[0]
    rec = fieldwork.add(aid, {"rodzaj": "las", "lat": x["lat"], "lon": x["lon"], "dzien": scene.isoformat(),
                              "ocena": "ciezki_z_trudem", "wysokosc_m": "9", "piersnica_cm": "12,5", "odstep_m": ""})
    assert rec["mapa"] is None and rec["mapa_las"]["klasa"] == "młodnik" and rec["piersnica_cm"] == 12.5 and rec["odstep_m"] is None
    assert "ciezki_z_trudem" in fieldwork.csv_rows(aid) and "młodnik" in fieldwork.csv_rows(aid)
    assert fieldwork.proposal(aid)["pomiarow"] >= 1                     # nie psuje propozycji kalibracji
    with pytest.raises(ValueError):
        fieldwork.add(aid, {"rodzaj": "las", "lat": x["lat"], "lon": x["lon"], "ocena": "?"})
    fieldwork.refresh_predictions(aid)
    assert [r for r in fieldwork.load(aid) if r["rodzaj"] == "las"][0]["mapa"] is None


def test_compact_sheet_roundtrip(tmp_path):
    import rasterio, zipfile
    from rasterio.transform import from_origin
    from trafficability import vegetation as v
    a = np.full((100, 100), 123.4, np.float32); a[:10, :10] = -9999
    asc = tmp_path / "x.asc"
    with rasterio.open(asc, "w", driver="AAIGrid", width=100, height=100, count=1, dtype="float32",
                       transform=from_origin(700000, 500100, 1, 1), nodata=-9999) as dst:
        dst.write(a, 1)
    out = v.compact(str(asc), str(tmp_path / "x.tif"))
    with rasterio.open(out) as src:
        r = src.read(1)
        assert src.width == 50 and src.dtypes[0] == "int16" and r[25, 25] == 1234 and r[0, 0] == src.nodata
        assert src.count == 2
    # XYZ w zipie (starsze arkusze KRON86)
    pts = [(700000.5 + x, 500099.5 - y) for y in range(20) for x in range(20)]
    pts = pts[200:] + pts[:200]                                  # nieposortowane, jak w arkuszach GUGiK
    lines = "\n".join(f"{x} {y} 50.0" for x, y in pts)
    zp = tmp_path / "y.xyz.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("y.xyz", lines + "\n")
    out2 = v.compact(str(zp), str(tmp_path / "y.tif"))
    with rasterio.open(out2) as src:
        assert src.read(1)[5, 5] == 500


def test_compact_keeps_narrow_gaps(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    from trafficability import vegetation as v
    a = np.full((40, 40), 25.0, np.float32)
    a[:, 21] = 0.5                                      # dukt 1 m szerokości, przesunięty względem siatki 2 m
    asc = tmp_path / "g.asc"
    with rasterio.open(asc, "w", driver="AAIGrid", width=40, height=40, count=1, dtype="float32",
                       transform=from_origin(0, 40, 1, 1), nodata=-9999) as dst:
        dst.write(a, 1)
    out = v.compact(str(asc), str(tmp_path / "g.tif"))
    with rasterio.open(out) as src:
        mean, mn = src.read(1) / 10, src.read(2) / 10
    assert mean[5, 10] > 10 and mn[5, 10] == 0.5          # średnia gubi dukt, minimum go zachowuje
