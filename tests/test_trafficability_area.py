"""Testy obszarów terenu (trafficability/area.py) i API /api/teren — bez sieci."""
import json
import os
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from trafficability import area, s1_archive as s1

WKT = "POLYGON((23.80 52.70,23.86 52.70,23.86 52.74,23.80 52.74,23.80 52.70))"   # ok. 4 x 4,4 km


@pytest.fixture(autouse=True)
def tmp_dir(tmp_path, monkeypatch):
    from trafficability import soilmap_pl
    monkeypatch.setattr(area, "TERRAIN_DIR", str(tmp_path / "teren"))
    monkeypatch.setattr(soilmap_pl, "features_for_area", lambda *a, **k: [])    # bez sieci
    yield


def test_create_validates_size_and_registry_roundtrip():
    m = area.create("Dolina", WKT)
    assert m["epsg"] == 32634 and m["status"] == "queued"
    assert (m["bbox"][2] - m["bbox"][0]) % s1.RES_M == 0
    assert area.list_areas()[0]["id"] == m["id"]
    with pytest.raises(ValueError):
        area.create("za duzy", "POLYGON((19 50,24 50,24 54,19 54,19 50))")        # ponad 300 km
    with pytest.raises(ValueError):
        area.create("za maly", "POLYGON((23.8 52.7,23.801 52.7,23.801 52.701,23.8 52.701,23.8 52.7))")
    assert area.delete(m["id"]) and area.load(m["id"]) is None


def test_polygon_mask_follows_the_shape_not_the_bbox():
    m = area.create("Trojkat", "POLYGON((23.80 52.70,23.86 52.70,23.83 52.74,23.80 52.70))")
    mask = area.inside_mask(m, (40, 40))
    assert mask.any() and not mask.all()
    assert not mask[0, 0] and not mask[0, -1]          # północne narożniki prostokąta są poza trójkątem
    assert area.covers_point(m, 52.71, 23.83)
    assert not area.covers_point(m, 52.735, 23.805)
    with pytest.raises(ValueError):
        area.create("kokarda", "POLYGON((23.80 52.70,23.86 52.74,23.86 52.70,23.80 52.74,23.80 52.70))")


def _fake_archive(area_id, n=60):
    """Syntetyczne sceny: lewa połowa = łąka (VV zmienne z wilgotnością), prawa = las (stałe VV, wysokie VH)."""
    m = area.load(area_id)
    h = int((m["bbox"][3] - m["bbox"][1]) / s1.RES_M)
    w = int((m["bbox"][2] - m["bbox"][0]) / s1.RES_M)
    d = os.path.join(area._dir(area_id), "scenes")
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(0)
    cat, wet = [], []
    t = datetime(2024, 1, 5, 16, 10)
    for i in range(n):
        when = t + timedelta(days=12 * i)
        wt = 0.5 + 0.5 * np.sin(i / 3)
        vv = np.full((h, w), -9.0, np.float32)
        vv[:, : w // 2] = -16 + 6 * wt + 0.2 * rng.standard_normal((h, w // 2))
        vh = np.full((h, w), -13.0, np.float32)
        vh[:, : w // 2] = -21.0
        enc = lambda a: np.round((a + s1.DB_OFFSET) * s1.DB_SCALE).astype(np.uint16)
        np.savez_compressed(os.path.join(d, f"{when:%Y-%m-%d}.npz"), vv=enc(vv), vh=enc(vh), mask=np.ones((h, w), bool))
        cat.append({"datetime": when.isoformat(), "orbit_state": "ascending", "temp_c": 10.0, "snow_m": 0.0, "usable": True})
        wet.append(wt)
    return cat


def test_analyse_builds_layers_summary_and_forest_mask(monkeypatch):
    from trafficability import sources
    m = area.create("Dolina", WKT)
    cat = _fake_archive(m["id"])
    monkeypatch.setattr(sources, "soil_at", lambda lat, lon: {"sand_pct": 40.0, "clay_pct": 20.0, "om_pct": 2.0})

    def fake_weather(lat, lon, first, last, forecast_days=0):
        n = (last - first).days + 120
        d0 = first - timedelta(days=90)
        return [{"date": d0 + timedelta(days=i), "precip_mm": 3.0 if i % 4 == 0 else 0.0, "et0_mm": 1.5,
                 "tmax_c": 12.0} for i in range(n)]
    monkeypatch.setattr(sources, "weather_for", fake_weather)
    from trafficability import soilgrid

    def fake_grid(bbox, epsg, shape, fallback=None):
        sand = np.full(shape, 40.0, np.float32); sand[:, : shape[1] // 4] = 80.0
        om = np.full(shape, 2.0, np.float32); om[: shape[0] // 3, : shape[1] // 4] = 35.0
        return {"sand_pct": sand, "clay_pct": np.full(shape, 20.0, np.float32), "om_pct": om}
    monkeypatch.setattr(soilgrid, "fetch", fake_grid)
    s = area.analyse(m["id"], cat)
    assert s["gleba_mapa"] and {"OH", "SC"} <= set(s["gleba_udzialy"]) and s["gleba_uscs"] == "CL"
    assert s["scen"] == 60 and 0.3 < s["las_udzial"] < 0.7
    from trafficability import mobility
    assert set(s["status_teren_otwarty"]) == set(mobility.CATEGORIES) and s["gleba_uscs"]
    lay = json.load(open(os.path.join(area._dir(m["id"]), "warstwy", "warstwy.json")))
    assert {"gleba", "wilgotnosc", "status_osobowy", "status_gasienicowy_ciezki", "las", "bariera", "podtopienia_wiosna"} <= set(lay["layers"])
    (south, west), (north, east) = lay["bounds"]
    assert south < 52.70 + 0.01 and north > 52.74 - 0.01 and west < 23.80 + 0.01 and east > 23.86 - 0.01
    from PIL import Image
    im = Image.open(os.path.join(area._dir(m["id"]), "warstwy", "status_terenowy.png"))
    assert im.mode == "RGBA" and im.size[0] > 50


def test_api_create_list_get_layer_forecast_delete(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from trafficability import api
    started = []
    monkeypatch.setattr(area, "start", lambda aid, years=3: started.append(aid) or True)
    monkeypatch.setattr(area, "forecast", lambda aid, c, passes=1, days=10: {"days": [], "pojazd": c, "przejazdy": passes})
    app = FastAPI()
    app.include_router(api.router)
    c = TestClient(app)
    r = c.post("/api/teren/obszary", json={"name": "Dolina", "geometry_wkt": WKT})
    assert r.status_code == 200 and started == [r.json()["id"]]
    aid = r.json()["id"]
    assert c.post("/api/teren/obszary", json={"name": "x", "geometry_wkt": "POLYGON((19 50,24 50,24 54,19 54,19 50))"}).status_code == 422
    assert c.get("/api/teren/obszary").json()[0]["id"] == aid
    assert c.get(f"/api/teren/obszary/{aid}").json()["name"] == "Dolina"
    assert c.get("/api/teren/obszary/brak").status_code == 404
    assert c.get(f"/api/teren/obszary/{aid}/warstwa/status_terenowy.png").status_code == 404
    assert c.get(f"/api/teren/obszary/{aid}/warstwa/..%2Fmeta.png").status_code in (400, 404)
    f = c.get(f"/api/teren/obszary/{aid}/prognoza?pojazd=gasienicowy_ciezki&przejazdy=3").json()
    assert f["pojazd"] == "gasienicowy_ciezki" and f["przejazdy"] == 3
    assert c.get(f"/api/teren/obszary/{aid}/prognoza?pojazd=L3").status_code == 422
    assert c.get(f"/api/teren/obszary/{aid}/prognoza?pojazd=czolg").status_code == 422
    assert set(c.get("/api/teren/pojazdy").json()) == {"osobowy", "terenowy", "ciezarowy_drogowy",
                                                   "ciezarowy_terenowy", "gasienicowy_ciezki", "gasienicowy_lekki"}
    assert c.delete(f"/api/teren/obszary/{aid}").json() == {"ok": True}


def test_analyse_falls_back_to_point_soil(monkeypatch):
    from trafficability import soilgrid, sources
    m = area.create("Dolina", WKT)
    cat = _fake_archive(m["id"])
    monkeypatch.setattr(sources, "soil_at", lambda lat, lon: {"sand_pct": 40.0, "clay_pct": 20.0, "om_pct": 2.0})
    monkeypatch.setattr(sources, "weather_for", lambda lat, lon, first, last, forecast_days=0: [
        {"date": first - timedelta(days=90) + timedelta(days=i), "precip_mm": 2.0, "et0_mm": 1.0, "tmax_c": 10.0}
        for i in range((last - first).days + 120)])
    monkeypatch.setattr(soilgrid, "fetch", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    s = area.analyse(m["id"], cat)
    assert not s["gleba_mapa"] and s["gleba_udzialy"] == {"CL": 100}


def _analysed_area(monkeypatch, rain_every=4):
    from trafficability import soilgrid, sources
    m = area.create("Dolina", WKT)
    cat = _fake_archive(m["id"])
    monkeypatch.setattr(sources, "soil_at", lambda lat, lon: {"sand_pct": 40.0, "clay_pct": 20.0, "om_pct": 2.0})

    def weather(lat, lon, first, last, forecast_days=0):
        d0 = first - timedelta(days=90)
        n = (last - d0).days + 1 + forecast_days
        return [{"date": d0 + timedelta(days=i), "precip_mm": 3.0 if i % rain_every == 0 else 0.0, "et0_mm": 1.5,
                 "tmax_c": 12.0, "is_forecast": d0 + timedelta(days=i) > last} for i in range(n)]
    monkeypatch.setattr(sources, "weather_for", weather)

    def grid(bbox, epsg, shape, fallback=None):
        sand = np.full(shape, 40.0, np.float32); sand[:, : shape[1] // 4] = 85.0
        return {"sand_pct": sand, "clay_pct": np.full(shape, 20.0, np.float32), "om_pct": np.full(shape, 2.0, np.float32)}
    monkeypatch.setattr(soilgrid, "fetch", grid)
    s = area.analyse(m["id"], cat)
    area.update(m["id"], status="done", summary=s)
    return m["id"], weather


def test_daily_maps_build_stats_and_png(monkeypatch):
    from trafficability import daily
    aid, weather = _analysed_area(monkeypatch)
    scene = date.fromisoformat(area.load(aid)["summary"]["ostatnia_scena"])
    today = scene + timedelta(days=5)
    rows = weather(0, 0, scene, today, 10)
    meta = daily.build(aid, 10, today=today, weather=rows,
                       frost_days={today + timedelta(days=3): {"frost": "zmarzlina", "snow_m": 0.0},
                                   today + timedelta(days=4): {"frost": None, "snow_m": 0.4}})
    assert len(meta["days"]) == 11 and meta["days"][0]["date"] == today.isoformat()
    w0, w10 = meta["days"][0]["radar_waga"], meta["days"][10]["radar_waga"]   # 5 i 15 dni po scenie, plus deszcz
    assert w0 <= round(np.exp(-0.5), 2) and w10 <= round(np.exp(-1.5), 2) and w10 < w0
    assert meta["zanik_anomalii"] == {"tau_d": 10.0, "deszcz_mm": 50.0}
    assert meta["days"][3]["stats"]["osobowy"]["NO-GO"] == 0 and meta["days"][3]["frost"] == "zmarzlina"
    assert meta["days"][4]["stats"]["osobowy"]["NO-GO"] == 100          # 40 cm śniegu
    assert meta["days"][4]["stats"]["gasienicowy_ciezki"]["NO-GO"] < 100
    p = daily.png(aid, meta["days"][0]["date"], "terenowy")
    assert os.path.exists(p) and daily.png(aid, meta["days"][0]["date"], "terenowy") == p
    with pytest.raises(FileNotFoundError):
        daily.png(aid, "1999-01-01", "terenowy")
    assert daily.load_meta(aid)["scene"] == scene.isoformat()


def test_daily_anomaly_decays_toward_bucket(monkeypatch):
    from trafficability import daily, mobility
    aid, weather = _analysed_area(monkeypatch)
    scene = date.fromisoformat(area.load(aid)["summary"]["ostatnia_scena"])
    rows = weather(0, 0, scene, scene, 60)
    daily.build(aid, 60, today=scene, weather=rows, frost_days={})
    d = os.path.join(area._dir(aid), daily.DIRNAME)
    r0 = np.load(os.path.join(d, f"rci_{scene.isoformat()}.npy")).astype(float)
    r60 = np.load(os.path.join(d, f"rci_{(scene + timedelta(days=60)).isoformat()}.npy")).astype(float)
    forest = np.load(os.path.join(area._dir(aid), "forest.npy"))
    op = ~forest
    # na dzień sceny mapa = radar (rozrzut przestrzenny), po 60 dniach prawie sam bilans: rozrzut w obrębie gleby mniejszy
    loam = op.copy(); loam[:, : forest.shape[1] // 4] = False
    assert np.nanstd(r60[loam]) <= np.nanstd(r0[loam]) + 1e-6


def test_daily_api(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from trafficability import api, daily
    aid, weather = _analysed_area(monkeypatch)
    scene = date.fromisoformat(area.load(aid)["summary"]["ostatnia_scena"])
    monkeypatch.setattr(daily, "get_or_build", lambda a, days=10, force=False: daily.build(
        a, 2, today=scene, weather=weather(0, 0, scene, scene, 2), frost_days={}))
    app = FastAPI(); app.include_router(api.router); c = TestClient(app)
    j = c.get(f"/api/teren/obszary/{aid}/mapy_dzienne").json()
    assert len(j["days"]) == 3
    r = c.get(f"/api/teren/obszary/{aid}/mapa_dzienna/{j['days'][1]['date']}/osobowy.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert c.get(f"/api/teren/obszary/{aid}/mapa_dzienna/zla-data/osobowy.png").status_code == 400
    assert c.get(f"/api/teren/obszary/{aid}/mapa_dzienna/{j['days'][1]['date']}/czolg.png").status_code == 422
    assert c.get(f"/api/teren/obszary/{aid}/mapa_dzienna/2001-01-01/osobowy.png").status_code == 404


def test_background_index_and_seasonal_beta():
    n = 40
    forest = np.zeros((n, n), bool)
    leaf = np.zeros((n, n), np.float32); leaf[:, :10] = 3.0
    k = np.full((n, n), "6", dtype=object); k[:, :10] = "3z"; k[:, 10:15] = "2z"
    w = area.background_index(leaf, k, forest)
    assert w[5, 5] == 1.0 and w[5, 30] == 0.0 and 0.25 < w[5, 12] < 0.35
    assert area.background_index(leaf, None, forest)[5, 5] == 1.0
    hand = np.full((n, n), 5.0, np.float32); hand[:, :10] = 0.0
    w3 = area.background_index(leaf, k, forest, hand)
    assert w3[5, 5] == 1.0 and w3[5, 30] == 0.0 and w3[5, 12] < w[5, 12]
    mi_spring = np.zeros((n, n)); mi_spring[:, :10] = 0.5            # wiosną mokradła mokrzejsze
    mi_autumn = np.zeros((n, n)); mi_autumn[:, :10] = -0.2           # jesienią radar widzi je jako suchsze
    maps = {date(2025, 4, 1): mi_spring, date(2025, 10, 1): mi_autumn}
    tlo = area.fit_background(maps, {1: 0.3, 3: 0.4}, 1.0, w, forest)
    assert tlo["beta"]["1"] == 0.0 and 0.4 < tlo["beta"]["3"] < 0.75     # tłumiony rozrzut jesienny
    off = area.background_offset(tlo, w, 10)
    assert off[5, 5] == pytest.approx(tlo["beta"]["3"]) and off[5, 30] == 0.0
    assert area.background_offset(None, w, 10) == 0.0


def test_analyse_survives_soilgrids_point_outage(monkeypatch):
    from trafficability import soilgrid, sources
    m = area.create("Dolina", WKT)
    cat = _fake_archive(m["id"])
    monkeypatch.setattr(sources, "soil_at", lambda lat, lon: (_ for _ in ()).throw(RuntimeError("timeout")))
    monkeypatch.setattr(sources, "weather_for", lambda lat, lon, first, last, forecast_days=0: [
        {"date": first - timedelta(days=90) + timedelta(days=i), "precip_mm": 2.0, "et0_mm": 1.0, "tmax_c": 10.0}
        for i in range((last - first).days + 120)])
    monkeypatch.setattr(soilgrid, "fetch", lambda bbox, epsg, shape, fallback=None: {
        "sand_pct": np.full(shape, 60.0, np.float32), "clay_pct": np.full(shape, 10.0, np.float32),
        "om_pct": np.full(shape, 2.0, np.float32)})
    s = area.analyse(m["id"], cat)
    assert s["gleba"]["sand_pct"] == 60.0


def test_background_weights_follow_spring_pattern():
    n = 60
    leaf = np.zeros((n, n), np.float32)
    hand = np.full((n, n), 5.0, np.float32); hand[:, :15] = 0.0          # dno doliny po lewej
    water = np.zeros((n, n), bool); water[:, 55:] = True                 # staw po prawej
    comps = area.background_components(leaf, None, hand, water)
    assert set(comps) == {"wiosna", "wys_nad_ciekiem", "pas_przy_wodzie"}
    assert comps["pas_przy_wodzie"][5, 54] == 1.0 and comps["pas_przy_wodzie"][5, 52] == pytest.approx(0.9) and comps["pas_przy_wodzie"][5, 30] == 0.0
    target = np.zeros((n, n)); target[:, 47:55] = 1.0                    # wiosną mokro przy stawie, nie w dolinie
    w = area.fit_background_weights(comps, target, ~water)
    assert w["pas_przy_wodzie"] > 0.8 and w["wys_nad_ciekiem"] < 0.2
    bg = area.combine_background(comps, w)
    assert bg[5, 54] > 0.8 and bg[5, 5] < 0.3
    assert area.fit_background_weights(comps, None, ~water)["wiosna"] == pytest.approx(0.333, abs=1e-3)


def test_background_weights_keep_spring_share():
    n = 40
    leaf = np.zeros((n, n), np.float32); leaf[:, :10] = 3.0
    hand = np.full((n, n), 5.0, np.float32); hand[:, :12] = 0.0
    comps = area.background_components(leaf, None, hand, None)
    target = np.zeros((n, n)); target[:, :10] = 1.0
    w = area.background_weights(comps, target, np.ones((n, n), bool))
    assert w["wiosna"] == area.BG_SPRING_SHARE and w["wys_nad_ciekiem"] == pytest.approx(1 - area.BG_SPRING_SHARE)
    assert area.background_weights({"wiosna": comps["wiosna"]}, target, np.ones((n, n), bool)) == {"wiosna": 1.0}


def test_radar_rwc_damps_spatial_spread_outside_spring():
    mi = np.array([[0.0, 1.0], [0.5, 0.5]])
    a0 = {0: 0.2, 1: 0.2, 2: 0.2, 3: 0.2}
    spring = area.radar_rwc(mi, 4, a0, 1.0)
    winter = area.radar_rwc(mi, 1, a0, 1.0)
    autumn = area.radar_rwc(mi, 10, a0, 1.0)
    assert np.allclose(spring, 0.2 + mi)
    assert winter.mean() == pytest.approx(spring.mean()) and np.ptp(winter) == pytest.approx(0.0)   # zimą bez wzoru
    assert autumn.mean() == pytest.approx(spring.mean()) and np.ptp(autumn) == pytest.approx(0.25 * np.ptp(spring))
    assert area.radar_rwc(1.0, 10, a0, 1.0, mi_mean=0.5) == pytest.approx(0.2 + 0.5 + 0.25 * 0.5)
    assert area.radar_rwc(1.0, 1, a0, 1.0, mi_mean=0.5) == pytest.approx(0.2 + 0.5)


def test_anomaly_weight_time_and_rain():
    from trafficability import daily as dl
    assert dl.anomaly_weight(0, 0) == 1.0
    assert dl.anomaly_weight(10, 0) == pytest.approx(np.exp(-1))
    assert dl.anomaly_weight(5, 50) == pytest.approx(np.exp(-1.5))
    assert dl.anomaly_weight(-3, -1) == 1.0


def test_a0_months_override_seasons():
    a0 = area.load_a0({"a0_season": {"0": 0.2, "1": -0.1}, "a0_month": {"3": 0.05}})
    assert area.a0_for(a0, 3) == 0.05 and area.a0_for(a0, 4) == -0.1 and area.a0_for(a0, 1) == 0.2
    assert area.a0_for(area.load_a0({"a0_season": {"0": 0.2, "1": 0.4}}), 7) == pytest.approx(0.3)   # brak pory: średnia


def test_harmonic_fit_option(monkeypatch):
    from tests.test_trafficability_area import _analysed_area
    monkeypatch.setattr(area, "A0_MODEL", "harm")
    aid, _ = _analysed_area(monkeypatch)
    import json as _j
    fit = _j.load(open(os.path.join(area._dir(aid), "fit.json")))
    if fit["n"] >= 12:
        assert fit["a0_model"] == "harm" and len(fit["a0_month"]) == 12


def test_large_area_becomes_tiles_without_overlap():
    """Obszar 1 x 1 stopień (ok. 68 x 111 km) dzielony na kafle: każdy liczony w prostokącie do 50 km, oceniany
    tylko w rdzeniu; rdzenie się nie nakładają i razem pokrywają wielokąt."""
    from shapely import wkt as W
    big = "POLYGON((23 52,24 52,24 53,23 53,23 52))"
    g = area.create("Wschód", big)
    assert g["grupa"] is True and area.load_group(g["id"])["kafle"] == g["kafle"]
    tiles = [area.load(t) for t in g["kafle"]]
    assert 4 <= len(tiles) <= 8
    for t in tiles:
        b = t["bbox"]
        assert max(b[2] - b[0], b[3] - b[1]) <= area.MAX_SIDE_M and t["grupa"] == g["id"]
        ev = W.loads(t["geometry_wkt"])
        x0, y0, x1, y1 = t["bbox_wgs"]
        assert ev.bounds[0] >= x0 - 1e-6 and ev.bounds[2] <= x1 + 1e-6        # ocena w środku siatki kafla
    evs = [W.loads(t["geometry_wkt"]) for t in tiles]
    tot = sum(e.area for e in evs)
    from shapely.ops import unary_union
    assert abs(unary_union(evs).area - tot) / tot < 1e-6                           # bez nakładania
    assert abs(unary_union(evs).area - W.loads(big).area) / W.loads(big).area < 0.01
    listed = {a["id"]: a for a in area.list_areas()}
    assert all(listed[t]["grupa_nazwa"] == "Wschód" for t in g["kafle"])
