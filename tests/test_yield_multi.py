"""Testy analizy wieloletniej stref plonu + nawożenia (yield_multi.py,
yield_multi_api.py, yield_report.py) — bez sieci: Process API podmienione
na sztuczne GeoTIFF-y (jak w test_yield_mvi)."""
import io
import json
import zipfile
from datetime import date
from unittest.mock import MagicMock

import numpy as np
import pytest

import yield_multi as ymu
import yield_mvi as ym

SQ_WKT = "POLYGON((17.000 51.100, 17.004 51.100, 17.004 51.1027, 17.000 51.1027, 17.000 51.100))"


def _fake_arr(h=30, w=28, n=8, gradient=True, flip=False):
    x = np.linspace(0, 1, w)[None, :].repeat(h, 0)
    if flip:
        x = x[:, ::-1]
    evi2 = 0.35 + 0.35 * x if gradient else np.full((h, w), 0.5)
    ndmi = 0.15 + 0.20 * x if gradient else np.full((h, w), 0.3)
    nsc = np.full((h, w), n, dtype="float32")
    return np.stack([evi2, ndmi, evi2 * ndmi, nsc]).astype("float32")


def _tiff_bytes(arr, bounds=(17.0, 51.1, 17.004, 51.1027)):
    import rasterio
    from rasterio.transform import from_bounds
    h, w = arr.shape[1:]
    tr = from_bounds(*bounds, w, h)
    with rasterio.MemoryFile() as mem:
        with mem.open(driver="GTiff", height=h, width=w, count=4, dtype="float32", crs="EPSG:4326",
                      transform=tr) as ds:
            ds.write(arr)
        return mem.read()


def _inside(shape=(30, 28)):
    return np.ones(shape, dtype=bool)


# --------------------------- łączenie lat ---------------------------

def test_year_rel_srednia_1():
    r = ymu.year_rel(_fake_arr(), _inside())
    assert abs(float(np.nanmean(r["rel"][r["valid"]])) - 1.0) < 1e-6
    assert r["cv_pct"] > 0 and r["median_scenes"] == 8


def test_year_rel_odrzuca_zle_lata():
    with pytest.raises(ValueError, match="czystymi scenami"):
        ymu.year_rel(_fake_arr(n=2), _inside())
    bare = _fake_arr(gradient=False)
    bare[2][:] = 0.005
    with pytest.raises(ValueError, match="łanu"):
        ymu.year_rel(bare, _inside())


def test_combine_years_usrednia_i_wymaga_polowy_lat():
    r1 = ymu.year_rel(_fake_arr(), _inside())
    r2 = ymu.year_rel(_fake_arr(), _inside())
    r3 = ymu.year_rel(_fake_arr(flip=True), _inside())     # odwrócony gradient
    comb = ymu.combine_years([r1, r2, r3])
    assert abs(float(np.nanmean(comb["rel"][comb["valid"]])) - 1.0) < 1e-6
    # 2× gradient W->E + 1× odwrotny => wschód nadal lepszy, ale słabiej
    only12 = ymu.combine_years([r1, r2])
    east_12 = float(np.nanmean(only12["rel"][:, -3:]))
    east_123 = float(np.nanmean(comb["rel"][:, -3:]))
    assert east_123 < east_12
    # piksel bez danych w >= połowie lat wypada
    r4 = ymu.year_rel(_fake_arr(), _inside())
    r4["valid"] = r4["valid"].copy(); r4["valid"][:, :10] = False
    r5 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in r4.items()}
    comb2 = ymu.combine_years([r4, r5, r1])
    assert not comb2["valid"][:, :10].any() and comb2["valid"][:, 15:].all()


def test_zones_from_rel_gradient():
    r = ymu.year_rel(_fake_arr(), _inside())
    zones = ymu.zones_from_rel(r["rel"], r["valid"])
    assert zones[:, 0].max() <= zones[:, -1].min()
    zs = ymu.zone_stats_multi(r["rel"], zones, r["valid"], np.full(r["rel"].shape, np.nan))
    assert sum(z["share_pct"] for z in zs) == pytest.approx(100, abs=0.5)


# --------------------------- dawki nawozu ---------------------------

def _zones_stats():
    r = ymu.year_rel(_fake_arr(), _inside())
    zones = ymu.zones_from_rel(r["rel"], r["valid"])
    return ymu.zone_stats_multi(r["rel"], zones, r["valid"], np.full(r["rel"].shape, np.nan))


def test_dawki_potencjal_zachowuja_srednia():
    zs = _zones_stats()
    f = ymu.fertilizer_doses(zs, 300.0, "potencjal", rounding=1)
    assert abs(f["effective_avg_kg_ha"] - 300.0) <= 1.0           # masa zachowana (± zaokrąglenie)
    doses = {z["zone"]: z["dose_kg_ha"] for z in f["zones"]}
    ks = sorted(doses)
    assert doses[ks[0]] < doses[ks[-1]]                            # mocna strefa dostaje więcej
    assert f["total_kg"] == pytest.approx(
        sum(z["dose_kg_ha"] * z["area_ha"] for z in f["zones"]), abs=len(f["zones"]))


def test_dawki_wyrownawcza_odwraca_kierunek():
    zs = _zones_stats()
    f = ymu.fertilizer_doses(zs, 200.0, "wyrownawcza", rounding=1)
    doses = {z["zone"]: z["dose_kg_ha"] for z in f["zones"]}
    ks = sorted(doses)
    assert doses[ks[0]] > doses[ks[-1]]                            # słaba strefa dostaje więcej
    assert abs(f["effective_avg_kg_ha"] - 200.0) <= 1.0


def test_dawki_zaokraglenie_widelki_i_walidacja():
    zs = _zones_stats()
    f = ymu.fertilizer_doses(zs, 300.0, "potencjal", rounding=10, dose_min=280, dose_max=310)
    for z in f["zones"]:
        assert z["dose_kg_ha"] % 10 == 0 and 280 <= z["dose_kg_ha"] <= 310
    with pytest.raises(ValueError, match="[Ss]trategi"):
        ymu.fertilizer_doses(zs, 300.0, "inna")
    with pytest.raises(ValueError, match="dodatnia"):
        ymu.fertilizer_doses(zs, 0, "potencjal")


# --------------------------- próby glebowe ---------------------------

def test_parse_soil_csv_srednik_i_przecinek_dziesietny():
    csv = ("Nr;Szerokość;Długość;pH;P2O5;K2O;Mg;Próchnica\n"
           "1;51,101;17,001;6,2;12,5;18,0;5,1;2,10\n"
           "2;51,102;17,003;5,8;8,0;14,5;4,2;1,85\n"
           "3;;;6,0;10,0;;;\n").encode("utf-8")
    out = ymu.parse_soil_csv(csv)
    s = out["samples"]
    assert len(s) == 3 and s[0]["id"] == "1" and s[0]["ph"] == 6.2 and s[0]["p2o5"] == 12.5
    assert s[0]["lat"] == 51.101 and s[2]["lat"] is None and s[2]["k2o"] is None


def test_parse_soil_csv_zamienione_wspolrzedne_i_bledy():
    csv = ("lat,lon,pH\n17.001,51.101,6.5\n").encode("utf-8")
    out = ymu.parse_soil_csv(csv)
    assert out["samples"][0]["lat"] == 51.101 and out["warnings"]
    with pytest.raises(ValueError, match="kolumn"):
        ymu.parse_soil_csv(b"a,b,c\n1,2,3\n")
    with pytest.raises(ValueError, match="nagłówek|wiersz"):
        ymu.parse_soil_csv(b"pH\n")


def test_soil_zone_summary():
    samples = [{"zone": 1, "ph": 6.0, "p2o5": 10, "k2o": None, "mg": 4, "humus": 2},
               {"zone": 1, "ph": 7.0, "p2o5": 20, "k2o": 15, "mg": 6, "humus": None},
               {"zone": None, "ph": 5.0, "p2o5": 1, "k2o": 1, "mg": 1, "humus": 1}]
    zs = ymu.soil_zone_summary(samples)
    assert len(zs) == 1 and zs[0]["zone"] == 1 and zs[0]["n"] == 2
    assert zs[0]["ph"] == 6.5 and zs[0]["k2o"] == 15


# --------------------------- plik siewnika ---------------------------

def test_prescription_shapefile_zip(tmp_path):
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon",
          "coordinates": [[[17.0, 51.1], [17.002, 51.1], [17.002, 51.102], [17.0, 51.102], [17.0, 51.1]]]},
         "properties": {"zone": 2, "label": "90–97%", "rate_kg_ha": 280.0}},
        {"type": "Feature", "geometry": {"type": "Polygon",
          "coordinates": [[[17.002, 51.1], [17.004, 51.1], [17.004, 51.102], [17.002, 51.102], [17.002, 51.1]]]},
         "properties": {"zone": 4, "label": "103–110%", "rate_kg_ha": 320.0}}]}
    out = str(tmp_path / "dawki_shp.zip")
    ymu.prescription_shapefile_zip(gj, out)
    with zipfile.ZipFile(out) as zf:
        names = {n.split(".")[-1] for n in zf.namelist()}
        assert names == {"shp", "shx", "dbf", "prj"}
        zf.extractall(tmp_path / "shp")
    import shapefile
    r = shapefile.Reader(str(tmp_path / "shp" / "dawki_shp"))
    recs = [dict(zip([f[0] for f in r.fields[1:]], rec)) for rec in r.records()]
    assert {rec["RATE"] for rec in recs} == {280.0, 320.0}
    assert len(r.shapes()) == 2


# --------------------------- pełny przebieg + API ---------------------------

@pytest.fixture
def fake_process_api(monkeypatch):
    import core
    import sentinel1
    monkeypatch.setattr(core, "cdse_token", lambda: "t")
    calls = []

    def post(url, payload, headers, timeout=None, refresh_token_fn=None):
        calls.append(payload)
        yr = payload["input"]["data"][0]["dataFilter"]["timeRange"]["from"][:4]
        # 2023: za mało scen (rok "zachmurzony") -> pominięty
        arr = _fake_arr(n=2) if yr == "2023" else _fake_arr()
        return MagicMock(status_code=200, content=_tiff_bytes(arr))
    monkeypatch.setattr(sentinel1, "_post_with_retry", post)
    return calls


@pytest.fixture
def inline_threads(monkeypatch):
    import yield_multi_api as yma

    class T:
        def __init__(self, target=None, args=(), daemon=None):
            self._t, self._a = target, args
        def start(self):
            self._t(*self._a)
    monkeypatch.setattr(yma, "Thread", T)


YEARS = [{"year": 2022, "crop": "kukurydza", "yield_t_ha": 9.5},
         {"year": 2023, "crop": "pszenica", "yield_t_ha": 7.0},
         {"year": 2024, "crop": "rzepak", "yield_t_ha": 3.6},
         {"year": 2025, "crop": "kukurydza", "yield_t_ha": 10.1}]


def test_build_analysis_pomija_zly_rok(tmp_path, monkeypatch, fake_process_api):
    from shapely import wkt
    monkeypatch.setattr(ymu, "ANALYSES_DIR", str(tmp_path))
    stats = ymu.build_analysis(wkt.loads(SQ_WKT), YEARS, 11)
    assert stats["years_ok"] == 3
    skipped = [y for y in stats["years"] if y["status"] == "error"]
    assert len(skipped) == 1 and skipped[0]["year"] == 2023
    d = tmp_path / "11"
    for f in ("strefy.geojson", "strefy.tif", "nakladka.png", "rel_sredni.tif",
              "rok_2022.png", "rel_2022.tif", "rok_2025.png"):
        assert (d / f).exists(), f
    assert not (d / "rok_2023.png").exists()
    assert stats["zones"] and len(stats["bounds"]) == 4 and stats["area_ha"] > 0


def test_build_analysis_za_malo_lat(tmp_path, monkeypatch, fake_process_api):
    from shapely import wkt
    monkeypatch.setattr(ymu, "ANALYSES_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="co najmniej 2"):
        ymu.build_analysis(wkt.loads(SQ_WKT), [{"year": 2023, "crop": "pszenica", "yield_t_ha": 7.0}], 12)


def test_api_analiza_pelny_cykl(app_client, tmp_path, monkeypatch, fake_process_api, inline_threads):
    monkeypatch.setattr(ymu, "ANALYSES_DIR", str(tmp_path))
    r = app_client.post("/api/yield/analysis", json={
        "label": "LENs-07 wielolecie", "geometry_wkt": SQ_WKT, "years": YEARS,
        "fertilizer": {"fert_name": "NPK 6-20-30", "avg_dose_kg_ha": 300, "strategy": "potencjal"}})
    assert r.status_code == 200, r.text
    aid = r.json()["id"]
    lst = app_client.get("/api/yield/analysis").json()
    assert lst[0]["id"] == aid and lst[0]["status"] == "done"
    a = app_client.get(f"/api/yield/analysis/{aid}").json()
    assert a["stats"]["years_ok"] == 3 and a["zones_geojson"]["features"]
    fert = a["stats"]["fertilizers"][0]
    assert fert["fert_name"] == "NPK 6-20-30" and abs(fert["effective_avg_kg_ha"] - 300) <= 5

    # przeliczenie dawek inną strategią
    r = app_client.post(f"/api/yield/analysis/{aid}/fertilizer",
                        json={"fertilizers": [{"avg_dose_kg_ha": 200, "strategy": "wyrownawcza", "rounding_kg": 1}]})
    assert r.status_code == 200
    f2 = r.json()["fertilizers"][0]
    d2 = {z["zone"]: z["dose_kg_ha"] for z in f2["zones"]}
    ks = sorted(d2)
    assert d2[ks[0]] > d2[ks[-1]]

    # próby glebowe (środek pola -> przypisane do strefy)
    csv = ("nr;lat;lon;pH;P2O5;K2O;Mg\n"
           "1;51,1012;17,0012;6,1;11;16;5\n"
           "2;51,1015;17,0035;6,5;14;19;6\n"
           "3;;;5,9;9;13;4\n").encode("utf-8")
    r = app_client.post(f"/api/yield/analysis/{aid}/soil",
                        files={"file": ("proby.csv", csv, "text/csv")})
    assert r.status_code == 200, r.text
    assert r.json()["n_samples"] == 3 and r.json()["zone_summary"]
    a = app_client.get(f"/api/yield/analysis/{aid}").json()
    assert a["soil"]["samples"][0]["zone"] in (1, 2, 3, 4, 5)
    assert a["soil"]["samples"][2]["zone"] is None

    # eksporty
    r = app_client.get(f"/api/yield/analysis/{aid}/file/dawki_1_shp.zip")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    assert app_client.get(f"/api/yield/analysis/{aid}/file/dawki_1.geojson").status_code == 200
    assert app_client.get(f"/api/yield/analysis/{aid}/file/nakladka.png").status_code == 200
    assert app_client.get(f"/api/yield/analysis/{aid}/file/rok_2022.png").status_code == 200
    assert app_client.get(f"/api/yield/analysis/{aid}/file/zle.txt").status_code == 404

    # raport PDF
    r = app_client.get(f"/api/yield/analysis/{aid}/report.pdf")
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert r.content[:5] == b"%PDF-"

    # usunięcie
    assert app_client.delete(f"/api/yield/analysis/{aid}").status_code == 200
    assert not (tmp_path / str(aid)).exists()
    assert app_client.get(f"/api/yield/analysis/{aid}").status_code == 404


def test_api_analiza_walidacja(app_client):
    base = {"geometry_wkt": SQ_WKT}
    r = app_client.post("/api/yield/analysis", json=base | {
        "years": [{"year": 2024, "crop": "kukurydza", "yield_t_ha": 9}]})
    assert r.status_code == 422                                     # < 2 lata
    r = app_client.post("/api/yield/analysis", json=base | {
        "years": [{"year": 2024, "crop": "kukurydza", "yield_t_ha": 9},
                  {"year": 2024, "crop": "pszenica", "yield_t_ha": 7}]})
    assert r.status_code == 422                                     # zdublowany rok
    r = app_client.post("/api/yield/analysis", json={
        "parcel_id": "pole-bez-obrysu",
        "years": [{"year": 2023, "crop": "kukurydza", "yield_t_ha": 9},
                  {"year": 2024, "crop": "pszenica", "yield_t_ha": 7}]})
    assert r.status_code == 422                                     # brak geometrii


# --------------------------- plan nawożenia ---------------------------

def test_sklad_nawozu_z_nazwy():
    pc = ymu.parse_composition
    assert pc("Polifoska 6 (NPK 6-20-30)") == {"n": 6.0, "p2o5": 20.0, "k2o": 30.0}
    assert pc("NPK 6,5-20-30")["n"] == 6.5                         # z okienek N-P-K
    assert pc("Polidap (NP 18-46)") == {"n": 18.0, "p2o5": 46.0, "k2o": 0.0}
    assert pc("Mocznik 46% N") == {"n": 46.0, "p2o5": 0.0, "k2o": 0.0}
    assert pc("Saletra potasowa (13% N + 46% K2O)") == {"n": 13.0, "p2o5": 0.0, "k2o": 46.0}
    assert pc("Korn-Kali (40% K2O + Mg, S, Na)")["k2o"] == 40.0
    assert pc("Wapno węglanowe") is None and pc(None) is None


def test_suma_skladnikow_planu():
    zs = _zones_stats()
    pk = ymu.fertilizer_doses(zs, 300.0, "potencjal") | {"idx": 1, "fert_name": "Polifoska 6 (NPK 6-20-30)"}
    n1 = ymu.fertilizer_doses(zs, 200.0, "potencjal") | {"idx": 2, "fert_name": "Saletra amonowa 34% N"}
    ca = ymu.fertilizer_doses(zs, 1000.0, "wyrownawcza") | {"idx": 3, "fert_name": "Wapno węglanowe"}
    nu = ymu.plan_nutrients([pk, n1, ca])
    assert nu["apps_used"] == [1, 2] and nu["apps_skipped"] == [3]
    z = nu["zones"][0]
    d_pk = next(x for x in pk["zones"] if x["zone"] == z["zone"])["dose_kg_ha"]
    d_n1 = next(x for x in n1["zones"] if x["zone"] == z["zone"])["dose_kg_ha"]
    assert z["n"] == pytest.approx(d_pk * 0.06 + d_n1 * 0.34, abs=0.1)
    assert z["p2o5"] == pytest.approx(d_pk * 0.20, abs=0.1)
    assert nu["field_avg"]["n"] == pytest.approx(300 * 0.06 + 200 * 0.34, abs=2.0)
    assert ymu.plan_nutrients([ca]) is None


def test_nazwa_pliku_zabiegu():
    assert ymu.app_file_stem({"idx": 2, "label": "N1 — ruszenie wegetacji"}) == "02_n1_ruszenie_wegetacji"
    assert ymu.app_file_stem({"idx": 3, "fert_name": "Mocznik 46% N"}) == "03_mocznik_46_n"


def test_api_plan_nawozenia_pliki_per_zabieg_i_pakiet(app_client, tmp_path, monkeypatch,
                                                      fake_process_api, inline_threads):
    monkeypatch.setattr(ymu, "ANALYSES_DIR", str(tmp_path))
    r = app_client.post("/api/yield/analysis", json={"geometry_wkt": SQ_WKT, "years": YEARS})
    aid = r.json()["id"]
    plan = [
        {"label": "PK jesień", "term": "przedsiewnie", "fert_name": "Polifoska 6 (NPK 6-20-30)",
         "avg_dose_kg_ha": 300, "strategy": "wyrownawcza"},
        {"label": "N1 — ruszenie wegetacji", "term": "marzec", "fert_name": "Saletra amonowa 34% N",
         "avg_dose_kg_ha": 200, "strategy": "potencjal"},
        {"label": "N2 — strzelanie w źdźbło", "term": "BBCH 30", "fert_name": "Saletra amonowa 34% N",
         "avg_dose_kg_ha": 150, "strategy": "potencjal", "dose_max_kg_ha": 180},
    ]
    r = app_client.post(f"/api/yield/analysis/{aid}/fertilizer", json={"fertilizers": plan})
    assert r.status_code == 200, r.text
    ferts = r.json()["fertilizers"]
    assert [f["idx"] for f in ferts] == [1, 2, 3]
    assert ferts[1]["label"] == "N1 — ruszenie wegetacji" and ferts[2]["term"] == "BBCH 30"
    assert all(z["dose_kg_ha"] <= 180 for z in ferts[2]["zones"])

    a = app_client.get(f"/api/yield/analysis/{aid}").json()
    assert a["stats"]["nutrients"]["apps_used"] == [1, 2, 3]
    assert [p["label"] for p in a["fertilizer_params"]] == [p["label"] for p in plan]

    # osobne pliki dla każdego zabiegu, warstwa nazwana po zabiegu
    for i in (1, 2, 3):
        rz = app_client.get(f"/api/yield/analysis/{aid}/file/dawki_{i}_shp.zip")
        assert rz.status_code == 200
        names = zipfile.ZipFile(io.BytesIO(rz.content)).namelist()
        assert names and all(n.startswith(f"0{i}_") for n in names)
        gj = app_client.get(f"/api/yield/analysis/{aid}/file/dawki_{i}.geojson").json()
        assert gj["features"][0]["properties"]["application"] == plan[i - 1]["label"]

    # pakiet: raport + folder na każdy zabieg
    r = app_client.get(f"/api/yield/analysis/{aid}/pakiet.zip")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    names = zf.namelist()
    assert "raport.pdf" in names and zf.read("raport.pdf")[:5] == b"%PDF-"
    folders = {n.split("/")[0] for n in names if "/" in n}
    assert folders == {"01_pk_jesien", "02_n1_ruszenie_wegetacji", "03_n2_strzelanie_w_zdzblo"}
    for fo in folders:
        assert {f"{fo}/{fo}.{e}" for e in ("shp", "shx", "dbf", "prj", "geojson")} <= set(names)

    # mniejszy plan -> stare pliki zabiegu 3 znikają
    r = app_client.post(f"/api/yield/analysis/{aid}/fertilizer", json={"fertilizers": plan[:1]})
    assert r.status_code == 200
    assert app_client.get(f"/api/yield/analysis/{aid}/file/dawki_3_shp.zip").status_code == 404


def test_pakiet_bez_planu_409(app_client, tmp_path, monkeypatch, fake_process_api, inline_threads):
    monkeypatch.setattr(ymu, "ANALYSES_DIR", str(tmp_path))
    aid = app_client.post("/api/yield/analysis", json={"geometry_wkt": SQ_WKT, "years": YEARS}).json()["id"]
    assert app_client.get(f"/api/yield/analysis/{aid}/pakiet.zip").status_code == 409


def test_plik_siewnika_pokrywa_cale_pole(tmp_path, monkeypatch, fake_process_api):
    """Test na żywo (3 działki LENs): pas brzegowy 10 m wypadał z pliku SHP —
    na małej działce 36% pola bez dawki. Teraz pas dostaje dawkę średnią,
    a suma kg jest dla całego pola."""
    from shapely import wkt
    from shapely.geometry import shape
    from shapely.ops import unary_union
    import water_geometry as wg
    monkeypatch.setattr(ymu, "ANALYSES_DIR", str(tmp_path))
    geom = wkt.loads(SQ_WKT)
    # z odzyskanym brzegiem: strefy sięgają granicy, plik dalej pokrywa całe pole
    st2 = ymu.build_analysis(geom, YEARS, 22)
    f2 = ymu.fertilizer_doses(st2["zones"], 300.0, "potencjal") | {"idx": 1, "fert_name": "Mocznik 46% N"}
    ymu.add_edge_dose(f2, st2["field_area_ha"])
    g2 = unary_union([shape(ft["geometry"]) for ft in ymu.prescription_geojson(str(tmp_path / "22"), f2)["features"]])
    assert st2["edge"]["added_ha"] > 0 and wg.area_ha(geom.difference(g2)) < 0.05
    monkeypatch.setattr(ymu, "edge_ring", lambda *a: None)          # dalej: pole z pasem bez danych
    stats = ymu.build_analysis(geom, YEARS, 21)
    f = ymu.fertilizer_doses(stats["zones"], 300.0, "potencjal") | {"idx": 1, "fert_name": "Mocznik 46% N"}
    ymu.add_edge_dose(f, stats["field_area_ha"])
    assert f["edge_area_ha"] > 0 and f["edge_dose_kg_ha"] == 300.0
    assert f["field_total_kg"] == pytest.approx(f["total_kg"] + 300.0 * f["edge_area_ha"], abs=1)
    gj = ymu.prescription_geojson(str(tmp_path / "21"), f)
    edge = [ft for ft in gj["features"] if ft["properties"]["zone"] == 0]
    assert len(edge) == 1 and edge[0]["properties"]["rate_kg_ha"] == 300.0
    cover = unary_union([shape(ft["geometry"]) for ft in gj["features"]])
    assert wg.area_ha(geom.difference(cover)) < 0.01                 # całe pole ma dawkę
    out = str(tmp_path / "p.zip")
    ymu.prescription_shapefile_zip(gj, out)
    with zipfile.ZipFile(out) as zf:
        zf.extractall(tmp_path / "shp")
    import shapefile
    recs = shapefile.Reader(str(tmp_path / "shp" / "p")).records()
    assert any(r[0] == 0 and r[2] == 300.0 for r in recs)


def test_shp_orientacja_pierscieni(tmp_path):
    """Test na żywo: poligony w SHP zapisywały się z obwodem przeciwnie do
    ruchu wskazówek zegara (= same dziury wg specyfikacji Shapefile)."""
    import shapefile
    from shapely.geometry import Polygon
    ring_ccw = [[17.0, 51.1], [17.003, 51.1], [17.003, 51.102], [17.0, 51.102], [17.0, 51.1]]   # CCW
    hole_cw = [[17.001, 51.1005], [17.001, 51.101], [17.002, 51.101], [17.002, 51.1005], [17.001, 51.1005]]
    gj = {"type": "FeatureCollection", "features": [{"type": "Feature",
          "geometry": {"type": "Polygon", "coordinates": [ring_ccw, hole_cw]},
          "properties": {"zone": 3, "label": "97–103%", "rate_kg_ha": 300.0, "fert": "Mocznik 46% N"}}]}
    out = str(tmp_path / "o.zip")
    ymu.prescription_shapefile_zip(gj, out)
    with zipfile.ZipFile(out) as zf:
        zf.extractall(tmp_path / "o")
    shp = shapefile.Reader(str(tmp_path / "o" / "o")).shape(0)
    pts, parts = shp.points, list(shp.parts) + [len(shp.points)]
    rings = [pts[parts[i]:parts[i + 1]] for i in range(len(parts) - 1)]
    assert len(rings) == 2
    assert not Polygon(rings[0]).exterior.is_ccw          # obwód: zgodnie z zegarem
    assert Polygon(rings[1]).exterior.is_ccw              # dziura: przeciwnie
    assert shapefile.Reader(str(tmp_path / "o" / "o")).record(0)["PRODUCT"] == "Mocznik 46% N"


# --------------------------- strefy dopasowane do maszyny ---------------------------

def _machine_dir(tmp_path):
    """Sztuczna analiza: pole w strefie 3, przez środek pas strefy 1 szeroki na
    1 piksel (10 m), wysepka strefy 5 2×2 piksele (0,04 ha), duży blok strefy 4;
    ramka 1 piksela bez stref (jak pas brzegowy)."""
    from rasterio.transform import from_bounds
    d = tmp_path / "m"
    d.mkdir()
    h, w = 30, 28
    tr = from_bounds(17.0, 51.1, 17.004, 51.1027, w, h)
    z = np.full((h, w), 3, dtype="uint8")
    z[:, 8] = 1                       # wąski pas 10 m
    z[5:7, 18:20] = 5                 # wysepka 0,04 ha
    z[15:28, 14:26] = 4               # duży blok ~1,5 ha
    z[0, :] = z[-1, :] = z[:, 0] = z[:, -1] = 0
    rel = np.where(z == 1, 0.85, np.where(z == 5, 1.15, np.where(z == 4, 1.06, 1.0))).astype("float32")
    rel[z == 0] = np.nan
    ymu._write_zones_tif(str(d / "strefy.tif"), z, tr)
    ym.write_geotiff(str(d / "rel_sredni.tif"), rel, tr)
    (d / "obrys.wkt").write_text(SQ_WKT, encoding="utf-8")
    return d


def test_strefy_maszyny_usuwaja_drobnice_zaleznie_od_szerokosci(tmp_path):
    d = _machine_dir(tmp_path)
    mz24 = ymu.machine_zones(str(d), 24)
    present24 = {z["zone"] for z in mz24["zones"]}
    assert 1 not in present24 and 5 not in present24        # pas 10 m i 0,04 ha — za małe dla 24 m
    assert {3, 4} <= present24 and mz24["dropped"] == [1, 5]
    mz6 = ymu.machine_zones(str(d), 6)
    assert {1, 3, 4, 5} <= {z["zone"] for z in mz6["zones"]}   # wąska maszyna — zostają
    assert mz6["n_polygons"] > mz24["n_polygons"]
    z4 = next(z for z in mz24["zones"] if z["zone"] == 4)
    assert 1.2 < z4["area_ha"] < 1.8 and z4["mean_rel_pct"] == pytest.approx(106, abs=1.5)


def test_plik_maszyny_pokrywa_pole_bez_szczelin_i_nakladek(tmp_path):
    from shapely import wkt
    from shapely.geometry import shape
    from shapely.ops import unary_union
    import water_geometry as wg
    d = _machine_dir(tmp_path)
    field = wkt.loads(SQ_WKT)
    mz = ymu.machine_zones(str(d), 24)
    f = ymu.fertilizer_doses(mz["zones"], 200.0, "potencjal", rounding=1) | {"idx": 1, "fert_name": "Mocznik 46% N"}
    assert abs(f["effective_avg_kg_ha"] - 200.0) <= 1.0                    # masa na strefach maszyny
    ymu.add_edge_dose(f, wg.area_ha(field))
    gj = ymu.machine_prescription_geojson(str(d), f, mz)
    geoms = [shape(ft["geometry"]) for ft in gj["features"]]
    union = unary_union(geoms)
    assert sum(g.area for g in geoms) == pytest.approx(union.area, rel=1e-6)   # bez nakładek
    assert field.difference(union).area / field.area < 1e-4                  # bez szczelin
    assert union.difference(field).area / field.area < 1e-4                  # nic poza polem
    assert {ft["properties"]["width_m"] for ft in gj["features"]} == {24.0}
    kg = sum(wg.area_ha(g) * ft["properties"]["rate_kg_ha"] for g, ft in zip(geoms, gj["features"]))
    assert kg == pytest.approx(f["field_total_kg"], abs=3)                    # kg z pliku = kg z raportu
    out = str(tmp_path / "m.zip")
    ymu.prescription_shapefile_zip(gj, out)
    with zipfile.ZipFile(out) as zf:
        zf.extractall(tmp_path / "mshp")
    import shapefile
    from shapely.geometry import Polygon
    for shp in shapefile.Reader(str(tmp_path / "mshp" / "m")).shapes():
        first = shp.points[:(list(shp.parts) + [len(shp.points)])[1]]
        assert not Polygon(first).exterior.is_ccw                           # obwód CW (spec. SHP)


def test_strefy_maszyny_walidacja(tmp_path):
    d = _machine_dir(tmp_path)
    with pytest.raises(ValueError, match="zakresem"):
        ymu.machine_zones(str(d), 500)


def test_api_plan_szerokosc_robocza(app_client, tmp_path, monkeypatch, fake_process_api, inline_threads):
    monkeypatch.setattr(ymu, "ANALYSES_DIR", str(tmp_path))
    aid = app_client.post("/api/yield/analysis", json={"geometry_wkt": SQ_WKT, "years": YEARS}).json()["id"]
    plan = [{"label": "PK", "fert_name": "Polifoska 6 (NPK 6-20-30)", "avg_dose_kg_ha": 300,
             "strategy": "wyrownawcza", "working_width_m": 36},
            {"label": "N1", "fert_name": "Saletra amonowa 34% N", "avg_dose_kg_ha": 200,
             "strategy": "potencjal"}]
    r = app_client.post(f"/api/yield/analysis/{aid}/fertilizer", json={"fertilizers": plan})
    assert r.status_code == 200, r.text
    f1, f2 = r.json()["fertilizers"]
    assert f1["working_width_m"] == 36 and f2["working_width_m"] == ymu.DEFAULT_WORKING_WIDTH_M
    for f, target in ((f1, 300), (f2, 200)):
        assert abs(f["effective_avg_kg_ha"] - target) <= 5 and f["n_polygons"] >= 1
    gj = app_client.get(f"/api/yield/analysis/{aid}/file/dawki_1.geojson").json()
    assert {ft["properties"]["width_m"] for ft in gj["features"]} == {36.0}
    a = app_client.get(f"/api/yield/analysis/{aid}").json()
    assert a["fertilizer_params"][0]["working_width_m"] == 36
    r = app_client.post(f"/api/yield/analysis/{aid}/fertilizer",
                        json={"fertilizers": [plan[0] | {"working_width_m": 100}]})
    assert r.status_code == 422
    r = app_client.get(f"/api/yield/analysis/{aid}/report.pdf")
    assert r.status_code == 200 and r.content[:5] == b"%PDF-"


def test_api_wielolecie_gladkie_mapy_lat_i_strefy(app_client, tmp_path, monkeypatch,
                                                  fake_process_api, inline_threads):
    import raster_smooth as rs
    from PIL import Image
    monkeypatch.setattr(ymu, "ANALYSES_DIR", str(tmp_path))
    aid = app_client.post("/api/yield/analysis", json={"geometry_wkt": SQ_WKT, "years": YEARS}).json()["id"]
    a = app_client.get(f"/api/yield/analysis/{aid}").json()
    assert a["zones_view_geojson"]["features"]
    for name in ("nakladka.png", "rok_2022.png", "rok_2025.png"):
        r = app_client.get(f"/api/yield/analysis/{aid}/file/{name}")
        im = Image.open(io.BytesIO(r.content))
        assert r.status_code == 200 and im.info.get("poplon-smooth") == rs.OVERLAY_TAG and im.size[0] > 100
    # stara analiza: pikselowa mapa roku -> przerysowana z rel_2022.tif przy pierwszym podglądzie
    d = tmp_path / str(aid)
    import rasterio
    with rasterio.open(d / "rel_2022.tif") as ds:
        rel = ds.read(1)
    (d / "rok_2022.png").write_bytes(ym.overlay_png(rel, np.isfinite(rel), 1.0))
    im = Image.open(io.BytesIO(app_client.get(f"/api/yield/analysis/{aid}/file/rok_2022.png").content))
    assert im.info.get("poplon-smooth") == rs.OVERLAY_TAG and im.size[0] > rel.shape[1]


# --------------------------- kontrola różnych upraw + przydatność do zmiennej dawki ---------------------------

def test_ocena_przydatnosci_werdykty():
    rng = np.random.default_rng(1)
    h, w = 30, 28
    valid = np.ones((h, w), dtype=bool)
    grad = np.linspace(0.8, 1.2, w)[None, :].repeat(h, 0)
    stable = [grad + rng.normal(0, 0.02, (h, w)) for _ in range(4)]
    s = ymu.vra_suitability(stable, valid)
    assert s["verdict"] == "vra" and s["consistency_r"] > 0.8 and s["contrast_cv_pct"] > 10
    moving = [1 + rng.normal(0, 0.3, (h, w)) for _ in range(4)]          # duże różnice, co roku gdzie indziej
    s = ymu.vra_suitability(moving, valid)
    assert s["verdict"] == "investigate" and s["consistency_r"] < 0.3
    flat = [np.linspace(0.97, 1.03, w)[None, :].repeat(h, 0) + rng.normal(0, 0.005, (h, w)) for _ in range(4)]
    assert ymu.vra_suitability(flat, valid)["verdict"] == "uniform"
    assert ymu.vra_suitability(stable, valid, mixed=True)["verdict"] == "split"
    assert ymu.vra_suitability(stable[:1], valid)["verdict"] == "unknown"


def _pheno(h=30, w=28, strip=False, flip=False):
    """Fenologia: reszta pola ozima (wiosna 0,8 / lato 0,3); pas kol. 20+ jara."""
    sp, su = np.full((h, w), 0.8, "float32"), np.full((h, w), 0.3, "float32")
    if flip:
        sp, su = su.copy(), sp.copy()
    if strip:
        sp[:, 20:], su[:, 20:] = su[:, 20:].copy(), sp[:, 20:].copy()
    return np.stack([sp, su, np.full((h, w), 6, "float32"), np.full((h, w), 6, "float32")])


def test_wykrywanie_innej_uprawy_w_obrysie():
    inside = np.zeros((30, 28), dtype=bool)
    inside[1:-1, 1:-1] = True
    px = 0.01
    ph = {2021: _pheno(strip=True), 2022: _pheno(), 2023: _pheno(strip=True, flip=True), 2024: _pheno(strip=True)}
    mask, info = ymu.detect_mixed_crops(ph, inside, px)
    assert mask is not None and mask[:, 21:27][inside[:, 21:27]].all() and not mask[:, :18].any()
    assert info["years"] == [2021, 2023, 2024] and 1.5 < info["area_ha"] < 2.2
    # jedna uprawa na całym polu (także różna z roku na rok) -> brak alarmu
    assert ymu.detect_mixed_crops({2021: _pheno(), 2022: _pheno(flip=True)}, inside, px)[0] is None
    # pojedyncze odstające piksele (chwasty, chmury) -> brak alarmu
    noisy = {}
    for y in (2021, 2022, 2023):
        a = _pheno()
        a[0, 5, 5], a[0, 15, 9], a[0, 22, 3] = 0.1, 0.1, 0.1
        noisy[y] = a
    assert ymu.detect_mixed_crops(noisy, inside, px)[0] is None


def test_api_inna_uprawa_ocena_i_podzial_pola(app_client, tmp_path, monkeypatch,
                                             fake_process_api, inline_threads):
    from shapely import wkt
    import db
    monkeypatch.setattr(ymu, "ANALYSES_DIR", str(tmp_path))
    monkeypatch.setattr(ymu, "fetch_pheno", lambda geom, year: (_pheno(strip=year != 2022), None, None))
    aid = app_client.post("/api/yield/analysis", json={
        "label": "Pole z pasem", "geometry_wkt": SQ_WKT, "years": YEARS,
        "fertilizers": [{"fert_name": "Mocznik 46% N", "avg_dose_kg_ha": 150, "strategy": "potencjal"}]}).json()["id"]
    a = app_client.get(f"/api/yield/analysis/{aid}").json()
    mx, su = a["stats"]["mixed_crops"], a["stats"]["suitability"]
    assert mx["area_ha"] > 1 and mx["years"] == [2024, 2025] and su["verdict"] == "split"
    assert a["mixed_geojson"]["features"]
    r = app_client.get(f"/api/yield/analysis/{aid}/report.pdf")
    assert r.status_code == 200 and r.content[:5] == b"%PDF-"
    # podział: nowa analiza bez pasa, ten sam płodozmian i plan
    r = app_client.post(f"/api/yield/analysis/{aid}/split")
    assert r.status_code == 200, r.text
    new = app_client.get(f"/api/yield/analysis/{r.json()['id']}").json()
    assert new["status"] == "done" and new["label"].endswith("bez części z inną uprawą")
    assert [y["year"] for y in new["years"]] == [y["year"] for y in YEARS]
    assert new["fertilizer_params"][0]["fert_name"] == "Mocznik 46% N"
    g_new = wkt.loads(db.get_yield_analysis(new["id"])["geometry_wkt"])
    assert g_new.area < 0.85 * wkt.loads(SQ_WKT).area and g_new.bounds[2] < 17.0034
    # analiza bez innej uprawy -> 409 przy podziale
    monkeypatch.setattr(ymu, "fetch_pheno", lambda geom, year: (_pheno(), None, None))
    aid2 = app_client.post("/api/yield/analysis", json={"geometry_wkt": SQ_WKT, "years": YEARS}).json()["id"]
    a2 = app_client.get(f"/api/yield/analysis/{aid2}").json()
    assert "area_ha" not in a2["stats"]["mixed_crops"] and a2["stats"]["suitability"]["verdict"] != "split"
    assert app_client.post(f"/api/yield/analysis/{aid2}/split").status_code == 409


def test_api_kontrola_dla_starej_analizy(app_client, tmp_path, monkeypatch, fake_process_api, inline_threads):
    import db
    monkeypatch.setattr(ymu, "ANALYSES_DIR", str(tmp_path))
    monkeypatch.setattr(ymu, "fetch_pheno", lambda geom, year: (_pheno(), None, None))
    aid = app_client.post("/api/yield/analysis", json={"geometry_wkt": SQ_WKT, "years": YEARS}).json()["id"]
    # stara analiza: bez oceny i bez kontroli upraw w stats
    st = json.loads(db.get_yield_analysis(aid)["stats_json"])
    st.pop("suitability"); st.pop("mixed_crops")
    db.update_yield_analysis(aid, stats_json=json.dumps(st))
    a = app_client.get(f"/api/yield/analysis/{aid}").json()
    assert a["stats"]["suitability"]["verdict"] in ymu.VERDICTS and "mixed_crops" not in a["stats"]
    monkeypatch.setattr(ymu, "fetch_pheno", lambda geom, year: (_pheno(strip=True), None, None))
    r = app_client.post(f"/api/yield/analysis/{aid}/mixed_check")
    assert r.status_code == 200, r.text
    assert r.json()["mixed_crops"]["area_ha"] > 1 and r.json()["suitability"]["verdict"] == "split"
    a = app_client.get(f"/api/yield/analysis/{aid}").json()
    assert a["stats"]["mixed_crops"]["area_ha"] > 1 and a["mixed_geojson"]["features"]


def test_strip_frame_only_for_narrow_fields():
    """Pola wąskie (dł./szer. >= 6) dostają układ pasowy z północą u góry, zwykłe — nie."""
    import math
    import yield_report as yr
    from shapely.geometry import box
    mlat, mlon = 111320.0, 111320.0 * math.cos(math.radians(52))
    fld = lambda w, h: {"geometry_wkt": box(18, 52, 18 + w / mlon, 52 + h / mlat).wkt}
    fr = yr._strip_frame(fld(60, 1000))
    assert fr["ns"] and fr["u"][1] < -0.99 and abs(fr["L"] - 1000) < 5 and abs(fr["W"] - 60) < 2
    ew = yr._strip_frame(fld(1000, 60))
    assert not ew["ns"] and ew["u"][0] > 0.99
    assert yr._strip_frame(fld(200, 300)) is None
    assert yr._strip_frame({"geometry_wkt": None}) is None


def test_strip_blocks_find_weak_stretch(tmp_path):
    """Pas 1000 × 60 m ze słabym odcinkiem 400–600 m: jeden odcinek SŁABE
    we właściwym miejscu, a odcinki pokrywają całe pole bez przerw."""
    import math
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import box
    import yield_report as yr
    mlat, mlon = 111320.0, 111320.0 * math.cos(math.radians(52))
    tr = from_origin(18.0, 52.0 + 1000 / mlat, 10 / mlon, 10 / mlat)
    a = np.full((100, 6), 1.05, "float32")
    a[40:60] = 0.80
    a += np.random.default_rng(0).normal(0, 0.02, a.shape).astype("float32")
    a[:, 0] = a[:, -1] = np.nan
    for f in ("rel_sredni.tif", "rel_2025.tif"):
        with rasterio.open(tmp_path / f, "w", driver="GTiff", height=100, width=6, count=1,
                           dtype="float32", crs="EPSG:4326", transform=tr, nodata=float("nan")) as ds:
            ds.write(a, 1)
    an = {"geometry_wkt": box(18.0, 52.0, 18.0 + 60 / mlon, 52.0 + 1000 / mlat).wkt,
          "stats": {"years": [{"year": 2025, "status": "ok"}]}}
    blocks, yrs = yr.strip_blocks(str(tmp_path), an)
    weak = [b for b in blocks if b["cls"] == 0]
    assert len(weak) == 1 and abs(weak[0]["from_m"] - 400) <= 26 and abs(weak[0]["to_m"] - 600) <= 26
    assert blocks[0]["from_m"] == 0 and all(x["to_m"] == y["from_m"] for x, y in zip(blocks, blocks[1:]))
    assert abs(sum(b["area_ha"] for b in blocks) - 6.0) < 0.05
    assert abs(weak[0]["years"][2025] - 80) < 3


def _edge_case(shift):
    """Pole 60 × 400 m; połowa słabsza; brzeg przesunięty o `shift`."""
    import math
    import numpy as np
    from rasterio.transform import from_origin
    from shapely.geometry import box
    import yield_mvi as ym
    mlat, mlon = 111320.0, 111320.0 * math.cos(math.radians(52))
    tr = from_origin(18.0, 52.0 + 400 / mlat, 10 / mlon, 10 / mlat)
    geom = box(18.0, 52.0, 18.0 + 60 / mlon, 52.0 + 400 / mlat)
    truth = np.full((40, 6), 0.30, "float32"); truth[20:] = 0.20
    inside = np.zeros((40, 6), bool); inside[1:-1, 1:-1] = True
    mvi = np.where(inside, truth, truth + shift)
    arr = np.stack([mvi, mvi, mvi, np.full_like(mvi, 8)])
    return geom, tr, arr, inside, truth


def test_edge_pixels_are_levelled_and_added():
    import numpy as np
    geom, tr, arr, inside, truth = _edge_case(-0.03)
    ring = ymu.edge_ring(geom, inside, tr)
    assert len(ring["ring"]) == 40 * 6 - inside.sum()        # wszystkie piksele brzegu w całości w polu
    r = ymu.year_rel(arr, inside)
    info = ymu.apply_edge(r, arr, ring)
    assert info["added_px"] > 60 and info["dropped_sides"] == 0 and info["level_pct"] < 95
    rel = truth / truth[inside].mean()
    e = r["valid"] & ~inside
    assert np.abs(r["rel"][e] - rel[e]).max() < 0.12         # poziom wyrównany...
    w = r["rel"][:, 0]
    assert np.nanmean(w[2:18]) - np.nanmean(w[22:38]) > 0.3  # ...a różnica wzdłuż pola zostaje


def test_edge_side_dropped_when_neighbour_dominates():
    geom, tr, arr, inside, truth = _edge_case(-0.15)
    r = ymu.year_rel(arr, inside)
    info = ymu.apply_edge(r, arr, ymu.edge_ring(geom, inside, tr))
    assert info["added_px"] == 0 and info["dropped_sides"] == 2   # krótkie końce mają < EDGE_MIN_PX pikseli
    assert not (r["valid"] & ~inside).any()


def test_edge_partial_pixels_never_used():
    """Obrys przesunięty o pół piksela: kolumny skrajne tylko częściowo w polu."""
    from shapely.affinity import translate
    geom, tr, arr, inside, truth = _edge_case(0.0)
    ring = ymu.edge_ring(translate(geom, xoff=tr.a / 2), inside, tr)
    assert ring is None or not (ring["ring"][:, 1] == 0).any()
