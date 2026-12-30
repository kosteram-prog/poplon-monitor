"""Drogi BDOT10k uzupełniające OSM (trafficability/roads.py) — bez sieci."""
import io
import json
import os
import zipfile

import numpy as np
import pytest

from trafficability import area, forest_lines as fl, roads
from tests.test_trafficability_area import tmp_dir  # noqa: F401  (fixture autouse)
from tests.test_trafficability_fieldwork import _setup


def _shp_zip(aid, tmp_path, rows):
    """ZIP jak z GUGiK z warstwą OT_SKDR_L: rows = [(kolumna px, nawierzchnia, kategoria istnienia)]."""
    import shapefile
    from pyproj import Transformer
    m = area.load(aid)
    x0, y0, x1, y1 = m["bbox"]
    t = Transformer.from_crs(m["epsg"], 2180, always_xy=True)
    base = str(tmp_path / "skdr")
    w = shapefile.Writer(base, shapeType=shapefile.POLYLINE, encoding="utf-8")
    w.field("MATE_NAWIE", "C", 40); w.field("KAT_ISTNIE", "C", 20)
    for col, mat, kat in rows:
        x = x0 + (col + .5) * 20
        w.line([[list(t.transform(x, y0 + 30)), list(t.transform(x, y1 - 30))]])
        w.record(mat, kat)
    w.close()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for ext in ("shp", "shx", "dbf"):
            z.write(f"{base}.{ext}", f"2005_SHP/PL.PZGiK.335.BDOT10k.2005__OT_SKDR_L.{ext}")
        z.writestr("2005_SHP/PL.PZGiK.335.BDOT10k.2005__OT_BUBD_A.shp", b"x")
    return buf.getvalue()


def test_counties_parse():
    answers = iter(["0\n2005|x\n", "0\n2005\n", "-1 błąd\n", "0\n2010\n"] + ["0\n2005\n"] * 5)
    assert roads.bdot_counties((23.0, 52.0, 23.1, 52.1), get=lambda u, p: next(answers)) == {"2005", "2010"}


def test_fetch_merge_and_reflag(monkeypatch, tmp_path):
    aid, scene, pts, _ = _setup(monkeypatch)
    d = area._dir(aid)
    shape = np.load(os.path.join(d, "forest.npy")).shape
    osm = np.zeros(shape, np.uint8); osm[:, 5] = 2; osm[:, 9] = 1
    np.savez_compressed(os.path.join(d, "drogi.npz"), road=osm, bridge=np.zeros(shape, bool),
                        maxweight=np.zeros(shape, np.float32), water=np.zeros(shape, np.uint8))
    data = _shp_zip(aid, tmp_path, [(5, "żwir", "eksploatowany"), (9, "grunt naturalny", "eksploatowany"),
                                    (20, "grunt naturalny", "eksploatowany"), (30, "nieznana", "eksploatowany"),
                                    (40, "masa bitumiczna", "nieczynny")])
    got = []
    ter = roads.bdot_fetch(aid, get_county=lambda u, p: "0\n2005\n", download=lambda url: got.append(url) or data)
    assert ter == ["2005"] and got == ["https://opendata.geoportal.gov.pl/bdot10k/schemat2021/SHP/20/2005_SHP.zip"]
    assert [os.path.basename(f) for f in roads.bdot_files(aid)] == ["PL.PZGiK.335.BDOT10k.2005__OT_SKDR_L.shp"]
    roads.bdot_fetch(aid, get_county=lambda u, p: "0\n2005\n", download=lambda url: got.append(url) or data)
    assert len(got) == 1                                          # powiat już pobrany
    lay = roads.ensure(aid)                                       # dołożenie do zapisanych dróg OSM
    r = lay["road"]
    mid = shape[0] // 2
    assert r[mid, 5] == 3                     # OSM gruntowa + BDOT żwir -> szutrowa (lepsza wygrywa)
    assert r[mid, 9] == 1                     # OSM utwardzona zostaje
    assert r[mid, 20] == 2 and r[mid, 30] == 2   # nowe gruntowe (nieznana nawierzchnia = gruntowa)
    assert r[mid, 40] == 0                    # nieczynna pomijana
    assert (lay["road_osm"] == osm).all() and lay["road_bdot"][mid, 20] == 2
    assert "road_osm" in np.load(os.path.join(d, "drogi.npz")).files and roads.tag(aid).startswith("d")
    assert (roads.ensure(aid)["road"] == r).all()                # z pliku, bez ponownego łączenia


def test_forest_line_flag_follows_roads(monkeypatch, tmp_path):
    from tests.test_trafficability_forest_lines import _fake_get, _squares
    aid, scene, pts, _ = _setup(monkeypatch)
    d = area._dir(aid)
    m = area.load(aid)
    shape = np.load(os.path.join(d, "forest.npy")).shape
    np.savez_compressed(os.path.join(d, "drogi.npz"), road=np.zeros(shape, np.uint8), bridge=np.zeros(shape, bool),
                        maxweight=np.zeros(shape, np.float32), water=np.zeros(shape, np.uint8))
    feats, cx, cy, s = _squares(aid)
    z = fl.fetch(aid, get=_fake_get(feats))
    assert z["features"][0]["properties"]["nowa"] and fl.mask(aid).sum() > 0
    from pyproj import Transformer
    x, _ = Transformer.from_crs(2180, m["epsg"], always_xy=True).transform(cx, cy)
    col = int((x - m["bbox"][0]) / 20)
    data = _shp_zip(aid, tmp_path, [(col, "grunt naturalny", "eksploatowany")])
    import time
    time.sleep(1.1)                                               # nowszy znacznik czasu drogi.npz
    roads.bdot_fetch(aid, get_county=lambda u, p: "0\n2005\n", download=lambda url: data)
    roads.ensure(aid)
    assert fl.geojson(aid)["features"] == []                     # linia ma już drogę (BDOT)
    assert fl.mask(aid).sum() == 0 and fl.points(aid) == []
