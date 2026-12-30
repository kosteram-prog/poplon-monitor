"""Mapa glebowo-rolnicza (trafficability/soilmap_pl.py) — bez sieci."""
import io
import zipfile

import numpy as np
import pytest

from trafficability import soilmap_pl as sp

GML = b"""<?xml version="1.0" encoding="utf-8"?>
<SpatialDataSet xmlns:gml="http://www.opengis.net/gml/3.2" xmlns:so="http://inspire.ec.europa.eu/schemas/so/3.0rc3">
 <member><so:SoilBody gml:id="a"><so:geometry><gml:MultiSurface><gml:surfaceMember>
  <gml:Polygon srsName="urn:ogc:def:crs:EPSG::4258"><gml:exterior><gml:LinearRing>
   <gml:posList srsDimension="2">52.70 23.80 52.70 23.83 52.74 23.83 52.74 23.80 52.70 23.80</gml:posList>
  </gml:LinearRing></gml:exterior></gml:Polygon></gml:surfaceMember></gml:MultiSurface></so:geometry>
  <so:soilBodyLabel>3z</so:soilBodyLabel></so:SoilBody></member>
 <member><so:SoilBody gml:id="b"><so:geometry><gml:MultiSurface><gml:surfaceMember>
  <gml:Polygon srsName="urn:ogc:def:crs:EPSG::4258"><gml:exterior><gml:LinearRing>
   <gml:posList srsDimension="2">52.70 23.83 52.70 23.86 52.74 23.86 52.74 23.83 52.70 23.83</gml:posList>
  </gml:LinearRing></gml:exterior></gml:Polygon></gml:surfaceMember></gml:MultiSurface></so:geometry>
  <so:soilBodyLabel>6</so:soilBodyLabel></so:SoilBody></member>
 <member><so:SoilBody gml:id="c"><so:geometry><gml:MultiSurface><gml:surfaceMember>
  <gml:Polygon srsName="urn:ogc:def:crs:EPSG::4258"><gml:exterior><gml:LinearRing>
   <gml:posList srsDimension="2">50.0 20.0 50.0 20.1 50.1 20.1 50.1 20.0 50.0 20.0</gml:posList>
  </gml:LinearRing></gml:exterior></gml:Polygon></gml:surfaceMember></gml:MultiSurface></so:geometry>
  <so:soilBodyLabel>Ls</so:soilBodyLabel></so:SoilBody></member>
</SpatialDataSet>"""
BBOX = (23.80, 52.70, 23.86, 52.74)


def test_parse_lat_lon_order_and_bbox_filter():
    f = sp.parse_soilbody(GML, BBOX)
    assert [k for _, k in f] == ["3z", "6"]
    minx, miny, maxx, maxy = f[0][0].bounds
    assert (round(minx, 2), round(miny, 2), round(maxx, 2)) == (23.80, 52.70, 23.83)
    assert len(sp.parse_soilbody(GML)) == 3


def test_feature_cache_roundtrip(tmp_path):
    f = sp.parse_soilbody(GML, BBOX)
    sp.save_features(f, str(tmp_path / "x.geojson.gz"))
    g = sp.load_features(str(tmp_path / "x.geojson.gz"))
    assert [k for _, k in g] == ["3z", "6"] and g[0][0].equals_exact(f[0][0], 1e-9)


def test_counties_and_packages_parsing():
    calls = []

    def get(url, params):
        calls.append(params["xy"])
        return "0\npowiat hajnowski|podlaskie\n" if float(params["xy"].split(",")[0]) < 23.85 else "0\npowiat bielski|podlaskie\n"
    assert sp.counties_for_bbox(BBOX, n=2, get=get) == {("powiat hajnowski", "podlaskie"), ("powiat bielski", "podlaskie")}
    atom = ('<link href="http://x/download/?fileId=1&amp;name=podlaskie_25k.zip" length="10" rel="section"/>'
            '<link href="http://x/download/?fileId=2&amp;name=swietorzyskie_25k.zip" length="5" rel="section"/>'
            '<link href="http://x/download/?fileId=3&amp;name=dolnoslaskie_25k.zip" length="7"/>'
            '<link href="http://x/download/?fileId=4&amp;name=dolnoslaskie_5k.zip" length="9"/>')
    pk = sp.atom_packages(get=lambda url: atom)
    assert pk[0] == ("podlaskie_25k.zip", "http://x/download/?fileId=1&name=podlaskie_25k.zip", 10)
    assert sp.pick_package("podlaskie", pk)[0] == "podlaskie_25k.zip"
    assert sp.pick_package("świętokrzyskie", pk)[0] == "swietorzyskie_25k.zip"
    assert sp.pick_package("dolnośląskie", pk)[0] == "dolnoslaskie_5k.zip"
    assert sp.pick_package("lubelskie", pk) is None


def test_county_gml_from_nested_zip(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("hajnowski/SoilBody_XSLT.gml", GML)
    p = tmp_path / "podlaskie_25k.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("podlaskie/hajnowski.zip", inner.getvalue())
        z.writestr("podlaskie/bielski.zip", b"x")
    assert sp.county_gml(str(p), "powiat hajnowski") == GML


def test_rasterize_and_merge_organic_by_radar():
    f = sp.parse_soilbody(GML, BBOX)
    from pyproj import Transformer
    t = Transformer.from_crs(4326, 32634, always_xy=True)
    x0, y0 = t.transform(23.80, 52.70)
    x1, y1 = t.transform(23.86, 52.74)
    bbox = (x0, y0, x1, y1)
    lab = sp.rasterize(f, bbox, 32634, (20, 40))
    assert lab[10, 2] == "3z" and lab[10, 37] == "6"
    grid = {k: np.full((20, 40), v, np.float32) for k, v in (("sand_pct", 50.0), ("clay_pct", 10.0), ("om_pct", 2.0))}
    leaf = np.zeros((20, 40), np.float32)
    leaf[:, :10] = 2.0                               # wiosenne podtopienia w zachodniej części 3z
    out, used = sp.merge_with_grid(lab, grid, leaf)
    assert used[10, 2] and used[10, 37]
    assert out["om_pct"][10, 2] == 40.0 and out["sand_pct"][10, 37] == 82.0
    assert out["om_pct"][10, 15] == sp.KOMPLEKS_SOIL["3z"][2]           # 3z bez podtopień: piasek
    assert grid["sand_pct"][10, 37] == 50.0                               # wejście nietknięte


def test_rar_fallback_tools(monkeypatch, tmp_path):
    import builtins
    import os as _os
    import shutil
    import subprocess
    import sys
    real_import = builtins.__import__

    def no_unrar(name, *a, **k):
        if name.startswith("unrar"):
            raise ImportError(name)
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_unrar)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(shutil, "which", lambda t: {"tar": "C:/Windows/System32/tar.exe", "7z": "7z"}.get(t))
    calls = []

    def run(cmd, **kw):
        calls.append(cmd[0])
        if cmd[0].endswith("tar.exe"):
            raise subprocess.CalledProcessError(1, cmd)          # tar bez RAR
        out = next(c[2:] for c in cmd if c.startswith("-o"))
        _os.makedirs(_os.path.join(out, "hajnowski"), exist_ok=True)
        with open(_os.path.join(out, "hajnowski", "SoilBody_XSLT.gml"), "wb") as fh:
            fh.write(GML)
    monkeypatch.setattr(subprocess, "run", run)
    assert sp._rar_soilbody(b"Rar!") == GML and calls == ["C:/Windows/System32/tar.exe", "7z"]
    monkeypatch.setattr(shutil, "which", lambda t: None)
    with pytest.raises(RuntimeError, match="7-Zip"):
        sp._rar_soilbody(b"Rar!")


def test_county_gml_single_voivodeship_member(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("woj/SoilBody_XSLT.gml", GML)
    p = tmp_path / "wielkopolskie_5k.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("wielkopolskie/wielkopolskie.zip", inner.getvalue())
    assert sp.county_gml(str(p), "powiat rawicki") == GML
