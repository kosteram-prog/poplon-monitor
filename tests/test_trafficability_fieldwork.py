"""Pomiary w terenie i kalibracja (trafficability/fieldwork.py) — bez sieci."""
import json
import os
from datetime import date, timedelta

import numpy as np
import pytest

from trafficability import area, daily, fieldwork as fw, mobility
from tests.test_trafficability_area import _analysed_area, tmp_dir  # noqa: F401  (fixture autouse)


def _setup(monkeypatch, rain_every=4):
    aid, weather = _analysed_area(monkeypatch, rain_every)
    scene = date.fromisoformat(area.load(aid)["summary"]["ostatnia_scena"])
    daily.build(aid, 2, today=scene, weather=weather(0, 0, scene, scene, 2), frost_days={})
    m = area.load(aid)
    forest = np.load(os.path.join(area._dir(aid), "forest.npy"))
    from pyproj import Transformer
    tw = Transformer.from_crs(m["epsg"], 4326, always_xy=True)
    x0, y0, x1, y1 = m["bbox"]
    open_px = [tuple(p) for p in np.argwhere(~forest)[:: max(1, (~forest).sum() // 40)]][:30]

    def ll(r, c):
        lon, lat = tw.transform(x0 + (c + .5) * 20, y1 - (r + .5) * 20)
        return lat, lon
    return aid, scene, [ll(*p) for p in open_px], weather


def test_add_validates_and_predicts(monkeypatch):
    aid, scene, pts, _ = _setup(monkeypatch)
    lat, lon = pts[0]
    r = fw.add(aid, {"rodzaj": "penetrometr", "lat": lat, "lon": lon, "dzien": scene.isoformat(),
                     "jednostka": "MPa", "odczyty": "1,2 1,4; 1,3"})
    assert r["ci_psi"] == pytest.approx(1.3 * 1000 / 6.895, rel=1e-3) and r["mapa"]["zrodlo"] == "mapa dzienna"
    assert r["mapa"]["rci"] > 0
    d2 = fw.add(aid, {"rodzaj": "przejazd", "lat": lat, "lon": lon, "dzien": scene.isoformat(), "pojazd": "osobowy",
                      "wynik": "zakopal"}, photo=b"\xff\xd8x", photo_ext=".jpg")
    assert d2["zdjecie"].endswith(".jpg") and len(fw.load(aid)) == 2
    for bad in ({"rodzaj": "x"}, {"rodzaj": "przejazd", "lat": 10, "lon": 10},
                {"rodzaj": "przejazd", "lat": lat, "lon": lon, "pojazd": "czolg", "wynik": "zakopal"},
                {"rodzaj": "penetrometr", "lat": lat, "lon": lon, "odczyty": "-1"}):
        with pytest.raises((ValueError, KeyError)):
            fw.add(aid, bad)
    assert fw.delete(aid, d2["id"]) and not fw.delete(aid, "brak") and len(fw.load(aid)) == 1
    assert "ci_psi" in fw.csv_rows(aid).splitlines()[0]


def test_scene_fallback_when_no_daily_map(monkeypatch):
    aid, scene, pts, _ = _setup(monkeypatch)
    lat, lon = pts[1]
    scenes = sorted(os.listdir(os.path.join(area._dir(aid), "scenes")))
    older = date.fromisoformat(scenes[len(scenes) // 2][:10])
    p = fw.raw_rci_at(aid, older + timedelta(days=1), lat, lon)
    assert p and p["zrodlo"].startswith("scena radaru") and p["rci"] > 0
    assert fw.raw_rci_at(aid, older + timedelta(days=200 * 365), lat, lon) is None


def test_proposal_from_penetrometer_and_apply(monkeypatch):
    aid, scene, pts, _ = _setup(monkeypatch, rain_every=1)
    used = 0
    for i, (lat, lon) in enumerate(pts):
        pred = fw.raw_rci_at(aid, scene, lat, lon)["rci"]
        if pred >= 290 or used >= 12:
            continue
        used += 1
        ci_psi = pred * 2.0 / fw.REMOLDING_INDEX * (1.1 if i % 2 else 0.9)     # teren 2x mocniejszy niż mapa
        fw.add(aid, {"rodzaj": "penetrometr", "lat": lat, "lon": lon, "dzien": scene.isoformat(),
                     "jednostka": "psi", "odczyty": [ci_psi]})
    p = fw.proposal(aid)
    assert used >= 10 and p["gotowe"] and 1.7 < p["proponowany_mnoznik"] < 2.3 and "penetrometru" in p["uzasadnienie"]
    assert p["po"]["penetrometr"]["mediana_bledu_x"] < p["przed"]["penetrometr"]["mediana_bledu_x"]
    lat0, lon0 = pts[0]
    raw_before = fw.raw_rci_at(aid, scene, lat0, lon0)["rci"]
    k = fw.apply(aid, p["proponowany_mnoznik"])
    assert k["mnoznik_rci"] == pytest.approx(p["proponowany_mnoznik"], abs=1e-3)
    # mapa dzienna jest teraz skalibrowana, ale wartość „surowa” do kalibracji się nie zmienia
    assert fw.raw_rci_at(aid, scene, lat0, lon0)["rci"] == pytest.approx(raw_before, rel=2e-3)
    assert daily.load_meta(aid)["mnoznik_rci"] == pytest.approx(k["mnoznik_rci"])
    fw.apply(aid, None)
    assert fw.calibration_scale(aid) == 1.0


def test_scale_from_drives():
    rows = []
    for rci, cat, wynik in ((40, "osobowy", "zakopal"), (55, "osobowy", "zakopal"), (70, "osobowy", "z_trudem"),
                            (120, "osobowy", "przejechal"), (45, "terenowy", "z_trudem")):
        rows.append({"rodzaj": "przejazd", "pojazd": cat, "wynik": wynik, "mapa": {"rci": rci}})
    s = fw.scale_from_drives(rows)
    assert s["bledy"] == 0 and s["zakres_rownie_dobrych"][0] <= s["mnoznik"] <= s["zakres_rownie_dobrych"][1]
    assert fw.drive_agreement(rows, s["mnoznik"])["zgodne_pct"] == 100
    assert fw.scale_from_drives(rows[:2]) is None


def test_api_measurements(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from trafficability import api
    aid, scene, pts, _ = _setup(monkeypatch)
    app = FastAPI(); app.include_router(api.router); c = TestClient(app)
    lat, lon = pts[2]
    rec = {"rodzaj": "przejazd", "lat": lat, "lon": lon, "dzien": scene.isoformat(), "pojazd": "terenowy", "wynik": "przejechal"}
    r = c.post(f"/api/teren/obszary/{aid}/pomiary", data={"dane": json.dumps(rec)},
               files={"zdjecie": ("a.jpg", b"\xff\xd8abc", "image/jpeg")})
    assert r.status_code == 200, r.text
    pid = r.json()["id"]
    assert c.get(f"/api/teren/obszary/{aid}/pomiary/{pid}/zdjecie").content == b"\xff\xd8abc"
    assert c.post(f"/api/teren/obszary/{aid}/pomiary", data={"dane": "{zly"}).status_code == 422
    assert c.get(f"/api/teren/obszary/{aid}/pomiary").json()[0]["id"] == pid
    assert c.get(f"/api/teren/obszary/{aid}/kalibracja").json()["pomiarow"] == 1
    assert c.get(f"/api/teren/obszary/{aid}/pomiary.csv").text.startswith("id;")
    assert c.post(f"/api/teren/obszary/{aid}/kalibracja", json={"mnoznik": 9}).status_code == 422
    assert c.delete(f"/api/teren/obszary/{aid}/pomiary/{pid}").json() == {"ok": True}


def test_forest_and_capped_points_excluded():
    rows = [{"rodzaj": "przejazd", "pojazd": "osobowy", "wynik": "zakopal", "mapa": {"rci": 40, "las": True}},
            {"rodzaj": "przejazd", "pojazd": "osobowy", "wynik": "zakopal", "mapa": {"rci": 40, "las": False}, "zamarzniete": True},
            {"rodzaj": "penetrometr", "ci_psi": 200, "mapa": {"rci": 300.0, "las": False}},
            {"rodzaj": "penetrometr", "ci_psi": 200, "mapa": {"rci": 100.0, "las": False}}]
    assert fw._drive_rows(rows) == [] and len(fw._pen_rows(rows)) == 1
