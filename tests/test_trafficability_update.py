"""Codzienna aktualizacja obszarów (trafficability/update.py) — bez sieci."""
import json
import os
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from trafficability import area, daily, update
from tests.test_trafficability_area import _analysed_area, tmp_dir  # noqa: F401


def _with_catalog(monkeypatch):
    aid, weather = _analysed_area(monkeypatch)
    d = area._dir(aid)
    files = sorted(os.listdir(os.path.join(d, "scenes")))
    cat = [{"datetime": f[:10] + "T16:10:00", "orbit_state": "ascending", "usable": True, "temp_c": 5.0, "snow_m": 0.0}
           for f in files]
    json.dump(cat, open(os.path.join(d, "catalog.json"), "w"))
    area.update(aid, relative_orbit=131)
    return aid, weather, date.fromisoformat(files[-1][:10])


def test_new_scenes_appends_only_matching_orbit(monkeypatch):
    aid, _, last = _with_catalog(monkeypatch)
    shape = np.load(os.path.join(area._dir(aid), "forest.npy")).shape
    t1, t2 = datetime.combine(last + timedelta(days=6), datetime.min.time()), datetime.combine(last + timedelta(days=12), datetime.min.time())
    cat_fn = lambda bbox, a, b, tok: [{"datetime": t1, "relative_orbit": 131, "orbit_state": "ascending"},
                                       {"datetime": t2, "relative_orbit": 58, "orbit_state": "descending"}]
    fetch_fn = lambda bbox, epsg, when, st, tok: (np.full(shape, -12.0), np.full(shape, -18.0), np.ones(shape, bool))
    flags_fn = lambda lat, lon, dts: [{"temp_c": 4.0, "snow_m": 0.0, "usable": True} for _ in dts]
    added = update.new_scenes(aid, last + timedelta(days=20), token="x", catalog_fn=cat_fn, fetch_fn=fetch_fn, flags_fn=flags_fn)
    assert [a["datetime"][:10] for a in added] == [t1.date().isoformat()]
    cat = json.load(open(os.path.join(area._dir(aid), "catalog.json")))
    assert cat[-1]["datetime"][:10] == t1.date().isoformat()
    assert os.path.exists(os.path.join(area._dir(aid), "scenes", f"{t1.date()}.npz"))
    assert update.new_scenes(aid, t1.date() + timedelta(days=1), token="x", catalog_fn=cat_fn) == []


def test_compare_alerts():
    def meta(vals, frost=None):
        return {"days": [{"date": f"2026-12-1{i}", "frost": frost if i == 1 else None,
                          "stats": {"osobowy": {"NO-GO": v}, "terenowy": {"NO-GO": 10}}} for i, v in enumerate(vals)]}
    prev = meta([20, 30, 30, 30])
    new = meta([25, 60, 30, 30], frost="roztopy")
    al = update.compare(prev, new)
    assert {"dzien": "2026-12-11", "pojazd": "osobowy", "typ": "wzrost_nogo", "przed": 30, "teraz": 60} in al
    assert any(a["typ"] == "roztopy" for a in al) and len(al) == 2
    assert update.compare(None, new) == [{"dzien": "2026-12-11", "typ": "roztopy"}]


def test_update_area_rebuilds_and_records(monkeypatch):
    aid, weather, last = _with_catalog(monkeypatch)
    calls = {"analyse": 0}
    monkeypatch.setattr(update, "new_scenes", lambda a, today=None, **kw: [{"datetime": "x", "usable": True}])
    real_analyse = area.analyse
    monkeypatch.setattr(area, "analyse", lambda a, c, t=None: calls.__setitem__("analyse", calls["analyse"] + 1) or real_analyse(a, c, t))
    monkeypatch.setattr(daily, "build", lambda a, days=10, today=None, **kw: {"days": [
        {"date": "2026-12-11", "stats": {"osobowy": {"NO-GO": 80}}, "frost": None}]})
    monkeypatch.setattr(daily, "load_meta", lambda a: {"days": [{"date": "2026-12-11", "stats": {"osobowy": {"NO-GO": 40}}}]})
    sent = []
    monkeypatch.setattr(update, "_email", lambda name, al: sent.append(al) or True)
    r = update.update_area(aid)
    assert r["nowe_sceny"] == 1 and r["przeliczono_archiwum"] and calls["analyse"] == 1
    assert r["alerty"][0]["teraz"] == 80 and sent and r["mail"]
    m = area.load(aid)
    assert m["alerty"][0]["pojazd"] == "osobowy" and m["ostatnia_aktualizacja"]["nowe_sceny"] == 1
    # bez nowych scen: tylko mapy dzienne, bez ponownej analizy archiwum
    monkeypatch.setattr(update, "new_scenes", lambda a, today=None, **kw: [])
    r2 = update.update_area(aid)
    assert r2["nowe_sceny"] == 0 and not r2["przeliczono_archiwum"] and calls["analyse"] == 1


def test_update_all_skips_unfinished(monkeypatch):
    aid, _, _ = _with_catalog(monkeypatch)
    other = area.create("inny", "POLYGON((23.80 52.70,23.86 52.70,23.86 52.74,23.80 52.74,23.80 52.70))")
    seen = []
    monkeypatch.setattr(update, "update_area", lambda a, today=None: seen.append(a) or {"obszar": a})
    update.update_all()
    assert seen == [aid] and other["id"] not in seen
