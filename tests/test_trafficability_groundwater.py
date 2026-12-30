"""Model płytkiej wody gruntowej (trafficability/groundwater.py)."""
from datetime import date, timedelta

import numpy as np

from trafficability import groundwater as G


def _wx(n, p=0.0, et0=1.0, t=8.0, start=date(2024, 1, 1)):
    return [{"date": start + timedelta(days=i), "precip_mm": p, "et0_mm": et0, "tmean_c": t} for i in range(n)]


def test_valley_floor_shallower_than_upland():
    o = G.run(_wx(400, p=2.0, et0=1.2), [0.0, 0.5, 3.0], [True, False, False])
    d = o["d"][-1]
    assert d[0] < d[1] < d[2]


def test_drought_lowers_water_table():
    wet = G.run(_wx(200, p=3.0, et0=0.5), [0.2], [True])
    dry = G.run(_wx(120, p=0.0, et0=4.0), [0.2], [True], state=wet["state"])
    assert dry["d"][-1, 0] > wet["d"][-1, 0] + 0.2


def test_snow_stores_then_melt_recharges():
    cold = _wx(60, p=3.0, et0=0.0, t=-5.0)
    thaw = _wx(20, p=0.0, et0=0.5, t=8.0, start=date(2024, 3, 1))
    o = G.run(cold + thaw, [0.3], [False], {"tau": 300.0})
    d_cold_end, d_after = o["d"][59, 0], o["d"][-1, 0]
    assert d_after < d_cold_end - 0.3          # roztopy podnoszą zwierciadło


def test_high_river_floods_low_valley_only():
    wx = _wx(60, p=1.0, et0=1.0)
    st = np.full(60, 1.2)                      # rzeka 1,2 m ponad niskie stany
    o = G.run(wx, [0.2, 4.0], [True, False], {"kr": 1.0, "tau_r": 5.0}, stage=st)
    assert o["d"][-1, 0] < 0                   # dno doliny pod wodą
    assert o["d"][-1, 1] > 1.0                 # wysoczyzna bez zmian
    assert o["wet"][-1, 0] > 1.0


def test_state_continuation_is_exact():
    wx = _wx(100, p=1.5, et0=1.0)
    full = G.run(wx, [0.1, 1.0], [True, False])
    a = G.run(wx[:40], [0.1, 1.0], [True, False])
    b = G.run(wx[40:], [0.1, 1.0], [True, False], state=a["state"])
    assert np.allclose(b["d"], full["d"][40:])


def test_floor_only_where_water_table_is_shallow():
    fl = G.floor_value(np.array([0.2, 2.0]), np.array([0.9, 0.9]))
    assert fl[0] == np.float32(0.9) and np.isneginf(fl[1])


def test_classes_split_hand_and_organic():
    cls, ch, org = G.classes(np.array([[0.05, 0.05, np.nan], [4.0, 0.6, 0.6]]),
                             np.array([[30.0, 0.0, 0.0], [0.0, 40.0, 0.0]]))
    assert cls[0, 0] == 1 and cls[0, 1] == 0 and cls[0, 2] == -1
    assert org[cls[1, 1]] and not org[cls[1, 2]]
    assert ch[cls[1, 0]] == 4.0


def test_parse_codz_both_formats():
    a = "149180020;X;Odra (1);2023;01;01;88;14.200;99.9;11\r\n".encode("utf-8-sig")
    b = '"149180020,X,Odra (1),""2024"",""03"",""02"",109,23.300,,""1"""\r\n'.encode("cp1250")
    assert G.parse_codz(a, "149180020") == {"2022-11-01": 88.0}
    assert G.parse_codz(b, "149180020") == {"2024-01-02": 109.0}
    assert G.parse_codz(a, "999") == {}


def test_find_station_inside_or_near_area():
    st = [{"id_stacji": "1", "stacja": "A", "rzeka": "R", "lat": "53.48", "lon": "22.64"},
          {"id_stacji": "2", "stacja": "B", "rzeka": "R", "lat": "52.00", "lon": "21.00"}]
    s = G.find_station([22.55, 53.42, 22.72, 53.52], st)
    assert s["id"] == "1"
    assert G.find_station([20.0, 50.0, 20.1, 50.1], st) is None


def test_stage_series_fills_gaps_with_month_mean():
    st = {(date(2023, 1, 1) + timedelta(days=i)).isoformat(): 100.0 + (50.0 if i % 365 < 90 else 0.0)
          for i in range(400)}
    s = G.stage_series(st, [date(2023, 2, 1), date(2025, 2, 1)])
    assert abs(s[0] - 0.5) < 1e-6 and abs(s[1] - 0.5) < 1e-6
    assert G.stage_series({"2024-01-01": 1.0}, [date(2024, 1, 1)]) is None


def test_year_z_sign_follows_wet_year(monkeypatch):
    import weather
    monkeypatch.setattr(weather, "fetch_climatology",
                        lambda lat, lon: {date(1991, 1, 1) + timedelta(days=i): (0.0 if i % 2 else 0.4) for i in range(3000)},
                        raising=False)
    wx = _wx(500, p=0.5, et0=0.5) + _wx(300, p=1.5, et0=0.5, start=date(2025, 5, 15))   # ostatni rok mokrzejszy
    z, info = G.year_z({"center": (52.0, 21.0)}, wx)
    assert z[-1] > 0 and z[100] == 0.0 and z.max() <= G.YEAR_CLIP and "1991-2020" in info["zrodlo"]


def test_depth_rgba_transparent_when_deep_and_dark_when_flooded():
    px = G.depth_rgba(np.array([[-0.2, 0.2, 2.0, np.nan]]))
    assert px[0, 0, 3] > 0 and px[0, 1, 3] > 0 and px[0, 2, 3] == 0 and px[0, 3, 3] == 0
    assert px[0, 0, 2] < px[0, 1, 2]              # zalew ciemniejszy niż płytkie zwierciadło


def test_point_text():
    assert G.point_text(2.0, 3.0) is None
    assert "powierzchni" in G.point_text(-0.1, 0.0)
    assert G.point_text(0.3, 0.2) == "płytka woda gruntowa: zwierciadło ok. 0,3 m (dno doliny, 0,2 m nad ciekiem)"


def test_low_river_does_not_drain_below_no_river_case():
    wx = _wx(200, p=1.5, et0=1.5)
    st = np.full(200, -1.0)                    # rzeka metr poniżej odniesienia
    a = G.run(wx, [0.1], [True], {"kr": 1.0, "tau_r": 5.0}, stage=st)
    b = G.run(wx, [0.1], [True])
    assert np.allclose(a["d"], b["d"])


def test_incremental_update_matches_full_run(tmp_path, monkeypatch):
    from trafficability import area
    d = tmp_path / "ob"
    d.mkdir()
    monkeypatch.setattr(area, "_dir", lambda a: str(d))
    monkeypatch.setattr(area, "load", lambda a: {"center": (52.0, 21.0)})
    wx_all = _wx(500, p=1.2, et0=1.0)
    for i in range(0, 500, 7):
        wx_all[i]["precip_mm"] = 12.0
    hand, org = np.array([0.1, 0.6, 3.0]), np.array([True, False, False])
    full = G.run(wx_all, hand, org)
    part = G.run(wx_all[:480], hand, org)
    info = {"obliczono": "2025-05-10T00:00:00", "stan_koncowy": part["state"], "parametry_uzyte": dict(G.PARAMS),
            "katalog_tag": 0, "bilans_365": {"srednia_okresu_mm": 0.0, "odch_mm": 50.0}, "model": "jednolity"}
    G._save(str(d), {"cls": np.array([[0, 1, 2]]), "hand_klasy": hand, "org": org,
                     "dates": np.array([r["date"].isoformat() for r in wx_all[:480]]), "d": part["d"].astype(np.float16),
                     "wet": part["wet"].astype(np.float16), "rok_z": np.zeros(480, np.float16),
                     "pe": np.zeros(480, np.float32)}, info)
    monkeypatch.setattr(G, "_weather", lambda m, a, b: [r for r in wx_all if a <= r["date"] <= b])
    out = G.update("x", today=wx_all[-1]["date"])
    dat = G._load(str(d))
    assert out["do"] == wx_all[-1]["date"].isoformat() and len(dat["dates"]) == 500
    assert np.allclose(dat["d"][-1].astype(float), full["d"][-1], atol=2e-3)
