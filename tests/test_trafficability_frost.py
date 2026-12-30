"""Zmarzlina, roztopy i śnieg (trafficability/frost.py + mobility)."""
from datetime import date, timedelta

import numpy as np

from trafficability import frost, mobility as m


def test_states():
    assert frost.state(-2, -1) == "zmarzlina"
    assert frost.state(-2, 1) == "skorupa"
    assert frost.state(2, -1) == "roztopy"
    assert frost.state(2, 2) is None and frost.state(None, 1) is None


def test_fetch_uses_archive_then_forecast(monkeypatch):
    import weather
    calls = []

    def fake(kind, params, ttl, timeout=30):
        calls.append((kind, params))
        if kind == "archive":
            return {"hourly": {"time": ["2026-08-01T00:00", "2026-08-01T12:00"], "soil_temperature_0_to_7cm": [-1, -3],
                               "soil_temperature_7_to_28cm": [-1, -1], "snow_depth": [0.1, 0.2]}}
        return {"hourly": {"time": ["2026-12-09T00:00", "2026-12-10T00:00"], "soil_temperature_6cm": [2, -2],
                           "soil_temperature_18cm": [-1, 3], "snow_depth": [0, None]}}
    monkeypatch.setattr(weather, "om_get", fake)
    out = frost.fetch(52.7, 23.8, date(2026, 8, 1), date(2026, 12, 10), 10, today=date(2026, 12, 10))
    assert [c[0] for c in calls] == ["archive", "forecast"] and calls[1][1]["past_days"] == 92
    assert out[date(2026, 8, 1)] == {"t_top_c": -2.0, "t_deep_c": -1.0, "snow_m": 0.2, "frost": "zmarzlina",
                                     "rozmarzniete_cm": 0.0, "zmarzlina_cm": 17.5, "glebiej": True}
    assert out[date(2026, 12, 10)]["zmarzlina_cm"] == 9.6                 # izoterma -0,5 °C między 6 i 18 cm
    assert out[date(2026, 12, 9)]["frost"] == "roztopy" and out[date(2026, 12, 10)]["frost"] == "skorupa"
    only_fc = frost.fetch(52.7, 23.8, date(2026, 12, 8), date(2026, 12, 10), 10, today=date(2026, 12, 10))
    assert calls[-1][0] == "forecast" and calls[-1][1]["past_days"] == 3 and date(2026, 12, 9) in only_fc


def test_snow_and_frost_rules():
    assert m.snow_status(0.2, "osobowy") == 1 and m.snow_status(0.35, "osobowy") == 2
    assert m.snow_status(0.35, "gasienicowy_ciezki") == 0 and m.snow_status(None, "osobowy") == -1
    p = m.soil_props(40, 20, 2)
    assert m.frost_adjust(2, 10, "zmarzlina", "osobowy", p)[0] == 0
    assert m.frost_adjust(2, 10, "skorupa", "osobowy", p)[0] == 0
    assert m.frost_adjust(0, 200, "skorupa", "gasienicowy_ciezki", p)[0] == 1
    st, r, why = m.frost_adjust(0, 200, "roztopy", "osobowy", p)
    assert st == 2 and r < 50 and why == "roztopy_woda_nad_zmarzlina"


def test_assess_series_with_frost_dict():
    soil = {"sand_pct": 40.0, "clay_pct": 20.0, "om_pct": 2.0}
    d0 = date(2026, 9, 1)
    wet = [{"date": d0 + timedelta(days=i), "precip_mm": 25.0, "et0_mm": 0.5, "tmax_c": -5.0} for i in range(100)]
    last = d0 + timedelta(days=99)
    fr = {last - timedelta(days=1): {"frost": "zmarzlina", "snow_m": 0.0, "t_top_c": -3},
          last: {"frost": "zmarzlina", "snow_m": 0.4, "t_top_c": -3}}
    out = m.assess_series(soil, wet, "osobowy", first_day=last - timedelta(days=2), frost=fr)
    assert [d["status"] for d in out] == ["NO-GO", "GO", "NO-GO"]
    assert "mroz_nie_modelowany" in out[0]["reasons"] and "zmarzlina_nosna" in out[1]["reasons"]
    assert "snieg_gleboki" in out[2]["reasons"] and out[1]["frost"] == "zmarzlina"
    assert m.assess_series(soil, wet, "gasienicowy_ciezki", first_day=last, frost=fr)[0]["status"] == "GO"
