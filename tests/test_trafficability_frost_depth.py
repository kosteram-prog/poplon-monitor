"""Grubość zmarzliny z profilu temperatury gleby i progi dla pojazdów — bez sieci."""
import numpy as np
import pytest

from trafficability import frost, mobility


def test_profile_interpolation():
    p = frost.profile([0, 6, 18, 54], [-3, -1, 0.5, 3])
    assert p == {"rozmarzniete_cm": 0.0, "zmarzlina_cm": 10.0, "glebiej": False}
    p = frost.profile([0, 6, 18, 54], [1.5, -1, -2, 1])
    assert p["rozmarzniete_cm"] == pytest.approx(4.8) and p["zmarzlina_cm"] == pytest.approx(31.2)
    assert frost.profile([0, 6, 18, 54], [-5, -4, -2, -1])["glebiej"]
    assert frost.profile([0, 6], [2, 3])["zmarzlina_cm"] == 0.0
    assert frost.profile([], [])["zmarzlina_cm"] is None
    assert frost.profile([3.5, 17.5, 64], [-2, None, 1])["zmarzlina_cm"] == pytest.approx(
        3.5 + 1.5 * 60.5 / 3 - 0, abs=0.2)               # pomija brakujący punkt


def test_state_from_profile():
    assert frost.state_from_profile({"rozmarzniete_cm": 0.0, "zmarzlina_cm": 20.0}, -2) == "zmarzlina"
    assert frost.state_from_profile({"rozmarzniete_cm": 0.0, "zmarzlina_cm": 5.0}, -2) == "skorupa"
    assert frost.state_from_profile({"rozmarzniete_cm": 5.0, "zmarzlina_cm": 20.0}, 2.0) == "roztopy"
    assert frost.state_from_profile({"rozmarzniete_cm": 5.0, "zmarzlina_cm": 20.0}, 0.2) is None
    assert frost.state_from_profile({"rozmarzniete_cm": None, "zmarzlina_cm": 0.0}, 3) is None


def test_rows_with_depths():
    daily = {__import__("datetime").date(2026, 1, 10): {"t0": -4.0, "top": -2.0, "deep": -0.6, "t54": 1.0, "snow": 0.1}}
    row = next(iter(frost._rows(daily, frost.FORECAST_DEPTHS).values()))
    assert row["frost"] == "zmarzlina" and 18 < row["zmarzlina_cm"] < 54 and row["t_top_c"] == -2.0
    row2 = next(iter(frost._rows(daily).values()))                  # bez głębokości: stary sposób
    assert row2["frost"] == "zmarzlina" and "zmarzlina_cm" not in row2


def test_vehicle_needs_thickness():
    r = np.array([10.0, 200.0])                                      # grunt pod spodem: NO-GO i GO
    props = mobility.soil_props(np.array([30.0, 30.0]), np.array([20.0, 20.0]), np.array([2.0, 2.0]))
    thin = {"frost": "skorupa", "zmarzlina_cm": 10.0}
    thick = {"frost": "zmarzlina", "zmarzlina_cm": 30.0}
    assert mobility.status_grid(r, "osobowy", props, frost_state=thin).tolist() == [0, 0]       # 10 cm >= 7,5
    assert mobility.status_grid(r, "gasienicowy_ciezki", props, frost_state=thin).tolist() == [2, 1]
    assert mobility.status_grid(r, "gasienicowy_ciezki", props, frost_state=thick).tolist() == [0, 0]
    very_thin = {"frost": "skorupa", "zmarzlina_cm": 3.0}
    assert mobility.status_grid(r, "osobowy", props, frost_state=very_thin).tolist() == [2, 0]  # liczy się grunt
    assert mobility.status_grid(r, "osobowy", props, frost_state="skorupa").tolist() == [0, 0]  # stary sposób
    assert mobility.frost_arg({"frost": "zmarzlina"}) == "zmarzlina" and mobility.frost_arg(None) is None
    assert mobility.frost_arg({"frost": "skorupa", "zmarzlina_cm": 4})["zmarzlina_cm"] == 4
    st, _, why = mobility.frost_adjust(2, 10.0, very_thin, "osobowy", {"theta_s": 0.45})
    assert st == 2 and why == "cienka_skorupa_liczy_sie_grunt"
