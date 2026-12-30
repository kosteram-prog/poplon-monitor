"""Hydraulika gleby: Saxton & Rawls (2006) i pojemność warstwy 0-30 cm.

Przeniesione z FieldGo (engine/soil.py), bez pandas: funkcje przyjmują liczby albo tablice numpy.
  saxton_rawls(sand, clay, om)        -> (theta_WP, theta_33) [m3/m3] (1500 i 33 kPa)
  saturation(sand, clay, om)          -> theta_S [m3/m3]
  field_capacity(sand, clay, om, kpa) -> theta przy ssaniu pojemności polowej (domyślnie 10 kPa = pF 2,0)
  layer(sand, clay, om)               -> {"fc_mm", "wp_mm", "taw_mm"} dla warstwy BUCKET.layer_depth_mm
  fao56_tew_rew(fc_mm, wp_mm, sand, clay) -> TEW i REW [mm] do opcji parowania FAO-56

Uwaga: soil_water.saxton_rawls (moduł wodny poplon-monitor) liczy pojemność polową przy 33 kPa dla strefy
korzeni. Tutaj, jak w FieldGo i Terranimo, pojemność polowa to 10 kPa (konwencja europejska), bo chodzi o
wierzchnią warstwę po deszczu. Współczynniki są te same (test pilnuje zgodności przy 33 kPa).
Brak uziarnienia daje NaN ("brak danych"), nigdy 0.
"""
from __future__ import annotations

import numpy as np

from trafficability import params as prm


def _terms(sand_pct, clay_pct, om_pct):
    S = np.asarray(sand_pct, dtype=float) / 100.0
    C = np.asarray(clay_pct, dtype=float) / 100.0
    OM = np.asarray(om_pct, dtype=float)
    return S, C, OM


def saxton_rawls(sand_pct, clay_pct, om_pct):
    """Punkt więdnięcia (1500 kPa) i wilgotność przy 33 kPa, równania 1-2 Saxton & Rawls (2006, SSSAJ 70:1569)."""
    S, C, OM = _terms(sand_pct, clay_pct, om_pct)
    a = prm.SAXTON_RAWLS["theta1500t"].value
    t1500t = (a["S"] * S + a["C"] * C + a["OM"] * OM + a["S_OM"] * S * OM
              + a["C_OM"] * C * OM + a["S_C"] * S * C + a["const"])
    adj = prm.SAXTON_RAWLS["theta1500_adj"].value
    wp = t1500t + (adj["a"] * t1500t + adj["b"])
    b = prm.SAXTON_RAWLS["theta33t"].value
    t33t = (b["S"] * S + b["C"] * C + b["OM"] * OM + b["S_OM"] * S * OM
            + b["C_OM"] * C * OM + b["S_C"] * S * C + b["const"])
    adj = prm.SAXTON_RAWLS["theta33_adj"].value
    fc = t33t + (adj["a"] * t33t ** 2 + adj["b"] * t33t + adj["c"])
    return wp, fc


def saturation(sand_pct, clay_pct, om_pct):
    """Wilgotność w stanie nasycenia theta_S (Saxton & Rawls 2006, równania 2, 3, 5)."""
    S, C, OM = _terms(sand_pct, clay_pct, om_pct)
    a = prm.SAXTON_RAWLS["thetaS33t"].value
    t = (a["S"] * S + a["C"] * C + a["OM"] * OM + a["S_OM"] * S * OM + a["C_OM"] * C * OM + a["S_C"] * S * C
         + a["const"])
    adj = prm.SAXTON_RAWLS["thetaS33_adj"].value
    ts33 = t + (adj["a"] * t + adj["b"])
    _, t33 = saxton_rawls(sand_pct, clay_pct, om_pct)
    sa = prm.SAXTON_RAWLS["thetaS_sand"].value
    return t33 + ts33 + sa["a"] * S + sa["b"]


def field_capacity(sand_pct, clay_pct, om_pct, kpa: float | None = None):
    """Wilgotność przy ssaniu `kpa` (domyślnie SAXTON_RAWLS.fc_kpa = 10 kPa).

    Prawo potęgowe S&R psi = A theta^-B przez 33 i 1500 kPa: theta(kpa) = theta33 * (33 / kpa)^(1/B),
    B = ln(1500/33) / ln(theta33/theta1500); nie więcej niż nasycenie. kpa = 33 daje theta33 z S&R.
    """
    kpa = prm.SAXTON_RAWLS["fc_kpa"].value if kpa is None else kpa
    wp, t33 = saxton_rawls(sand_pct, clay_pct, om_pct)
    if kpa == 33:
        return t33
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.log(1500.0 / 33.0) / np.log(t33 / wp)
        theta = t33 * (33.0 / kpa) ** (1.0 / b)
    return np.minimum(theta, saturation(sand_pct, clay_pct, om_pct))


def layer(sand_pct, clay_pct, om_pct) -> dict:
    """Pojemność polowa, punkt więdnięcia i woda dostępna [mm] w warstwie BUCKET.layer_depth_mm (0-30 cm)."""
    depth = prm.BUCKET["layer_depth_mm"].value
    wp, _ = saxton_rawls(sand_pct, clay_pct, om_pct)
    fc = field_capacity(sand_pct, clay_pct, om_pct)
    wp_mm = np.asarray(wp, dtype=float) * depth
    fc_mm = np.asarray(fc, dtype=float) * depth
    return {"fc_mm": fc_mm, "wp_mm": wp_mm, "taw_mm": fc_mm - wp_mm}


def fao56_tew_rew(fc_mm, wp_mm, sand_pct, clay_pct):
    """TEW = 1000 (theta_FC - 0,5 theta_WP) Ze i REW z tabeli FAO-56 wg uziarnienia [mm]."""
    depth = prm.BUCKET["layer_depth_mm"].value
    ze = prm.FAO56["ze_m"].value
    th_fc = np.atleast_1d(np.asarray(fc_mm, dtype=float)) / depth
    th_wp = np.atleast_1d(np.asarray(wp_mm, dtype=float)) / depth
    tew = 1000.0 * (th_fc - 0.5 * th_wp) * ze
    sand = np.atleast_1d(np.asarray(sand_pct, dtype=float))
    clay = np.atleast_1d(np.asarray(clay_pct, dtype=float))
    rew = np.full(tew.shape, np.nan)
    for kind, lim, val in prm.FAO56["rew_mm"].value:
        hit = np.isnan(rew) & ((kind == "else") | ((kind == "sand_min") & (sand >= (lim or 0)))
                               | ((kind == "clay_min") & (clay >= (lim or 0))))
        rew[hit] = val
    return tew, np.minimum(rew, 0.8 * tew)


def ksat_mm_h(sand_pct, clay_pct, om_pct):
    """Przewodność nasycona [mm/h], Saxton & Rawls (2006) równanie 16: Ks = 1930 (θS - θ33)^(3 - λ),
    λ = 1/B, B = (ln 1500 - ln 33) / (ln θ33 - ln θ1500)."""
    wp, t33 = saxton_rawls(sand_pct, clay_pct, om_pct)
    ts = saturation(sand_pct, clay_pct, om_pct)
    with np.errstate(invalid="ignore", divide="ignore"):
        B = (np.log(1500.0) - np.log(33.0)) / (np.log(t33) - np.log(wp))
        lam = 1.0 / B
        return 1930.0 * np.clip(ts - t33, 1e-4, None) ** (3.0 - lam)
