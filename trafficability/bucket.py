"""Dzienny bilans wodny warstwy 0-30 cm (z FieldGo engine/soil.py, bez pandas).

run(sand, clay, om, weather, evaporation=None, initial_rwc=None) liczy naraz wiele punktów (piksele, działki):
sand/clay/om to liczby albo tablice (m,), weather to lista dni [{"date", "precip_mm", "et0_mm", "tmax_c"}]
bez przerw. Wynik: tablice (dni, punkty).

Dzień t: ETa = ET0 * beta, beta = clip((W - WP) / (0,5 TAW), 0, 1) ze stanu na początku dnia;
W <- W + P - ETa; nadmiar ponad FC odpływa (W = FC), flaga saturated, gdy P >= 10 mm; W >= WP.
RWC = (W - WP) / (FC - WP); RWC_eff = RWC + k * min(1, P_48h / 20 mm) (woda ponad FC tuż po deszczu).
P_48h = opad dziś + wczoraj; rain_prev24h = wczoraj.
Start: W = FC pierwszego dnia (albo initial_rwc, np. z ERA5-Land lub Sentinel-1). Dlatego pogodę podaje się
od BUCKET.spinup_days przed pierwszym ocenianym dniem: warstwa 0-30 cm zapomina stan startowy w kilka tygodni.
evaporation: 'beta' (domyślnie) albo 'fao56' (dwustopniowe parowanie z gołej gleby w miesiącach FAO56.bare_months).
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from trafficability import hydraulics
from trafficability import params as prm

ORIGIN = "modelled"


def _as_date(d) -> date:
    return d if isinstance(d, date) else date.fromisoformat(str(d)[:10])


def clean_weather(weather: list) -> dict:
    """Sprawdza i rozkłada dni pogody na tablice. Brak dnia, dubel albo brak opadu/ET0 -> ValueError
    (nie zgadujemy). Brak tmax -> NaN (reguła mrozu po prostu nie działa tego dnia)."""
    if not weather:
        raise ValueError("brak dni pogody")
    rows = sorted(weather, key=lambda r: _as_date(r["date"]))
    dates = [_as_date(r["date"]) for r in rows]
    for a, b in zip(dates, dates[1:]):
        if b - a != timedelta(days=1):
            raise ValueError(f"pogoda musi mieć jeden wiersz na dzień bez przerw i dubli ({a} -> {b})")
    def arr(key, required):
        vals = [r.get(key) for r in rows]
        if required and any(v is None or (isinstance(v, float) and np.isnan(v)) for v in vals):
            raise ValueError(f"brak wartości {key} w pogodzie (nie zgadujemy)")
        return np.array([np.nan if v is None else float(v) for v in vals])
    return {"dates": dates, "P": arr("precip_mm", True), "ET0": arr("et0_mm", True), "tmax": arr("tmax_c", False)}


def run(sand_pct, clay_pct, om_pct, weather: list, evaporation: str | None = None, initial_rwc=None) -> dict:
    """Bilans dla m punktów. Zwraca dict: dates, W_mm, RWC, RWC_eff, saturated (n, m), rain_today_mm,
    rain_prev24h_mm, rain_prev48h_mm, tmax_c (n,), fc_mm, wp_mm, taw_mm (m,), origin."""
    model = evaporation or prm.BUCKET["evaporation_model"].value
    if model not in ("beta", "fao56"):
        raise ValueError(f"nieznany model parowania '{model}' (beta albo fao56)")
    sand = np.atleast_1d(np.asarray(sand_pct, dtype=float))
    clay = np.atleast_1d(np.asarray(clay_pct, dtype=float))
    om = np.atleast_1d(np.asarray(om_pct, dtype=float))
    hyd = hydraulics.layer(sand, clay, om)
    fc, wp = hyd["fc_mm"], hyd["wp_mm"]
    taw = fc - wp
    ok = np.isfinite(fc) & np.isfinite(wp) & (taw > 0)

    w = clean_weather(weather)
    P, ET0 = w["P"], w["ET0"]
    n, m = len(P), len(fc)
    b = prm.BUCKET
    beta_frac, sat_mm = b["beta_taw_fraction"].value, b["saturated_flag_rain_mm"].value
    k, ref = b["transient_k"].value, b["transient_ref_mm"].value

    if initial_rwc is None:
        W = np.where(ok, fc, np.nan)
    else:
        r0 = np.clip(np.broadcast_to(np.asarray(initial_rwc, dtype=float), fc.shape), 0.0, 1.0)
        W = np.where(ok, wp + r0 * taw, np.nan)
    water = np.empty((n, m))
    saturated = np.zeros((n, m), dtype=bool)
    fao = model == "fao56"
    if fao:
        tew, rew = hydraulics.fao56_tew_rew(fc, wp, sand, clay)
        bare = np.array([d.month in prm.FAO56["bare_months"].value for d in w["dates"]])
        ke_max = prm.FAO56["ke_max"].value
        De = np.clip(fc - W, 0.0, tew)
    with np.errstate(invalid="ignore", divide="ignore"):
        for t in range(n):
            if fao and bare[t]:
                kr = np.where(De <= rew, 1.0, np.clip((tew - De) / (tew - rew), 0.0, 1.0))
                et = ET0[t] * ke_max * kr
            else:
                et = ET0[t] * np.clip((W - wp) / (beta_frac * taw), 0.0, 1.0)
            W = W + P[t] - et
            saturated[t] = (W > fc) & (P[t] >= sat_mm)
            W = np.maximum(np.minimum(W, fc), wp)
            if fao:
                if bare[t]:
                    De = np.minimum(np.maximum(De - P[t], 0.0) + et, tew)
                    De = np.where(W >= fc - 1e-9, 0.0, De)
                else:
                    De = np.clip(fc - W, 0.0, tew)
            water[t] = W
        rwc = np.where(ok[None, :], (water - wp) / taw, np.nan)

    prev1 = np.concatenate([[0.0], P[:-1]])
    prev48 = P + prev1
    rwc_eff = rwc + k * np.minimum(1.0, prev48 / ref)[:, None]
    return {"dates": w["dates"], "W_mm": np.where(ok[None, :], water, np.nan), "RWC": rwc, "RWC_eff": rwc_eff,
            "saturated": saturated, "rain_today_mm": P, "rain_prev24h_mm": prev1, "rain_prev48h_mm": prev48,
            "tmax_c": w["tmax"], "fc_mm": fc, "wp_mm": wp, "taw_mm": taw, "origin": ORIGIN}
