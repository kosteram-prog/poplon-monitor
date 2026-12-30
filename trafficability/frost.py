"""Zmarzlina, roztopy i śnieg dla oceny przejezdności (Open-Meteo: temperatura gleby i pokrywa śnieżna).

Źródła godzinowe, agregowane do średniej dobowej (temperatura) i maksimum dobowego (śnieg):
  prognoza (ostatnie <= 92 dni + prognoza): soil_temperature_6cm (warstwa górna), soil_temperature_18cm (głębsza),
  archiwum ERA5-Land (starsze dni):          soil_temperature_0_to_7cm,           soil_temperature_7_to_28cm.

Grubość zmarzliny (od 17.12.2026): z profilu temperatury (prognoza 0/6/18/54 cm, archiwum warstwy 0-7/7-28/28-100 cm
w środkach 3,5/17,5/64 cm) interpolacją liniową do izotermy FROZEN_C. Pojazd przejeżdża po zmarzlinie tylko wtedy, gdy
jest dość gruba (FROZEN_REQUIRED_CM, w mobility); cieńsza to skorupa. Punkt odniesienia: USDA Forest Service zaleca
w pracach zrębowych na zmarzlinie co najmniej 7,5 cm dla małego sprzętu i 15 cm dla dużego; dla ciężarówek i ciężkich
pojazdów gąsienicowych przyjmujemy więcej (nośność rośnie z grubością, Shoop 1995). Wartości robocze.

Stany (progi robocze, do sprawdzenia w terenie):
  "zmarzlina"  obie warstwy <= FROZEN_C: zamarznięte ok. 20 cm i więcej, nośność wysoka,
  "skorupa"    tylko górna warstwa zamarznięta: cienka skorupa na nie zamarzniętym gruncie,
  "roztopy"    górna warstwa rozmarzła (> THAW_C), głębsza nadal zamarznięta: woda nie wsiąka, wierzch nasycony.
"""
from __future__ import annotations

from datetime import date, timedelta
from trafficability.params import MODEL as _MODEL

FROZEN_C = _MODEL["frozen_c"].value   # rejestr: params.MODEL
THAW_C = _MODEL["thaw_c"].value   # rejestr: params.MODEL
FORECAST_PAST_MAX = 92
SOURCE = "Open-Meteo: temperatura gleby i śnieg (prognoza / ERA5-Land), CC-BY 4.0"


def state(t_top, t_deep) -> str | None:
    if t_top is None or t_deep is None:
        return None
    if t_top <= FROZEN_C and t_deep <= FROZEN_C:
        return "zmarzlina"
    if t_top <= FROZEN_C:
        return "skorupa"
    if t_top > THAW_C and t_deep <= FROZEN_C:
        return "roztopy"
    return None


THAW_TOP_MIN_CM = _MODEL["thaw_top_min_cm"].value   # rejestr: params.MODEL
FORECAST_DEPTHS = (("t0", 0.0, "soil_temperature_0cm"), ("top", 6.0, "soil_temperature_6cm"),
                   ("deep", 18.0, "soil_temperature_18cm"), ("t54", 54.0, "soil_temperature_54cm"))
ARCHIVE_DEPTHS = (("top", 3.5, "soil_temperature_0_to_7cm"), ("deep", 17.5, "soil_temperature_7_to_28cm"),
                  ("t64", 64.0, "soil_temperature_28_to_100cm"))


def profile(depths, temps, tf: float = FROZEN_C) -> dict:
    """Z profilu temperatury: rozmarznięta warstwa na wierzchu [cm], grubość zmarzliny pod nią [cm] i czy zmarzlina
    sięga głębiej niż najgłębszy punkt (wtedy grubość jest dolnym oszacowaniem)."""
    pts = [(float(d), float(t)) for d, t in zip(depths, temps) if t is not None]
    if not pts:
        return {"rozmarzniete_cm": None, "zmarzlina_cm": None, "glebiej": False}
    pts.sort()

    def cross(a, b):                      # głębokość przejścia przez tf między punktami a i b
        (d1, t1), (d2, t2) = a, b
        return d1 + (tf - t1) * (d2 - d1) / (t2 - t1) if t2 != t1 else d1
    if pts[0][1] <= tf:
        top = 0.0
        i = 0
    else:
        i = next((k for k in range(1, len(pts)) if pts[k][1] <= tf), None)
        if i is None:
            return {"rozmarzniete_cm": None, "zmarzlina_cm": 0.0, "glebiej": False}
        top = cross(pts[i - 1], pts[i])
    j = next((k for k in range(i + 1, len(pts)) if pts[k][1] > tf), None)
    bottom = pts[-1][0] if j is None else cross(pts[j - 1], pts[j])
    return {"rozmarzniete_cm": round(top, 1), "zmarzlina_cm": round(max(0.0, bottom - top), 1), "glebiej": j is None}


def _daily(times: list, series: dict) -> dict:
    """Godzinowe -> dobowe: {data: {klucz: (średnia|maksimum)}}; klucz 'snow' bierze maksimum."""
    acc: dict = {}
    for i, t in enumerate(times):
        d = date.fromisoformat(t[:10])
        for k, vals in series.items():
            v = vals[i] if i < len(vals) else None
            if v is not None:
                acc.setdefault(d, {}).setdefault(k, []).append(float(v))
    out = {}
    for d, kv in acc.items():
        out[d] = {k: (max(v) if k == "snow" else sum(v) / len(v)) for k, v in kv.items()}
    return out


def _rows(daily: dict, depths=None) -> dict:
    out = {}
    for d, v in daily.items():
        top, deep = v.get("top"), v.get("deep")
        row = {"t_top_c": None if top is None else round(top, 1), "t_deep_c": None if deep is None else round(deep, 1),
               "snow_m": None if v.get("snow") is None else round(v["snow"], 2), "frost": state(top, deep)}
        if depths:
            pr = profile([z for k, z, _ in depths if v.get(k) is not None], [v[k] for k, z, _ in depths if v.get(k) is not None])
            row.update(pr)
            row["frost"] = state_from_profile(pr, v.get(depths[0][0]))
        out[d] = row
    return out


def state_from_profile(pr: dict, t_surface) -> str | None:
    """Stan z profilu: zmarzlina od wierzchu (gruba albo skorupa; o przejezdności decyduje grubość i pojazd),
    roztopy (rozmarznięty wierzch nad zmarzliną) albo brak."""
    fz, top = pr.get("zmarzlina_cm"), pr.get("rozmarzniete_cm")
    if not fz or fz < 1.0 or top is None:
        return None
    if top >= THAW_TOP_MIN_CM and (t_surface is None or t_surface > THAW_C):
        return "roztopy"
    if top >= THAW_TOP_MIN_CM:
        return None
    return "zmarzlina" if fz >= 15.0 else "skorupa"


def fetch(lat: float, lon: float, first_day: date, last_day: date, forecast_days: int = 0,
          today: date | None = None) -> dict:
    """{data: {t_top_c, t_deep_c, snow_m, frost}} dla first_day..last_day (+ prognoza)."""
    import weather
    today = today or date.today()
    out = {}
    lat, lon = round(float(lat), 3), round(float(lon), 3)
    split = today - timedelta(days=FORECAST_PAST_MAX - 1)
    if first_day < split:
        end = min(last_day, split - timedelta(days=1))
        a = weather.om_get("archive", {"latitude": lat, "longitude": lon, "start_date": first_day.isoformat(),
                                       "end_date": end.isoformat(), "timezone": "auto",
                                       "hourly": ",".join([x[2] for x in ARCHIVE_DEPTHS] + ["snow_depth"])},
                           weather.CACHE_TTL_ARCHIVE_S).get("hourly", {})
        ser = {k: a.get(name) or [] for k, _, name in ARCHIVE_DEPTHS}
        ser["snow"] = a.get("snow_depth") or []
        out.update(_rows(_daily(a.get("time") or [], ser), ARCHIVE_DEPTHS))
    if last_day >= split or forecast_days > 0:
        past = max(1, min(FORECAST_PAST_MAX, (today - max(first_day, split)).days + 1))
        f = weather.om_get("forecast", {"latitude": lat, "longitude": lon, "past_days": past,
                                        "forecast_days": max(1, int(forecast_days)), "timezone": "auto",
                                        "hourly": ",".join([x[2] for x in FORECAST_DEPTHS] + ["snow_depth"])},
                           weather.CACHE_TTL_FORECAST_S).get("hourly", {})
        ser = {k: f.get(name) or [] for k, _, name in FORECAST_DEPTHS}
        ser["snow"] = f.get("snow_depth") or []
        out.update(_rows(_daily(f.get("time") or [], ser), FORECAST_DEPTHS))
    return {d: v for d, v in out.items() if d >= first_day}
