"""Dane wejściowe z poplon-monitor: gleba z SoilGrids (soil_water.py) i pogoda z Open-Meteo (weather.py).

  topsoil_from_profile(profile)          -> {"sand_pct", "clay_pct", "om_pct"} warstwy 0-30 cm (średnia ważona)
  soil_at(lat, lon)                      -> to samo, pobrane z SoilGrids (jedno zapytanie, ok. 250 m)
  weather_for(lat, lon, first_day, last_day, forecast_days) -> dni pogody z rozbiegiem BUCKET.spinup_days
  assess_point(lat, lon, vehicle, first_day, last_day=None, forecast_days=0, soil=None)
                                         -> {"soil", "days", "sources"} — ocena punktu dzień po dniu

Zależności od poplon-monitor są importowane w funkcjach, więc rdzeń pakietu (hydraulics, bucket, status,
compaction, assess) działa sam, np. w FieldGo albo w przetwarzaniu rastrów.
"""
from __future__ import annotations

from datetime import date, timedelta

from trafficability import assess
from trafficability import params as prm

TOPSOIL_M = prm.BUCKET["layer_depth_mm"].value / 1000.0


def topsoil_from_profile(profile: list) -> dict | None:
    """Średnie ważone miąższością piasku, iłu i materii organicznej w warstwie 0-30 cm z profilu SoilGrids
    (format soil_water.fetch_soilgrids). None, gdy profil pusty."""
    import soil_water
    s = soil_water.profile_awc(profile, TOPSOIL_M) if profile else None
    if not s:
        return None
    return {"sand_pct": float(s["sand"]), "clay_pct": float(s["clay"]), "om_pct": float(s["om"]),
            "source": soil_water.SOILGRIDS_ATTRIBUTION}


def soil_at(lat: float, lon: float) -> dict:
    """Gleba warstwy 0-30 cm w punkcie z SoilGrids. RuntimeError, gdy brak danych (woda, zabudowa)."""
    import soil_water
    soil = topsoil_from_profile(soil_water.fetch_soilgrids(lat, lon))
    if soil is None:
        raise RuntimeError("SoilGrids nie ma danych dla tego punktu.")
    return soil


def _complete(rows: list) -> list:
    """Zostawia ciągły odcinek dni z opadem i ET0, kończący się na ostatnim kompletnym dniu."""
    good = [r for r in sorted(rows, key=lambda r: r["date"])
            if r.get("precip_mm") is not None and r.get("et0_mm") is not None]
    out = []
    for r in reversed(good):
        if out and (out[-1]["date"] - r["date"]).days != 1:
            break
        out.append(r)
    return list(reversed(out))


def weather_for(lat: float, lon: float, first_day: date, last_day: date, forecast_days: int = 0) -> list:
    """Pogoda od first_day - BUCKET.spinup_days do last_day (archiwum ERA5), a gdy last_day sięga ostatnich
    dni albo forecast_days > 0, dalej API prognozy (weather.fetch_season_weather)."""
    from shapely.geometry import Point
    import weather
    start = first_day - timedelta(days=prm.BUCKET["spinup_days"].value)
    geom = Point(float(lon), float(lat))
    recent = last_day >= date.today() - timedelta(days=7)
    if recent or forecast_days > 0:
        rows = weather.fetch_season_weather(geom, start, forecast_days=max(int(forecast_days), 1))
    else:
        rows = weather.fetch_weather_series(geom, start, last_day)
    rows = [{"date": r["date"], "precip_mm": r.get("precip_mm"), "et0_mm": r.get("et0_mm"),
             "tmax_c": r.get("tmax_c"), "tmin_c": r.get("tmin_c"), "tmean_c": r.get("tmean_c"),
             "is_forecast": bool(r.get("is_forecast"))} for r in rows]
    rows = _complete(rows)
    if not rows or rows[0]["date"] > first_day:
        raise RuntimeError("Za mało dni pogody z opadem i ET0 dla tego okresu.")
    return rows


def assess_point(lat: float, lon: float, vehicle: dict, first_day: date, last_day: date | None = None,
                 forecast_days: int = 0, soil: dict | None = None) -> dict:
    """Ocena przejezdności punktu dzień po dniu. soil (opcjonalnie) zastępuje SoilGrids, np. gatunkiem gleby
    z pola albo mapą IUNG; może mieć subsoil_bd."""
    last_day = last_day or first_day
    soil = soil or soil_at(lat, lon)
    rows = weather_for(lat, lon, first_day, last_day, forecast_days)
    forecast = {r["date"].isoformat() for r in rows if r.get("is_forecast")}
    days = assess.assess_series(soil, rows, vehicle, first_day=first_day)
    if forecast_days <= 0:
        days = [d for d in days if d["date"] <= last_day.isoformat()]
    for d in days:
        d["is_forecast"] = d["date"] in forecast
    import weather as _w
    return {"soil": soil, "days": days,
            "sources": [soil.get("source", "gleba podana ręcznie"), _w.OPEN_METEO_ATTRIBUTION]}
