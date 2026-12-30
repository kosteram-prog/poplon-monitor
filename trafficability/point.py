"""Wyjaśnienie statusu jednego piksela mapy dziennej: dlaczego GO / CAUTION / NO-GO.

Czyta to, co już policzyły mapy dzienne (dzienne/rci_<dzień>.npy, meta.json) i dane obszaru (gleba, kompleks,
las, woda, NMT). Nic nie przelicza od nowa, więc odpowiada od razu i działa na kopii z pamięci telefonu.
"""
from __future__ import annotations

import json
import os
from datetime import date

import numpy as np

SOIL_PL = {"SP": "piasek", "SW": "piasek", "SM": "piasek pylasty", "SM-SC": "piasek gliniasty", "SC": "piasek ilasty",
           "ML": "pył", "CL-ML": "glina pylasta", "CL": "glina", "CH": "ił", "MH": "pył plastyczny",
           "OL": "gleba organiczna, mursz", "OH": "torf"}
FROST_PL = {"zmarzlina": "zmarzlina niesie pojazd", "skorupa": "zmarznięta skorupa nad miękkim gruntem",
            "roztopy": "roztopy: woda nad zmarzliną"}


def _arr(d: str, name: str):
    p = os.path.join(d, name)
    return np.load(p, mmap_mode="r") if os.path.exists(p) else None


def explain(area_id: str, day: str, category: str, lat: float, lon: float, passes: int = 1) -> dict:
    from trafficability import area, daily, dem, mobility
    from trafficability.fieldwork import _rc
    if category not in mobility.CATEGORIES:
        raise ValueError(f"nieznany pojazd: {category}")
    t = date.fromisoformat(day)
    m = area.load(area_id)
    d = area._dir(area_id)
    forest = np.load(os.path.join(d, "forest.npy"))
    rc = _rc(m, forest.shape, lat, lon)
    if rc is None or not area.covers_point(m, lat, lon):
        return {"w_obszarze": False}
    out = {"w_obszarze": True, "dzien": day, "pojazd": category, "lat": round(lat, 5), "lon": round(lon, 5)}
    water = _arr(d, "water.npy")
    if water is not None and bool(water[rc]):
        out.update(status="NO-GO", stale=True, powody=["woda stała (staw, jezioro, rzeka)"], ocena=False)
        return out
    from trafficability import flood
    fw, fs = flood.current(area_id, day, water.shape if water is not None else None)
    if fw is not None and bool(fw[rc]):
        out.update(status="NO-GO", stale=False, powody=[f"woda na zdjęciu radarowym z {fs} (rozlewisko, zalanie)"],
                   ocena=False)
        return out
    sw, si = flood.stage_water(area_id, day, water.shape if water is not None else None)
    if sw is not None and bool(sw[rc]):
        out.update(status="NO-GO", stale=False, ocena=False,
                   powody=[f"dno doliny pod wodą wg stanu rzeki: {si['rzeka']} ({si['stacja']}) {si['stan_cm']} cm, "
                           f"zalewa teren do ok. {str(si['poziom_m']).replace('.', ',')} m nad ciekiem"])
        return out
    from trafficability import roads
    obst = roads.obstacles(area_id, fetch=False)
    if obst is not None and bool(obst["tory"][rc]):
        out.update(status="NO-GO", stale=True, powody=["tory kolejowe (przejazd tylko po drodze)"], ocena=False)
        return out
    if obst is not None and bool(obst["zabudowa"][rc]):
        out.update(status="NO-GO", stale=True, powody=["zabudowa"], ocena=False)
        return out
    veg_note, veg_cap = None, None
    if bool(forest[rc]):
        from trafficability import vegetation
        vd = vegetation.describe(area_id, rc, category)
        if vd is None or not vd["przejezdne"]:
            why = (f"las: {vd['klasa']}, korony śr. {vd['wysokosc_m']} m ({vd['zrodlo']}): {vd['regula']} dla tego pojazdu"
                   if vd else "las: stałe NO-GO poza drogami (brak danych o wysokości koron)")
            out.update(status="NO-GO", stale=True, ocena=False, roslinnosc=vd,
                       powody=[why, "drogi leśne przejezdne w trasach"])
            return out
        veg_note = (f"las: {vd['klasa']}, korony śr. {vd['wysokosc_m']} m ({vd['zrodlo']}): {vd['regula']} "
                    "(gleba z bilansu wodnego, bez radaru)")
        veg_cap = 1 if "CAUTION" in vd["regula"] else None
        out["roslinnosc"] = vd
    od, meta, dinfo = daily.locate(area_id, day)
    rci = float(np.load(os.path.join(od, f"rci_{day}.npy"), mmap_mode="r")[rc])
    with open(os.path.join(d, "soil.json"), encoding="utf-8") as fh:
        soil = json.load(fh)
    grid = daily._soil_grid(d, forest.shape, soil)
    sand, clay, om = (float(np.asarray(grid[k])[rc]) for k in ("sand_pct", "clay_pct", "om_pct"))
    props = mobility.soil_props(sand, clay, om)
    uscs = str(np.asarray(props["uscs"]).reshape(-1)[0])
    kompl = _arr(d, "kompleks.npy")
    k = str(kompl[rc]) if kompl is not None and str(kompl[rc]) not in ("", "nan", "None") else None
    relief = dem.load(area_id)
    slope = float(relief["slope_deg"][rc]) if relief is not None and np.isfinite(relief["slope_deg"][rc]) else None
    fr, snow, rain = dinfo.get("frost"), dinfo.get("snow_m"), float(dinfo.get("rain_mm") or 0.0)
    scale = float(meta.get("mnoznik_rci") or 1.0)
    fine = not uscs.startswith("S")
    v = mobility.vci(category, passes)
    st = int(mobility.status_grid(np.array([rci]), category, props, passes, rain, fine, mobility.frost_arg(dinfo), snow, scale,
                                  None if slope is None else np.array([slope]))[0])
    base = int(mobility.classify(np.array([rci]), category, passes)[0])
    if veg_cap is not None and st >= 0:
        st = max(st, veg_cap)
    why = [veg_note] if veg_note else []
    if np.isfinite(rci):
        rel = "powyżej" if rci >= mobility.GO_MARGIN * v else ("na granicy" if rci >= v else "poniżej")
        why.append(f"nośność RCI {round(rci)} {rel} wymaganej {round(v)} (VCI{'' if passes == 1 else ', ' + str(passes) + ' przejazdów'})")
    fcm = dinfo.get("zmarzlina_cm")
    if fr:
        f_eff, _ = mobility.frost_for(mobility.frost_arg(dinfo), category)
        txt = FROST_PL.get(f_eff, f_eff)
        if fcm is not None and fr in ("zmarzlina", "skorupa"):
            need = mobility.FROZEN_REQUIRED_CM.get(category, 15.0)
            txt += (f" — zmarzlina ok. {round(fcm)} cm{'+' if dinfo.get('zmarzlina_glebiej') else ''}, "
                    f"ten pojazd potrzebuje {need:g} cm")
        why.append(txt)
    if snow:
        c, n = mobility.CATEGORIES[category]["snow"]
        why.append(f"śnieg {round(snow * 100)} cm (CAUTION od {round(c * 100)}, NO-GO od {round(n * 100)} cm)")
    if mobility.CATEGORIES[category]["slippery"] and rain >= mobility.SLIPPERY_RAIN_MM and fine and base == 0:
        why.append(f"opad {rain} mm na glebie drobnoziarnistej: ślisko")
    if slope is not None:
        dry, wet = mobility.SLOPE_LIMITS[category]
        if slope > 0.7 * wet:
            why.append(f"nachylenie {slope:.0f}° (limit {wet:.0f}° mokro, {dry:.0f}° sucho)")
    from trafficability import groundwater
    cls = groundwater.class_map(area_id)
    if dinfo.get("zwierciadlo_klasy") is not None and cls is not None and cls.shape == forest.shape and cls[rc] >= 0:
        dc = dinfo["zwierciadlo_klasy"]
        dm = float(dc[min(int(cls[rc]), len(dc) - 1)])
        hand = relief["hand"][rc] if relief is not None and "hand" in relief else None
        txt = groundwater.point_text(dm, None if hand is None or not np.isfinite(hand) else float(hand))
        out["zwierciadlo_m"] = round(dm, 2)
        if txt:
            why.append(txt)
    out.update(ocena=True, status=mobility.STATUS[st], rci=round(rci, 1), vci=round(v, 1),
               gleba={"uscs": uscs, "nazwa": SOIL_PL.get(uscs, uscs), "piasek_pct": round(sand), "il_pct": round(clay),
                      "prochnica_pct": round(om, 1), "kompleks": k},
               nachylenie_deg=None if slope is None else round(slope, 1), opad_mm=rain, mroz=fr,
               snieg_cm=None if snow is None else round(snow * 100), radar_waga=dinfo.get("radar_waga"),
               prognoza=bool(dinfo.get("is_forecast")), mnoznik_rci=scale, powody=why)
    return out
