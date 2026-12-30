"""Ocena przejezdności dla pojazdu: bilans wodny + status GO/CAUTION/NO-GO + naprężenie w profilu.

assess_series(soil, weather, vehicle, first_day=None) -> lista dni [{"date", "rwc_eff", "status", "risk",
"reasons", "stress", "load_class"}] od first_day (dni wcześniejsze to rozbieg bilansu, BUCKET.spinup_days).

soil = {"sand_pct", "clay_pct", "om_pct"} warstwy 0-30 cm (opcjonalnie "subsoil_bd" g/cm3).
vehicle, jedno z:
  {"kind": "machine", "machine_id": "M5", "load_pct": 100, "inflation_bar": 1.6?}   maszyny z params.MACHINES
  {"kind": "wheel", "axle_t": 12.0, "inflation_bar": 2.5?, "wheels_per_axle": 2?}   dowolny pojazd kołowy
  {"kind": "track", "mass_t": 25.0, "track_length_m": 3.6, "track_width_m": 0.5, "n_tracks": 2?}
  każdy może mieć "passes" (ile pojazdów jedzie tym samym śladem tego dnia, domyślnie 1).

Jak powstaje status (decyzje robocze, do kalibracji):
  * Koła do CLASS_REFERENCE.max_axle_t (13 t na oś): status z progów RWC_eff FieldGo dla klasy L1-L5.
    Naprężenie (compaction.check) jest dołączone jako informacja i nie zmienia statusu, jak w FieldGo.
    Brak ciśnienia w oponach -> typowe dla klasy (DEFAULT_TYRE_BAR), z adnotacją.
  * Koła powyżej 13 t na oś: progi L5 to dolna granica, więc status = gorszy z progów L5 i klasy podglebia
    z modelu naprężeń (ścieżka fizyczna decyduje). Adnotacja above_reference_class.
  * Gąsienice: progi L1-L5 dotyczą nacisku osi kół, więc nie pasują. Status = klasa podglebia z modelu
    naprężeń (green/yellow/red -> GO/CAUTION/NO-GO) plus reguły deszczu i mrozu. Klasa wierzchniej warstwy
    jest pokazana osobno (ryzyko koleiny, do kalibracji penetrometrem). Kolejne przejazdy gąsienic nie
    zmieniają jeszcze statusu (tylko adnotacja).
"""
from __future__ import annotations

import numpy as np

from trafficability import bucket
from trafficability import compaction as cp
from trafficability import params as prm
from trafficability import status as st

CLASS_TO_RANK = {"green": 0, "yellow": 1, "red": 2}


def _vehicle(v: dict) -> dict:
    """Normalizuje opis pojazdu: kind, axle_t / load_class (koła) albo masa i gąsienice, passes."""
    kind = v.get("kind")
    passes = int(v.get("passes", 1) or 1)
    if kind == "machine":
        cls, axle = st.axle_load_class(v["machine_id"], v.get("load_pct", 100))
        return {"kind": "wheel", "axle_t": axle, "load_class": cls, "inflation_bar": v.get("inflation_bar"),
                "wheels_per_axle": v.get("wheels_per_axle"), "passes": passes, "label": v["machine_id"]}
    if kind == "wheel":
        axle = float(v["axle_t"])
        return {"kind": "wheel", "axle_t": axle, "load_class": st.load_class_for_axle(axle),
                "inflation_bar": v.get("inflation_bar"), "wheels_per_axle": v.get("wheels_per_axle"),
                "passes": passes, "label": v.get("label", f"{axle:g} t/oś")}
    if kind == "track":
        return {"kind": "track", "mass_t": float(v["mass_t"]), "track_length_m": float(v["track_length_m"]),
                "track_width_m": float(v["track_width_m"]), "n_tracks": v.get("n_tracks"), "passes": passes,
                "label": v.get("label", f"{float(v['mass_t']):g} t, gąsienice")}
    raise ValueError(f"nieznany rodzaj pojazdu: {kind!r} (machine, wheel albo track)")


def _weather_status(rain_today, rain_prev24, tmax) -> tuple:
    """Reguły pogodowe niezależne od wilgotności: (kod statusu 0/1/2, powody, czy zmarznięte)."""
    reasons, code = [], 0
    frozen = tmax is not None and np.isfinite(tmax) and tmax <= prm.FROST["tmax_c"].value
    if rain_today >= prm.RAIN_OVERRIDES["rain_today_nogo_mm"].value:
        code = 2
        reasons.append(("rain_today", {"mm": round(float(rain_today), 1)}))
    elif rain_prev24 >= prm.RAIN_OVERRIDES["rain_prev24h_caution_mm"].value:
        code = 1
        reasons.append(("rain_prev24h", {"mm": round(float(rain_prev24), 1)}))
    return code, reasons, bool(frozen)


def _day(v: dict, soil: dict, rwc_eff, taw, rain_today, rain_prev24, tmax) -> dict:
    clay, sand, om = soil["clay_pct"], soil["sand_pct"], soil["om_pct"]
    bd = soil.get("subsoil_bd")
    if v["kind"] == "wheel":
        r = st.classify_day(rwc_eff, clay, sand, rain_today, rain_prev24, tmax, v["load_class"], v["passes"],
                            taw_mm=taw)
        wheels = v["wheels_per_axle"] or prm.COMPACTION["wheels_per_axle"].value
        bar = v["inflation_bar"]
        notes = []
        if bar is None:
            bar = prm.DEFAULT_TYRE_BAR.value[v["load_class"]]
            notes.append(("default_tyre_pressure", {"bar": bar, "load_class": v["load_class"]}))
        stress = cp.check(v["axle_t"] / wheels, bar, clay, sand, om, rwc_eff, tmax, subsoil_bd=bd)
        status, reasons = r["status"], list(r["reasons"]) + notes
        if v["axle_t"] > prm.CLASS_REFERENCE["max_axle_t"].value:
            reasons.append(("above_reference_class", {"axle_t": round(v["axle_t"], 1),
                                                      "max_t": prm.CLASS_REFERENCE["max_axle_t"].value}))
            if stress["assessed"] and status in st.RANK:
                worse = max(st.RANK[status], CLASS_TO_RANK[stress["subsoil"]])
                status = str(st.STATUSES[worse])
        return {"status": status, "risk": r["risk"], "reasons": reasons, "stress": stress,
                "load_class": v["load_class"]}

    # gąsienice
    wcode, reasons, frozen = _weather_status(rain_today, rain_prev24, tmax)
    stress = cp.check_track(v["mass_t"], v["track_length_m"], v["track_width_m"], clay, sand, om, rwc_eff, tmax,
                            subsoil_bd=bd, n_tracks=v["n_tracks"])
    if frozen:
        scode = 0
        reasons.append(("frozen_carries", {"tmax_c": round(float(tmax), 1), "load_class": "track"}))
    elif not stress["assessed"]:
        return {"status": "not available", "risk": None, "reasons": [("no_soil_or_water", {})], "stress": stress,
                "load_class": None}
    else:
        scode = CLASS_TO_RANK[stress["subsoil"]]
        reasons.insert(0, ("track_stress", {"subsoil": stress["subsoil"], "topsoil": stress["topsoil"],
                                            "mgp_kpa": stress["mgp_kpa"]}))
    if v["passes"] > 1:
        # Dla kół kolejny przejazd zaostrza próg RWC o 0,03; dla gąsienic progów RWC nie ma, więc efekt
        # kolejnych przejazdów nie jest jeszcze modelowany (do kalibracji). Zostaje tylko adnotacja.
        reasons.append(("extra_passes_not_modelled", {"passes": v["passes"]}))
    code = max(wcode, scode)
    return {"status": str(st.STATUSES[code]), "risk": None, "reasons": reasons, "stress": stress, "load_class": None}


def assess_series(soil: dict, weather: list, vehicle: dict, first_day=None, evaporation=None,
                  initial_rwc=None) -> list:
    """Ocena na każdy dzień od first_day (domyślnie: wszystkie dni pogody)."""
    v = _vehicle(vehicle)
    b = bucket.run(soil["sand_pct"], soil["clay_pct"], soil["om_pct"], weather, evaporation, initial_rwc)
    taw = float(b["taw_mm"][0])
    out = []
    first = bucket._as_date(first_day) if first_day is not None else None
    for i, d in enumerate(b["dates"]):
        if first is not None and d < first:
            continue
        rwc = float(b["RWC_eff"][i, 0])
        day = _day(v, soil, rwc, taw, float(b["rain_today_mm"][i]), float(b["rain_prev24h_mm"][i]),
                   float(b["tmax_c"][i]))
        out.append({"date": d.isoformat(), "rwc_eff": round(rwc, 3) if np.isfinite(rwc) else None,
                    "rain_mm": round(float(b["rain_today_mm"][i]), 1), "vehicle": v["label"], **day})
    return out
