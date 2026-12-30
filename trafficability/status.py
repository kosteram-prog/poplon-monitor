"""GO / CAUTION / NO-GO na dzień, punkt i klasę nacisku na oś (z FieldGo engine/status.py, bez pandas).

  axle_load_class(machine_id, load_pct) -> (klasa, nacisk na oś t) dla maszyn rolniczych z params.MACHINES
  load_class_for_axle(axle_t)           -> klasa L1..L5
  classify(rwc_eff, clay, sand, rain_today, rain_prev24h, tmax, load_class, passes, operation, taw)
                                        -> dict tablic (wersja wektorowa: piksele, dni)
  classify_day(...)                     -> {"status", "access", "suitability", "risk", "reasons"}

Reguły (wszystkie wartości w params.py):
  1. progi RWC_eff wg klasy (THRESHOLDS), korekta na uziarnienie (ił >= 30%: -0,05, piasek >= 70%: +0,05),
     każdy kolejny przejazd tego dnia: -0,03 (kolumna pojazdów jadących tym samym śladem);
     ciężki ruch (L5) potrzebuje też deficytu wody SMD >= 10 mm (Vero i in. 2014), gdy znane jest TAW
  2. zmarznięta gleba (Tmax <= 0 °C): status wynikający tylko z wilgotności staje się GO dla L1-L3
  3. deszcz: >= 5 mm dziś -> NO-GO; >= 10 mm w poprzednich 24 h -> najwyżej CAUTION
  4. przydatność: nawożenie na zmarzniętej glebie -> NO-GO
  status = gorszy z dostępu i przydatności
Ryzyko 0-100: 100 x clip((RWC_eff - (próg GO - 0,2)) / 0,4, 0, 1); NO-GO ma co najmniej 65.
Powody to kody z parametrami (jak detail_codes w poplon-monitor), tekst składa interfejs.
"""
from __future__ import annotations

import numpy as np

from trafficability import params as prm

ORIGIN = "modelled"
STATUSES = np.array(["GO", "CAUTION", "NO-GO"])
RANK = {"GO": 0, "CAUTION": 1, "NO-GO": 2}
FROST_RISK_NOGO_MIN = 65
RISK_SPAN, RISK_BELOW_GO = 0.4, 0.2


def axle_load_class(machine_id: str, load_pct: float) -> tuple:
    """Nacisk na oś rośnie liniowo od pustej (empty_share x pełna) do pełnej maszyny."""
    m = prm.MACHINES[machine_id]
    loaded, share = m["max_axle_t"].value, m["empty_share"].value
    load = min(max(float(load_pct), 0.0), 100.0)
    axle = loaded * (share + (1 - share) * load / 100.0)
    if load >= 100:
        return m["load_class"], round(axle, 2)
    return load_class_for_axle(axle), round(axle, 2)


def load_class_for_axle(axle_t: float) -> str:
    """Klasa wg maks. nacisku na oś; górna granica włącznie (jak w FieldGo: 4 t = L1, 10 t = L4)."""
    for cls, p in prm.LOAD_CLASS_BOUNDS.items():
        lo, hi = p.value
        if axle_t <= hi:
            return cls
    return "L5"


def _thresholds(load_class, clay, sand, passes):
    t = prm.THRESHOLDS[load_class]
    ta = prm.TEXTURE_ADJUSTMENT
    adj = (np.where(clay >= ta["clay_min_pct"].value, ta["clay_delta"].value, 0.0)
           + np.where(sand >= ta["sand_min_pct"].value, ta["sand_delta"].value, 0.0)
           + (np.asarray(passes) - 1) * prm.PASSES["threshold_delta_per_extra_pass"].value)
    return t["go"].value + adj, t["caution"].value + adj


def classify(rwc, clay, sand, rain_today, rain_prev24, tmax, load_class, passes=1, operation="transit", taw=None):
    """Wersja wektorowa (dowolne kształty, nadawane jak w numpy). Kody statusów 0/1/2 i flagi; brak RWC,
    iłu albo piasku -> status -1 (brak danych, bez zgadywania)."""
    rwc, clay, sand = (np.asarray(x, dtype=float) for x in (rwc, clay, sand))
    rain_today, rain_prev24, tmax = (np.asarray(x, dtype=float) for x in (rain_today, rain_prev24, tmax))
    go, caution = _thresholds(load_class, clay, sand, passes)
    soil = np.where(rwc <= go, 0, np.where(rwc <= caution, 1, 2))
    shape = np.broadcast(rwc, clay, sand).shape
    smd = np.full(shape, np.nan)
    smd_cap = np.zeros(shape, dtype=bool)
    if taw is not None and load_class in prm.SMD_RULE["classes"].value:
        smd = np.clip(1.0 - rwc, 0.0, None) * np.asarray(taw, dtype=float)
        smd_cap = (soil == 0) & (smd < prm.SMD_RULE["go_min_smd_mm"].value)
        soil = np.where(smd_cap, 1, soil)
    frozen = tmax <= prm.FROST["tmax_c"].value
    frost_ok = frozen & (load_class in prm.FROST["traffic_go_classes"].value)
    access = np.where(frost_ok, 0, soil)
    rain_nogo = rain_today >= prm.RAIN_OVERRIDES["rain_today_nogo_mm"].value
    rain_cap = rain_prev24 >= prm.RAIN_OVERRIDES["rain_prev24h_caution_mm"].value
    access = np.where(rain_nogo, 2, np.where(rain_cap, np.maximum(access, 1), access))
    fert_frozen = frozen & (operation == "fertilising") & bool(prm.FROST["fertilising_nogo"].value)
    suit = np.where(fert_frozen, 2, 0)
    status = np.maximum(access, suit)
    risk = 100 * np.clip((rwc - (go - RISK_BELOW_GO)) / RISK_SPAN, 0, 1)
    risk = np.where(frost_ok & ~rain_nogo, np.minimum(risk, 40), risk)
    risk = np.where(status == 2, np.maximum(risk, FROST_RISK_NOGO_MIN), risk)
    missing = ~(np.isfinite(rwc) & np.isfinite(clay) & np.isfinite(sand))
    status = np.where(missing, -1, status)
    access = np.where(missing, -1, access)
    return dict(access=access, suit=suit, status=status, risk=np.where(missing, np.nan, np.round(risk)),
                go=go, caution=caution, soil=soil, smd=smd, smd_cap=smd_cap, frost_ok=frost_ok, rain_nogo=rain_nogo,
                rain_cap=rain_cap, fert_frozen=fert_frozen, missing=missing)


def _reasons(c: dict, x: dict, load_class: str, passes: int) -> list:
    """Kody powodów dla jednego punktu (c = wynik classify dla skalarów, x = wejścia)."""
    if bool(c["missing"]):
        return [("no_soil_or_water", {})]
    r = [("soil_water", {"rwc_eff": round(float(x["rwc"]), 2), "go": round(float(c["go"]), 2),
                         "caution": round(float(c["caution"]), 2), "load_class": load_class,
                         "status": str(STATUSES[int(c["soil"])])})]
    if float(x["clay"]) >= prm.TEXTURE_ADJUSTMENT["clay_min_pct"].value:
        r.append(("texture_clay", {"clay_pct": round(float(x["clay"]))}))
    elif float(x["sand"]) >= prm.TEXTURE_ADJUSTMENT["sand_min_pct"].value:
        r.append(("texture_sand", {"sand_pct": round(float(x["sand"]))}))
    if bool(c["smd_cap"]):
        r.append(("smd_heavy_traffic", {"smd_mm": round(float(c["smd"]), 1),
                                        "min_mm": prm.SMD_RULE["go_min_smd_mm"].value}))
    if passes > 1:
        r.append(("extra_passes", {"passes": passes, "delta": round(abs(
            prm.PASSES["threshold_delta_per_extra_pass"].value) * (passes - 1), 2)}))
    if bool(c["frost_ok"]) and int(c["soil"]) > 0:
        r.append(("frozen_carries", {"tmax_c": round(float(x["tmax"]), 1), "load_class": load_class}))
    if bool(c["rain_nogo"]):
        r.append(("rain_today", {"mm": round(float(x["rain_today"]), 1)}))
    elif bool(c["rain_cap"]):
        r.append(("rain_prev24h", {"mm": round(float(x["rain_prev24"]), 1)}))
    if bool(c["fert_frozen"]):
        r.append(("frozen_no_fertilising", {"tmax_c": round(float(x["tmax"]), 1)}))
    return r


def classify_day(rwc_eff, clay_pct, sand_pct, rain_today_mm, rain_prev24h_mm, tmax_c, load_class,
                 passes=1, operation="transit", taw_mm=None) -> dict:
    """Status jednego punktu i dnia. taw_mm (opcjonalnie): TAW warstwy 0-30 cm, włącza regułę SMD dla L5."""
    tmax = np.nan if tmax_c is None else tmax_c
    taw = None if taw_mm is None or not np.isfinite(taw_mm) else taw_mm
    c = classify(rwc_eff, clay_pct, sand_pct, rain_today_mm, rain_prev24h_mm, tmax, load_class, passes, operation, taw)
    x = dict(rwc=rwc_eff, clay=clay_pct, sand=sand_pct, rain_today=rain_today_mm, rain_prev24=rain_prev24h_mm, tmax=tmax)
    code = int(c["status"])
    na = "not available"
    return {"status": na if code < 0 else str(STATUSES[code]),
            "access": na if code < 0 else str(STATUSES[int(c["access"])]),
            "suitability": na if code < 0 else str(STATUSES[int(c["suit"])]),
            "risk": None if code < 0 else int(c["risk"]),
            "reasons": _reasons(c, x, load_class, int(passes)), "origin": ORIGIN}
