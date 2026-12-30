"""Przejezdność terenu dla pojazdów drogowych i terenowych (nie rolniczych): nośność gleby RCI kontra VCI pojazdu.

Metoda WES/NRMM w uproszczeniu:
  1. tekstura (SoilGrids) -> przybliżona klasa USCS (bez granic plastyczności, więc tylko przybliżenie),
  2. wilgotność objętościowa 0-30 cm (bilans wodny albo mapa z radaru) -> wilgotność wagowa m_g [%],
  3. RCI = exp(a' + b' ln m_g)  (Mason & Baylot 2016, ERDC/GSL TN-16-1, tab. 1; RCI w jednostkach CI, psi),
  4. porównanie z VCI pojazdu dla 1 i 50 przejazdów (VCI_n interpolowane log-liniowo):
       RCI >= margines * VCI_n -> GO,   VCI_n <= RCI < margines * VCI_n -> CAUTION,   RCI < VCI_n -> NO-GO.

VCI kategorii to wartości ORIENTACYJNE typowe dla klasy pojazdu, nie dla konkretnego modelu. Do kalibracji
penetrometrem i próbnymi przejazdami. Warstwa krytyczna w metodzie WES to zwykle 0-15 cm; model wody ma 0-30 cm.
"""
from __future__ import annotations

import numpy as np

from trafficability import hydraulics
from trafficability.params import MODEL as _MODEL

PSI_KPA = 6.895
RCI_MAX = 300.0          # powyżej tej wartości nośność nie ogranicza żadnej kategorii
GO_MARGIN = _MODEL["go_margin"].value   # rejestr: params.MODEL
PARTICLE_DENSITY = 2.65

# USCS: (a', b', m_residual %, m_saturated %) — Mason & Baylot 2016, tab. 1
# Gęstość objętościowa sucha [g/cm3] klas z tej samej tabeli (gamma_d lb/ft3 / 62,43): przeliczenie wilgotności
# objętościowej na wagową w gęstości, w której regresja była dopasowana.
CLASS_BD = {"SW": 1.50, "SP": 1.50, "SM": 1.50, "SC": 1.56, "SM-SC": 1.61, "CL": 1.39, "ML": 1.18, "CL-ML": 1.34,
            "CH": 1.37, "MH": 1.06, "OL": 1.24, "OH": 0.84}
RCI_COEF = {
    "SW": (3.97, 0.815, 1.6, 34.7), "SP": (3.987, 0.815, 1.6, 34.7),
    "SM": (12.542, -2.955, 2.6, 40.8), "SC": (12.542, -2.955, 5.6, 41.9), "SM-SC": (12.542, -2.955, 4.8, 41.8),
    "CL": (15.506, -3.530, 3.6, 46.9), "ML": (11.936, -2.407, 2.6, 53.7), "CL-ML": (14.236, -3.137, 2.6, 46.8),
    "CH": (13.686, -2.705, 7.1, 47.5), "MH": (23.641, -5.191, 3.8, 54.7),
    "OL": (17.399, -3.584, 3.0, 62.7), "OH": (12.189, -1.942, 4.1, 89.2),
}

# Kategorie pojazdów: VCI1 / VCI50 w jednostkach RCI (psi). Orientacyjne, do kalibracji.
CATEGORIES = {
    "osobowy": {"snow": (0.15, 0.30), "heavy": False, "label": "Osobowy 2×4 (do ~2 t)", "vci1": 50, "vci50": 95, "slippery": True,
                "note": "niski prześwit, opony szosowe"},
    "terenowy": {"snow": (0.30, 0.50), "heavy": False, "label": "Terenowy 4×4 / pick-up (2–3,5 t)", "vci1": 30, "vci50": 65, "slippery": False,
                 "note": "napęd na 4 koła, opony AT"},
    "ciezarowy_drogowy": {"snow": (0.25, 0.40), "heavy": True, "label": "Ciężarówka drogowa 4×2 / 6×2 (12–26 t)", "vci1": 45, "vci50": 85,
                          "slippery": True, "note": "transport zaopatrzenia, straż, dźwigi; napęd na jedną oś"},
    "ciezarowy_terenowy": {"snow": (0.50, 0.80), "heavy": True, "label": "Ciężarówka terenowa 6×6 / 8×8 (15–35 t)", "vci1": 30, "vci50": 60,
                           "slippery": False, "note": "napęd na wszystkie osie, regulacja ciśnienia w oponach"},
    "gasienicowy_ciezki": {"snow": (0.60, 1.00), "heavy": True, "label": "Ciężki gąsienicowy (40–70 t)", "vci1": 25, "vci50": 50, "slippery": False,
                           "note": "duża masa, nacisk ok. 80–110 kPa"},
    "gasienicowy_lekki": {"snow": (1.00, 1.50), "heavy": False, "label": "Lekki gąsienicowy / przegubowy (do ~10 t)", "vci1": 12, "vci50": 25,
                          "slippery": False, "note": "niski nacisk, pojazdy bagienne i śnieżne"},
}
# Minimalna grubość zmarzliny [cm], po której pojazd jedzie jak po nośnym gruncie (robocze). USDA Forest Service:
# 7,5 cm dla małego i 15 cm dla dużego sprzętu zrębowego; ciężarówki i ciężkie gąsienicowe więcej (Shoop 1995:
# potrzebna grubość rośnie z obciążeniem). Cieńsza zmarzlina = skorupa: ciężkie co najmniej CAUTION, lekkie wg gruntu.
FROZEN_REQUIRED_CM = _MODEL["frozen_required_cm"].value   # rejestr: params.MODEL


def frost_arg(info: dict | None):
    """Argument mrozu do status_grid z opisu dnia: słownik ze stanem i grubością zmarzliny (albo sam stan)."""
    if not info:
        return None
    if info.get("zmarzlina_cm") is None:
        return info.get("frost")
    return {"frost": info.get("frost"), "zmarzlina_cm": info.get("zmarzlina_cm")}


def frost_for(frost_state, category: str):
    """(stan dla pojazdu, grubość) — stan 'zmarzlina'/'skorupa' rozstrzyga grubość zmarzliny, gdy jest znana."""
    cm = None
    if isinstance(frost_state, dict):
        cm = frost_state.get("zmarzlina_cm")
        frost_state = frost_state.get("frost")
    if cm is not None and frost_state in ("zmarzlina", "skorupa"):
        frost_state = "zmarzlina" if cm >= FROZEN_REQUIRED_CM.get(category, 15.0) else "skorupa"
    return frost_state, cm


# "snow": (głębokość śniegu [m] dla CAUTION, dla NO-GO) — orientacyjnie, wg prześwitu i napędu;
# "heavy": cienka zmarznięta skorupa nie przenosi nacisku, liczy się grunt pod nią.
# Nachylenie [°]: (limit na suchym, limit na mokrym/słabym gruncie). Powyżej limitu NO-GO, od 70% limitu CAUTION.
# Roboczo, z typowych zdolności pokonywania wzniesień i z tego, że na mokrej trawie/glinie przyczepność spada
# o połowę; pojazdy z napędem na jedną oś mają najniższe limity. Dotyczy terenu poza drogami.
SLOPE_LIMITS = {"osobowy": (15.0, 8.0), "terenowy": (30.0, 18.0), "ciezarowy_drogowy": (12.0, 6.0),
                "ciezarowy_terenowy": (25.0, 15.0), "gasienicowy_ciezki": (30.0, 20.0), "gasienicowy_lekki": (30.0, 22.0)}
SLOPE_WET_MARGIN = 1.5            # grunt "mokry" dla stoków: nośność poniżej 1,5 x VCI
SLIPPERY_RAIN_MM = 10.0   # dzień z takim deszczem na glebach drobnoziarnistych: GO -> CAUTION dla napędu na jedną oś
FROST_TMAX_C = -2.0
OM_MAX_SR = 8.0           # zakres ważności Saxton & Rawls 2006
PEAT_RCI = _MODEL["peat_rci"].value   # rejestr: params.MODEL
PEAT = {"bd": 0.25, "theta_s": 0.85, "theta_fc": 0.70, "theta_wp": 0.30}   # orientacyjnie, torf niski


USCS_CODES = tuple(RCI_COEF)          # kolejność kodów w mapach klasy gleby


def uscs_from_texture(sand_pct, clay_pct, om_pct=0.0):
    """Przybliżona klasa USCS z samej tekstury (bez Atterberga). Torf (OM >= 20%) -> OH. Gleb próchnicznych nie
    przenosimy do OL: regresja OL przy wilgotności z Saxton & Rawls dawała mursz mocniejszy od piasku obok;
    próchnica działa przez hydraulikę (większa porowatość -> mokrzej po deszczu -> słabiej).
    Skalary -> str, tablice -> tablica str."""
    sand, clay = np.asarray(sand_pct, dtype=float), np.asarray(clay_pct, dtype=float)
    om = np.asarray(0.0 if om_pct is None else om_pct, dtype=float)
    fines = 100.0 - sand
    out = np.select(
        [om >= 20, (fines < 50) & (fines < 12), (fines < 50) & (clay < 7), (fines < 50) & (clay >= 15),
         fines < 50, clay >= 40, clay >= 20, clay >= 10],
        ["OH", "SP", "SM", "SC", "SM-SC", "CH", "CL", "CL-ML"], default="ML")
    return str(out) if out.ndim == 0 else out


def soil_props(sand_pct, clay_pct, om_pct) -> dict:
    """Stałe gleby potrzebne do RCI: klasa, gęstość objętościowa, wilgotności graniczne (objętościowe).
    Działa dla skalarów (punkt) i tablic (mapa SoilGrids)."""
    from trafficability import params as prm
    sand, clay = np.asarray(sand_pct, dtype=float), np.asarray(clay_pct, dtype=float)
    om_raw = np.asarray(2.0 if om_pct is None else om_pct, dtype=float)
    uscs = np.asarray(uscs_from_texture(sand, clay, om_raw))
    om = np.minimum(om_raw, OM_MAX_SR)            # zakres Saxton & Rawls
    th_s = np.asarray(hydraulics.saturation(sand, clay, om), dtype=float)
    lay = hydraulics.layer(sand, clay, om)
    depth = float(prm.BUCKET["layer_depth_mm"].value)
    fc = np.asarray(lay["fc_mm"], dtype=float) / depth
    wp = np.asarray(lay["wp_mm"], dtype=float) / depth
    bd = np.vectorize(lambda c: CLASS_BD[str(c)], otypes=[float])(uscs) if uscs.ndim else np.asarray(CLASS_BD[str(uscs)])
    peat = uscs == "OH"                           # torf: typowe wartości dla torfu niskiego
    bd, th_s = np.where(peat, PEAT["bd"], bd), np.where(peat, PEAT["theta_s"], th_s)
    fc, wp = np.where(peat, PEAT["theta_fc"], fc), np.where(peat, PEAT["theta_wp"], wp)
    if uscs.ndim == 0:
        return {"uscs": str(uscs), "bd": float(bd), "theta_s": float(th_s), "theta_fc": float(fc), "theta_wp": float(wp)}
    return {"uscs": uscs, "bd": bd, "theta_s": th_s, "theta_fc": fc, "theta_wp": wp}


def theta_from_rwc(rwc_eff, props: dict, transient_k: float = 0.1, saturated=None):
    """RWC_eff -> wilgotność objętościowa. Do 1: między WP a FC; nadwyżka (deszcz z 48 h, mapa radarowa)
    przesuwa w stronę nasycenia; dzień nasycony = theta_S."""
    r = np.asarray(rwc_eff, dtype=float)
    wp, fc, ts = props["theta_wp"], props["theta_fc"], props["theta_s"]
    th = np.where(r <= 1.0, wp + np.clip(r, 0.0, None) * (fc - wp),
                  fc + np.clip((r - 1.0) / transient_k, 0.0, 1.0) * (ts - fc))
    if saturated is not None:
        th = np.where(np.asarray(saturated, dtype=bool), ts, th)
    return np.where(np.isfinite(r), th, np.nan)


def rci(theta_v, props: dict):
    """Rating cone index (psi) z wilgotności objętościowej. props skalarne albo tablicowe (jak theta_v)."""
    th = np.asarray(theta_v, dtype=float)
    uscs = np.asarray(props["uscs"])
    if uscs.ndim:
        table = np.array([RCI_COEF[c] for c in USCS_CODES])
        idx = np.array([USCS_CODES.index(str(c)) for c in np.unique(uscs)])
        coef = np.empty(uscs.shape + (4,))
        for code, i in zip(np.unique(uscs), idx):
            coef[uscs == code] = table[i]
    else:
        coef = np.array(RCI_COEF[str(uscs)])
    a, b, m_res, m_sat = (coef[..., k] for k in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        mg = np.clip(th / props["bd"] * 100.0, m_res, m_sat)
        out = np.minimum(np.exp(a + b * np.log(mg)), RCI_MAX)
        # torf: log-liniowo między WP, FC i nasyceniem (przybliżenie; NRMM liczy muskeg osobno)
        wp, fc, ts = (props.get(k, PEAT[k]) for k in ("theta_wp", "theta_fc", "theta_s"))
        l0, l1, l2 = np.log(PEAT_RCI)
        f1 = np.clip((th - wp) / np.maximum(fc - wp, 1e-6), 0, 1)
        f2 = np.clip((th - fc) / np.maximum(ts - fc, 1e-6), 0, 1)
        peat_r = np.exp(np.where(th <= fc, l0 + (l1 - l0) * f1, l1 + (l2 - l1) * f2))
    out = np.where(uscs == "OH", peat_r, out)
    return np.where(np.isfinite(th), out, np.nan)


def vci(category: str, passes: int = 1) -> float:
    c = CATEGORIES[category]
    n = max(1, int(passes))
    if n == 1:
        return float(c["vci1"])
    f = min(1.0, np.log(n) / np.log(50))
    return float(c["vci1"] + (c["vci50"] - c["vci1"]) * f) if n <= 50 else float(c["vci50"])


def classify(rci_psi, category: str, passes: int = 1, rain_today_mm=0.0, fine_soil: bool = True):
    """Status: 0 GO, 1 CAUTION, 2 NO-GO, -1 brak danych. Wektorowo."""
    r = np.asarray(rci_psi, dtype=float)
    v = vci(category, passes)
    st = np.where(r >= GO_MARGIN * v, 0, np.where(r >= v, 1, 2))
    if CATEGORIES[category]["slippery"]:
        wet = np.asarray(rain_today_mm, dtype=float) >= SLIPPERY_RAIN_MM
        st = np.where((st == 0) & wet & np.asarray(fine_soil, dtype=bool), 1, st)
    return np.where(np.isfinite(r), st, -1).astype(int)


STATUS = {0: "GO", 1: "CAUTION", 2: "NO-GO", -1: None}


def snow_status(snow_m, category: str) -> int:
    if snow_m is None:
        return -1
    c, n = CATEGORIES[category]["snow"]
    return 2 if snow_m >= n else (1 if snow_m >= c else 0)


def frost_adjust(st: int, rci_now: float, frost: str | None, category: str, props: dict, passes: int = 1,
                 rci_scale: float = 1.0):
    """Zmarzlina, skorupa i roztopy: nowy status, RCI do pokazania i powód. frost: stan albo słownik z grubością."""
    frost, cm = frost_for(frost, category)
    if frost == "zmarzlina":
        return 0, rci_now, "zmarzlina_nosna"
    if frost == "skorupa":
        if CATEGORIES[category]["heavy"]:
            return max(st, 1), rci_now, "cienka_skorupa_grunt_pod_spodem"
        if cm is not None:
            return st, rci_now, "cienka_skorupa_liczy_sie_grunt"
        return 0, rci_now, "skorupa_lekkie_pojazdy"
    if frost == "roztopy":
        r_sat = float(rci(props["theta_s"], props)) * rci_scale
        s2 = int(classify(np.array([r_sat]), category, passes)[0])
        return max(st, s2), r_sat, "roztopy_woda_nad_zmarzlina"
    return st, rci_now, None


# Nadmiar wody ponad pojemność polową w warstwie 0-30 cm, odpływający w tempie ograniczonym przez glebę.
# Zastępuje zero-jedynkową flagę "gleba nasycona po >= 10 mm deszczu" z bilansu FieldGo, która po każdym większym
# deszczu robiła z całego obszaru bagno. DRAIN_FRAC: jaka część Ks (Saxton & Rawls) faktycznie odprowadza nadmiar
# z warstwy w ciągu doby (ogranicza ją warstwa niżej i wody gruntowe) — dobrana na archiwum radaru, patrz walidacja.
DRAIN_FRAC = 0.05


def excess_water(b: dict, weather: list, sand_pct, clay_pct, om_pct, drain_frac: float | None = None) -> np.ndarray:
    """Udział nadmiaru (0..1, 1 = cała porowatość ponad FC wypełniona) dla dni i punktów bilansu b."""
    from trafficability import bucket
    from trafficability import params as prm
    drain_frac = DRAIN_FRAC if drain_frac is None else drain_frac
    w = bucket.clean_weather(weather)
    P, ET0 = np.nan_to_num(w["P"]), np.nan_to_num(w["ET0"])
    depth = float(prm.BUCKET["layer_depth_mm"].value)
    sand, clay = np.atleast_1d(np.asarray(sand_pct, float)), np.atleast_1d(np.asarray(clay_pct, float))
    om = np.minimum(np.atleast_1d(np.asarray(om_pct, float)), OM_MAX_SR)
    fc = np.asarray(b["fc_mm"], float)
    cap = np.maximum((np.asarray(hydraulics.saturation(sand, clay, om), float) * depth) - fc, 1.0)
    drain = np.asarray(hydraulics.ksat_mm_h(sand, clay, om), float) * 24.0 * drain_frac
    W = np.asarray(b["W_mm"], float)
    n = W.shape[0]
    E = np.zeros_like(fc)
    out = np.zeros_like(W)
    for t in range(n):
        prev = W[t - 1] if t else W[0]
        surplus = np.maximum(0.0, prev + P[t] - ET0[t] - fc)       # woda, której warstwa nie zmieściła do FC
        E = np.minimum(np.maximum(E - drain, 0.0) + surplus, cap)
        out[t] = E / cap
    return np.where(np.isfinite(W), out, np.nan)


def wet_rwc(b: dict, weather: list, sand_pct, clay_pct, om_pct, transient_k: float = 0.1,
            drain_frac: float | None = None) -> np.ndarray:
    """RWC "do nośności": RWC bilansu (<= 1) + transient_k * udział nadmiaru — skala zgodna z theta_from_rwc
    (1 = pojemność polowa, 1 + k = nasycenie)."""
    x = excess_water(b, weather, sand_pct, clay_pct, om_pct, drain_frac)
    return np.minimum(np.asarray(b["RWC"], float), 1.0) + transient_k * x


def slope_status(slope_deg, category: str, wet) -> np.ndarray:
    """Status samego nachylenia: 0/1/2, -1 brak danych."""
    s = np.asarray(slope_deg, dtype=float)
    dry, wetl = SLOPE_LIMITS[category]
    lim = np.where(np.asarray(wet, dtype=bool), wetl, dry)
    st = np.where(s > lim, 2, np.where(s > 0.7 * lim, 1, 0))
    return np.where(np.isfinite(s), st, -1).astype(int)


def status_grid(rci_psi, category: str, props: dict, passes: int = 1, rain_today_mm=0.0, fine_soil=True,
                frost_state: str | None = None, snow_m=None, rci_scale: float = 1.0, slope_deg=None):
    """Status mapy (0/1/2, -1 brak) dla jednego dnia: nośność + zmarzlina/skorupa/roztopy + śnieg."""
    r = np.asarray(rci_psi, dtype=float)
    st = classify(r, category, passes, rain_today_mm, fine_soil)
    ok = np.isfinite(r)
    frost_state, frost_cm = frost_for(frost_state, category)
    if frost_state == "zmarzlina":
        st = np.where(ok, 0, st)
    elif frost_state == "skorupa":
        if CATEGORIES[category]["heavy"]:
            st = np.where(ok, np.maximum(st, 1), st)
        elif frost_cm is None:                     # bez grubości: jak dotąd, skorupa niesie lekkie pojazdy
            st = np.where(ok, 0, st)
    elif frost_state == "roztopy":
        r_sat = rci(np.broadcast_to(props["theta_s"], r.shape), props) * rci_scale
        st = np.where(ok, np.maximum(st, classify(r_sat, category, passes)), st)
    sn = snow_status(snow_m, category)
    if sn > 0:
        st = np.where(ok, np.maximum(st, sn), st)
    if slope_deg is not None:
        wet = (r < SLOPE_WET_MARGIN * vci(category, passes)) & (frost_state != "zmarzlina")
        ss = slope_status(slope_deg, category, wet)
        st = np.where(ok & (ss >= 0), np.maximum(st, ss), st)
    return st.astype(int)


def assess_series(soil: dict, weather: list, category: str, passes: int = 1, first_day=None,
                  frost: dict | None = None, rci_scale: float = 1.0) -> list:
    """Dzień po dniu dla punktu: bilans wodny -> RCI -> status; opcjonalnie zmarzlina/roztopy/śnieg
    (frost: {data: {frost, snow_m, ...}} z trafficability.frost.fetch)."""
    from trafficability import bucket
    from trafficability import params as prm
    if category not in CATEGORIES:
        raise ValueError(f"nieznana kategoria: {category}")
    om = soil.get("om_pct", 2.0)
    props = soil_props(soil["sand_pct"], soil["clay_pct"], om)
    b = bucket.run(soil["sand_pct"], soil["clay_pct"], min(float(om), OM_MAX_SR), weather)
    k = prm.BUCKET["transient_k"].value
    wr = wet_rwc(b, weather, soil["sand_pct"], soil["clay_pct"], om, k)[:, 0]
    th = theta_from_rwc(wr, props, k)
    xs = (wr - np.minimum(b["RWC"][:, 0], 1.0)) / k
    r = rci(th, props) * rci_scale
    fine = not props["uscs"].startswith("S")
    st = classify(r, category, passes, b["rain_today_mm"], fine)
    tmax = np.asarray(b["tmax_c"], dtype=float)
    v = vci(category, passes)
    out = []
    for i, d in enumerate(b["dates"]):
        if first_day is not None and d < first_day:
            continue
        reasons = []
        if st[i] == 2:
            reasons.append("nosnosc_ponizej_VCI")
        elif st[i] == 1:
            reasons.append("deszcz_sliska_nawierzchnia" if r[i] >= GO_MARGIN * v else "nosnosc_blisko_VCI")
        if np.isfinite(xs[i]) and xs[i] >= 0.8:
            reasons.append("gleba_nasycona")
        s_i, r_i = int(st[i]), float(r[i])
        f = (frost or {}).get(d)
        if f is not None:
            s_new, r_i, why = frost_adjust(s_i, r_i, frost_arg(f), category, props, passes, rci_scale)
            if why:
                reasons = [x for x in reasons if x != "deszcz_sliska_nawierzchnia"] if s_new == 0 else reasons
                if s_new == 0:
                    reasons = [x for x in reasons if x not in ("nosnosc_ponizej_VCI", "nosnosc_blisko_VCI", "gleba_nasycona")]
                reasons.append(why)
            sn = snow_status(f.get("snow_m"), category)
            if sn > 0:
                reasons.append("snieg_gleboki" if sn == 2 else "snieg")
            s_i = max(s_new, sn)
        elif np.isfinite(tmax[i]) and tmax[i] <= FROST_TMAX_C:
            reasons.append("mroz_nie_modelowany")
        out.append({"date": d.isoformat(), "rain_mm": round(float(b["rain_today_mm"][i]), 1),
                    "rwc_eff": None if not np.isfinite(wr[i]) else round(float(wr[i]), 2),
                    "rci": None if not np.isfinite(r_i) else round(r_i), "vci": round(v), "status": STATUS[s_i],
                    "frost": None if f is None else f.get("frost"), "snow_m": None if f is None else f.get("snow_m"),
                    "t_gleby_c": None if f is None else f.get("t_top_c"), "reasons": reasons})
    return out
