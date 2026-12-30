"""Parametry silnika przejezdności. Tylko dane, bez logiki.

Przeniesione z FieldGo (EU Agri-Hackathon 2026, engine/params.py, wersja z 17.10.2026) bez zmian wartości,
z wyjątkiem: BUCKET.initial_date (data startu demo) zastąpione przez BUCKET.spinup_days; dopisane TRACK
i CLASS_REFERENCE (pojazdy cięższe niż maszyny rolnicze). Każda wartość to Param(value, unit, origin, source);
"assumption" = wartość robocza do kalibracji w terenie. Żaden inny plik pakietu nie wpisuje progów na sztywno.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Param:
    value: object
    unit: str = ""
    origin: str = "assumption"
    source: str = ""


def P(value, unit: str = "", source: str = "", origin: str = "assumption") -> Param:
    return Param(value, unit, origin, source)


# ---------------------------------------------------------------- maszyny rolnicze (FieldGo spec 6.1)
MACHINES = {
    "M1": dict(profile="Light tractor + mounted tool", mass_t=P(5, "t", "spec 6.1"),
               max_axle_t=P(3, "t", "spec 6.1"), load_class="L1",
               rate_ha_h=P(1.0, "ha/h", "spec 6.1"), empty_share=P(0.80, "", "spec 6.1"),
               operations="light cultivation, small drill"),
    "M2": dict(profile="Medium tractor + 3 m drill combination", mass_t=P(9, "t", "spec 6.1"),
               max_axle_t=P(5, "t", "spec 6.1"), load_class="L2",
               rate_ha_h=P(1.5, "ha/h", "spec 6.1"), empty_share=P(0.80, "", "spec 6.1"),
               operations="sowing (autumn/spring)"),
    "M3": dict(profile="Heavy tractor + 4-6 m cultivator/drill", mass_t=P(14, "t", "spec 6.1"),
               max_axle_t=P(8, "t", "spec 6.1"), load_class="L3",
               rate_ha_h=P(2.5, "ha/h", "spec 6.1"), empty_share=P(0.80, "", "spec 6.1"),
               operations="tillage, sowing"),
    "M4": dict(profile="Self-propelled sprayer, full tank", mass_t=P(14, "t", "spec 6.1"),
               max_axle_t=P(7, "t", "spec 6.1"), load_class="L3",
               rate_ha_h=P(8.0, "ha/h", "spec 6.1"), empty_share=P(0.55, "", "spec 6.1"),
               operations="spraying"),
    "M5": dict(profile="Combine harvester, full grain tank", mass_t=P(22, "t", "spec 6.1"),
               max_axle_t=P(13, "t", "spec 6.1"), load_class="L5",
               rate_ha_h=P(2.0, "ha/h", "spec 6.1"), empty_share=P(0.55, "", "spec 6.1"),
               operations="harvest"),
    "M6": dict(profile="Tractor + slurry tanker (~15 m3), full", mass_t=P(28, "t", "spec 6.1"),
               max_axle_t=P(10, "t", "spec 6.1"), load_class="L5",
               rate_ha_h=P(1.2, "ha/h", "spec 6.1"), empty_share=P(0.55, "", "spec 6.1"),
               operations="organic fertiliser"),
}
# Klasa wg maks. nacisku na oś (t); status.load_class_for_axle bierze górną granicę włącznie (jak FieldGo)
LOAD_CLASS_BOUNDS = {
    "L1": P((0, 4), "t", "spec 6.1"), "L2": P((4, 6), "t", "spec 6.1"),
    "L3": P((6, 8), "t", "spec 6.1"), "L4": P((8, 10), "t", "spec 6.1"),
    "L5": P((10, 999), "t", "spec 6.1"),
}

# ---------------------------------------------------------------- Saxton & Rawls 2006
SAXTON_RAWLS = {
    "theta1500t": P(dict(S=-0.024, C=0.487, OM=0.006, S_OM=0.005, C_OM=-0.013, S_C=0.068, const=0.031),
                    "m3/m3", "Saxton & Rawls 2006, SSSAJ 70:1569"),
    "theta1500_adj": P(dict(a=0.14, b=-0.02), "", "Saxton & Rawls 2006 (wilting point)"),
    "theta33t": P(dict(S=-0.251, C=0.195, OM=0.011, S_OM=0.006, C_OM=-0.027, S_C=0.452, const=0.299),
                  "m3/m3", "Saxton & Rawls 2006, SSSAJ 70:1569"),
    "theta33_adj": P(dict(a=1.283, b=-0.374, c=-0.015), "", "Saxton & Rawls 2006 (field capacity)"),
    "thetaS33t": P(dict(S=0.278, C=0.034, OM=0.022, S_OM=-0.018, C_OM=-0.027, S_C=-0.584, const=0.078),
                   "m3/m3", "Saxton & Rawls 2006 eq. 3 (moisture between saturation and 33 kPa)"),
    "thetaS33_adj": P(dict(a=0.636, b=-0.107), "", "Saxton & Rawls 2006 eq. 3"),
    "thetaS_sand": P(dict(a=-0.097, b=0.043), "", "Saxton & Rawls 2006 eq. 5: theta_S = theta33 + theta_S33 - 0.097 S + 0.043"),
    # Decision 17 Oct (Marek): field capacity at -10 kPa (pF 2.0), the European / Polish convention and Terranimo's.
    # theta at 10 kPa from the S&R power law psi = A theta^-B through 33 and 1500 kPa (S&R eq. 11-13), capped at
    # saturation. The S&R linear segment between saturation and 33 kPa was rejected (unrealistic for sands).
    "fc_kpa": P(10, "kPa", "decision 17 Oct: European FC (pF 2.0); Richards & Weaver 1944 (-10 kPa for sandy soils); "
                "EU-HYDI / euptf report theta at -100 hPa; Saxton & Rawls 2006 power law extended from 33 to 10 kPa"),
}

# ---------------------------------------------------------------- bilans wodny warstwy 0-30 cm
BUCKET = {
    "layer_depth_mm": P(300, "mm", "agreed defaults (0-30 cm)"),
    "spinup_days": P(90, "days", "assumption: the bucket starts full (W = FC) this many days before the first day "
                     "assessed, so the start state is forgotten (the 0-30 cm layer empties in weeks)"),
    "beta_taw_fraction": P(0.5, "", "spec 7.2 (beta = clip((W-WP)/(0.5 TAW), 0, 1))"),
    "saturated_flag_rain_mm": P(10, "mm", "spec 7.2"),
    "transient_k": P(0.1, "", "spec 7.2 (RWC_eff = RWC + k * min(1, P48/ref))"),
    "transient_ref_mm": P(20, "mm", "spec 7.2"),
    "evaporation_model": P("beta", "", "spec 7.2 default: ETa = ET0 x beta. Option 'fao56' (proposed 17 Oct): two-stage "
                           "evaporation of FAO-56 ch. 7 in the bare-soil months, see FAO56"),
}
# Opcja: dwustopniowe parowanie FAO-56 (Allen i in. 1998, rozdz. 7) w miesiącach z gołą glebą.
FAO56 = {
    "ze_m": P(0.10, "m", "FAO-56 ch. 7: depth of the evaporating surface layer 0.10-0.15 m"),
    "rew_mm": P([("sand_min", 85, 4.5), ("sand_min", 70, 6.0), ("sand_min", 50, 8.0), ("clay_min", 40, 10.0),
                 ("else", None, 9.0)], "mm", "FAO-56 Table 19 (midpoints): sand 2-7, loamy sand 4-8, sandy loam 6-10, "
                 "loam / silt loam 8-11, clay 8-12; first matching rule wins"),
    "ke_max": P(1.0, "", "FAO-56 gives Kc_max 1.05-1.30 after wetting; kept at 1.0 so stage 1 equals the default model "
                "and only the drying curve changes"),
    "bare_months": P((10, 11, 12, 1, 2, 3), "month", "assumption: Oct-Mar the soil is bare or under young winter "
                     "cereals (FAO-56 Kcb ini 0.15-0.3); Apr-Sep the crop transpires (default beta model)"),
}

# ---------------------------------------------------------------- GO / CAUTION / NO-GO (FieldGo spec 6.4)
# GO, gdy RWC_eff <= go; CAUTION, gdy <= caution; inaczej NO-GO
THRESHOLDS = {
    "L1": dict(go=P(1.00, "RWC", "spec 6.4"), caution=P(1.10, "RWC", "spec 6.4")),
    "L2": dict(go=P(0.95, "RWC", "spec 6.4"), caution=P(1.05, "RWC", "spec 6.4")),
    "L3": dict(go=P(0.90, "RWC", "spec 6.4"), caution=P(1.00, "RWC", "spec 6.4")),
    "L4": dict(go=P(0.85, "RWC", "spec 6.4"), caution=P(0.95, "RWC", "spec 6.4")),
    "L5": dict(go=P(0.80, "RWC", "spec 6.4"), caution=P(0.90, "RWC", "spec 6.4")),
}
TEXTURE_ADJUSTMENT = {
    "clay_min_pct": P(30, "%", "spec 6.4; Obour et al. 2017 (Soil Use Manage.): optimum tillage water ~0.9 x plastic "
                      "limit and on clays FC exceeds it, so a clay soil at FC is never GO"),
    "clay_delta": P(-0.05, "RWC", "spec 6.4"),
    "sand_min_pct": P(70, "%", "spec 6.4"), "sand_delta": P(+0.05, "RWC", "spec 6.4"),
}
RAIN_OVERRIDES = {
    "rain_today_nogo_mm": P(5, "mm", "spec 6.4: >= 5 mm today -> NO-GO"),
    "rain_prev24h_caution_mm": P(10, "mm", "spec 6.4: >= 10 mm in previous 24 h -> at best CAUTION"),
}
FROST = {
    "tmax_c": P(0, "degC", "spec 6.4: Tmax <= 0 -> frozen soil"),
    "traffic_go_classes": P(("L1", "L2", "L3"), "", "spec 6.4: frozen soil carries L1-L3 traffic"),
    "fertilising_nogo": P(True, "", "spec 6.4: any fertilising on frozen soil = NO-GO"),
}
# Ciężki ruch (L5) potrzebuje też deficytu wody SMD >= 10 mm w warstwie 0-30 cm, inaczej najwyżej CAUTION.
SMD_RULE = {
    "go_min_smd_mm": P(10, "mm", "Vero et al. 2014, Soil Use Manage. 30:69-77: SMD >= 10 mm safe for heavy slurry "
                       "tankers on grassland, no difference between drainage classes (adapted to our 0-30 cm layer)"),
    "classes": P(("L5",), "", "heavy traffic only (slurry tankers, combines): the machines of the Vero study"),
}
PASSES = {"threshold_delta_per_extra_pass": P(-0.03, "RWC", "spec 7.7 / agreed defaults"),
          "max_passes": P(3, "passes", "spec 7.7")}

# ---------------------------------------------------------------- naprężenie vs wytrzymałość (styl Terranimo)
_TN = "Terranimo introduction note (terranimo.dk, Schjønning, Lamandé, Lassen et al.)"
COMPACTION = {
    "wheels_per_axle": P(2, "wheels", "assumption: single tyres, one wheel at each end of the axle"),
    "carcass_kpa": P(15, "kPa", "assumption: mean ground pressure = inflation pressure + carcass stiffness. FRIDA "
                     "example 710/70R42 at 4.3 t: 53-75 kPa at 40-80 kPa inflation (-5...+13 kPa); measured MGP was "
                     "~36% above Terranimo (Calleja-Huerta et al. 2023, STR 233:105790) -> kept on the safe side"),
    "depths_m": P((0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8), "m", _TN + ": report depths"),
    "topsoil_max_m": P(0.25, "m", _TN + ": strength 67 kPa at 0.1-0.2 m (plough layer), 76 kPa at 0.3-0.8 m"),
    "nu_by_pf": P(((1.7, 6.0), (2.0, 5.0), (2.7, 4.0), (4.2, 3.0)), "",
                  _TN + ": Söhne (1953) concentration factor by pF (soft / firm / hard / wilting); linear in between"),
    "pf_min": P(1.0, "pF", "assumption: wettest state used (RWC_eff above 1 after rain)"),
    "pf_max": P(4.2, "pF", "permanent wilting point"),
    "pc_ref_kpa": P({"topsoil": 67.0, "subsoil": 76.0}, "kPa",
                    _TN + ": soil strength (precompression stress) at pF 2, typical bulk density; independent of clay"),
    "pc_clay_pf_slope": P(0.0294, "log10 kPa per % clay per pF unit",
                          "fitted to the 4 anchor points of the " + _TN + " (300 kPa at pF 4.2 / 3.1 and 20 kPa at "
                          "pF 0.2 / 1.1 for 10 / 20% clay); approximates, but is not, the Terranimo PTF"),
    "clay_calibrated_pct": P((4.0, 20.0), "%", "Danish strength data 4-17% clay, anchors at 10 and 20%: outside, clay "
                             "is capped and the result is flagged"),
    "sci_yellow_max": P(0.18, "SCI", _TN + ": SCI = log10(stress/strength); green <= 0, yellow up to 1.5 x strength "
                        "(~0.18), red above. (Terranimo light, Stettler et al. 2014, uses 50% / 110% borders.)"),
    "rule_stress_kpa": P(50.0, "kPa", "Schjønning et al. 2012 (Soil Use Manage.), cited by Calleja-Huerta et al. "
                         "2023: below 50 kPa at 50 cm minimises the risk of subsoil compaction"),
    "rule_depth_m": P(0.5, "m", "Schjønning et al. 2012 (see rule_stress_kpa)"),
    "rule_min_subsoil_class": P("yellow", "", "decision 17 Oct: the strength-free rule is the main subsoil test - if "
                                "50 kPa at 50 cm is exceeded the subsoil is at least yellow, whatever the strength estimate"),
    # Optional subsoil bulk density (farmer, lab or SoilGrids 30-60 cm): subsoil strength from Schjønning & Lamandé 2018
    # sqrt(Pc) = a + b*BD + c*clay + d*clay*pF (clay as fraction, pF from hPa), as in R package soilphysics::soilStrength2
    "pc_bd_model": P(dict(a=-26.51, b=25.57, c=-20.40, d=10.26), "sqrt(kPa)",
                     "Schjønning & Lamandé 2018, Geoderma 320:115-125 (coefficients via soilphysics soilStrength2)"),
    "pc_bd_pf_range": P((1.78, 3.08), "pF", "model range 60-1200 hPa (soilphysics documentation); pF clamped"),
    "pc_bd_min_kpa": P(10.0, "kPa", "floor so that the strength stays positive outside the model range"),
    "min_field_bar": P(0.8, "bar", "assumption: lowest field pressure we suggest; the tyre's load/pressure table rules"),
    "pressure_step_bar": P(0.1, "bar", "search step for the 'lower tyre pressure' lever"),
    "class_to_status": P({"green": "GO", "yellow": "CAUTION", "red": "NO-GO"}, "",
                         "FieldGo 6.8.3: klasa podglebia (trwała szkoda) -> wiersz statusu; uprawiana warstwa orna "
                         "zwykle przekracza swoją wytrzymałość (notatka Terranimo)"),
}

# ---------------------------------------------------------------- pojazdy cięższe niż maszyny rolnicze
# Klasy L1-L5 i progi RWC_eff (THRESHOLDS) opisują maszyny rolnicze do ok. 13 t na oś (kombajn M5). Powyżej
# tej granicy wynik z progów dostaje adnotację, a o nośności decyduje ścieżka fizyczna (compaction.py).
CLASS_REFERENCE = {
    "max_axle_t": P(13, "t", "FieldGo spec 6.1: najcięższa maszyna referencyjna (kombajn, pełny zbiornik)"),
}
# Gąsienice: średni nacisk na grunt = ciężar / powierzchnia styku obu gąsienic. Naprężenie w profilu liczone jak
# pod kołem, dla koła o tej samej powierzchni co ślad jednej gąsienicy.
TRACK = {
    "n_tracks": P(2, "", "assumption: dwie gąsienice"),
    "peak_note": P("mean ground pressure; real peaks under the road wheels are higher", "",
                   "assumption: rozkład nacisku pod gąsienicą jest nierówny (koła jezdne)"),
    "shape_note": P("equivalent circle of the same area as one track: for a long, narrow track it overestimates the "
                    "stress at depth (conservative for the subsoil)", "", "assumption"),
}
DEFAULT_TYRE_BAR = P({"L1": 1.0, "L2": 1.2, "L3": 1.4, "L4": 1.8, "L5": 2.0}, "bar",
                     "FieldGo GO_NOW_MODEL: typowe ciśnienie w polu wg klasy nacisku, gdy nie podano")


# ------------------------------------------------------------------------------------------------ rejestr modelu
# Stałe modelu przekraczalności strojone w testach z danymi (grudzień 2026). Pochodzenie: "calibrated" (wybrane na
# danych, z datą i wynikiem testu), "literature" (z publikacji), "assumption" (robocze, do sprawdzenia w terenie).
# Moduły czytają wartości stąd; notatki z testów w projekcie (claude/*.md).
MODEL = {
    # radar i tło (area.py)
    "organic_hand_m": P(1.0, "m", "2z/3z na dnie doliny = torf/mursz; Biebrza 17.12.2026, AUC wiosna z BDOT", "calibrated"),
    "low_veg_m": P(2.0, "m", "las z radaru niższy niż 2 m (CHM) = szuwar/zarośla; Biebrza 17.12.2026", "calibrated"),
    "leaf_min_db": P(1.5, "dB", "wiosenny wzrost VV = podtopienia (pilotaż Białowieża)", "assumption"),
    "bg_hand_m": P(2.0, "m", "HAND, poniżej którego teren to dno doliny (liniowo do 0 m)", "assumption"),
    "bg_spring_share": P(0.4, "", "udział sygnału wiosennego w tle; AUC z BDOT Białowieża 0,94, Barycz 0,85", "calibrated"),
    "radar_spatial_weight": P({0: 0.0, 1: 1.0, 2: 0.25, 3: 0.25}, "",
                              "rozrzut przestrzenny radaru wg pory (zima 0: AUC zima Biebrza/Kodeń lepsze); 17.12.2026",
                              "calibrated"),
    # zanik anomalii radaru (daily.py)
    "anomaly_tau_d": P(10.0, "d", "RMSE prognozy wstecz: Białowieża 0,204->0,201, Barycz 0,264->0,254; 13.12.2026",
                       "calibrated"),
    "anomaly_rain_mm": P(50.0, "mm", "opad zacierający anomalię; jw.", "calibrated"),
    # niepewność (risk.py)
    "sigma_bias": P(0.35, "ln RCI", "błąd wspólny bez kalibracji (WES + VCI orientacyjne)", "assumption"),
    "sigma_bias_calibrated": P(0.20, "ln RCI", "po kalibracji mnożnika RCI pomiarami", "assumption"),
    "sigma_local": P(0.20, "ln RCI", "błąd lokalny przy pełnej wadze radaru", "assumption"),
    "sigma_local_no_radar": P(0.35, "ln RCI", "błąd lokalny bez radaru", "assumption"),
    "sigma_per_day": P(0.03, "ln RCI/d", "przyrost błędu na dzień od sceny", "assumption"),
    "corr_m": P(200.0, "m", "zasięg korelacji błędu lokalnego", "assumption"),
    # woda z radaru (flood.py)
    "flood_max_age_d": P(12, "d", "najstarsza scena dla wody z radaru", "assumption"),
    "stage_flood_q": P(75, "percentyl", "zalew ze stanu rzeki: HAND < (stan - percentyl stanów)/100 m = NO-GO; "
                       "wiosna 2024-25, AUC NO-GO z BDOT: Biebrza 0,71->0,75, Narew (kontrola) 0,55->0,72", "calibrated"),
    "stage_flood_max_share": P(0.70, "udział", "reguła stanu rzeki wyłączona, gdy przy stanie z 95. percentyla zalewa "
                               "więcej terenu otwartego (Barycz 74%: płaskie dno, rowy, rzeka regulowana; Biebrza 57%, "
                               "Narew 34%, Białowieża 29%)", "assumption"),
    "flood_min_px": P(3, "px", "najmniejsza plama wody; F1 z S2 (Barycz) 0,86 cała woda, 0,26 okresowa", "calibrated"),
    # zmarzlina (frost.py)
    "frozen_c": P(-0.5, "°C", "izoterma zamarzania gleby", "literature"),
    "thaw_c": P(0.5, "°C", "powierzchnia rozmarznięta", "assumption"),
    "thaw_top_min_cm": P(2.0, "cm", "rozmarznięty wierzch, od którego są roztopy", "assumption"),
    # bariery (barriers.py)
    "barrier_bg": P(0.5, "", "próg wskaźnika tła obiektu bariery", "assumption"),
    "barrier_min_ha": P(2.0, "ha", "najmniejszy obiekt bariery", "assumption"),
    "barrier_gap_bei": P(0.5, "", "BEI, poniżej którego bariera ma lukę", "assumption"),
    # trasy (routing.py)
    "caution_slowdown": P(2.0, "x", "spowolnienie w CAUTION", "assumption"),
    "unpaved_rci_factor": P(1.5, "x", "nośność ubitego śladu drogi gruntowej", "assumption"),
    "gravel_rci_factor": P(3.0, "x", "nośność drogi szutrowej", "assumption"),
    "corridor_linear_m": P(4.0, "m", "szerokość obiektu liniowego (droga, dukt)", "assumption"),
    # nośność (mobility.py)
    "go_margin": P(1.25, "x VCI", "zapas nośności dla GO", "assumption"),
    "peat_rci": P((120.0, 40.0, 12.0), "RCI", "torf przy WP, FC i nasyceniu; do pomiaru penetrometrem", "assumption"),
    "frozen_required_cm": P({"osobowy": 7.5, "terenowy": 7.5, "gasienicowy_lekki": 7.5, "ciezarowy_drogowy": 20.0,
                             "ciezarowy_terenowy": 20.0, "gasienicowy_ciezki": 25.0}, "cm",
                            "grubość zmarzliny niosącej pojazd (wytyczne zimowe, orientacyjnie)", "literature"),
    # woda gruntowa (groundwater.py)
    "woda_gruntowa": P(dict(ddf=2.5, t_snow=0.5, taw_min=60.0, taw_org=110.0, sy_min=0.12, sy_org=0.35, tau=30.0, L=0.5,
                            h0=1.0, d_ext=0.8, base_extra=0.7, d_max=3.0, pond=0.3, kc=1.0, tau_s=3.0, tau_r=10.0,
                            kr=0.0), "",
                       "kalibracja 17.12.2026: kontrast dolina-wysoczyzna z radarem 0,26 -> 0,49 (4 obszary, wybór na 3, "
                       "ocena na 4.); odsączalność torfu Baird i in. 2024", "calibrated"),
    "rok_k": P(0.03, "RWC / odch. std", "poprawka mokry/suchy rok; błąd prognozy wstecz 0,1040 -> 0,1031", "calibrated"),
    "river_min_gain": P(0.10, "", "o tyle rzeka musi poprawić zgodność zalewu z wodą z radaru", "assumption"),
    "organic_no_map_hand_m": P(0.5, "m", "bez mapy glebowej: dno doliny (HAND poniżej) liczone jak mursz/torf; luka wykryta "
                               "na obszarze kontrolnym Narew 18.12.2026 (mokradła BDOT: 67% z HAND<0,5, reszta 28%)",
                               "assumption"),
    "organic_om_pct": P(15.0, "%", "materia organiczna, od której gleba liczona jak torf", "assumption"),
}
