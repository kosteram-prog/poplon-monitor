"""Mapy GO/NO-GO na dziś i kolejne dni dla obszaru terenu.

Ostatnia scena radaru daje przestrzenny obraz wilgotności (gdzie jest mokrzej niż wynika z gleby). Między scenami
i w prognozie wilgotność prowadzi bilans wodny liczony osobno dla każdej gleby obszaru (pogoda z jednego punktu):

    RWC(piksel, dzień) = RWC_bilans(gleba piksela, dzień) + anomalia_radaru(piksel) * 0,5 ** (dni od sceny / T½)
                         + tło(piksel, pora roku)   [stałe mokradła, area.fit_background; nie słabnie]
    anomalia_radaru = RWC_radar(piksel, dzień sceny) - RWC_bilans(gleba piksela, dzień sceny)

Anomalia (np. dolina mokrzejsza od zbocza) słabnie z czasem i z deszczem od sceny (anomaly_weight: TAU 10 dni,
50 mm opadu zmniejsza ją e-krotnie) — dopasowane na archiwum scen. Na koniec zmarzlina, roztopy i śnieg z trafficability.frost (cały obszar jednakowo).

Wynik: katalog <obszar>/dzienne/: rci_<data>.npy (float16), meta.json (dni, pogoda, % NO-GO terenu otwartego),
PNG rysowane na żądanie i trzymane w pamięci podręcznej.
"""
from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta

import logging

import numpy as np
from trafficability.params import MODEL as _MODEL

log = logging.getLogger("trafficability.daily")

ANOMALY_HALF_LIFE_D = 10.0       # dawny zanik (do porównań i combine_anomalies)
# Zanik anomalii radaru od 17.12.2026: exp(-dni/TAU - deszcz/RAIN_MM). Deszcz wyrównuje glebę (anomalia znika szybciej
# po opadach), w suchym okresie trwa. Dopasowane na archiwum (prognoza następnej sceny do 14 dni, parametry przenoszone
# między obszarami): RMSE RWC Białowieża 0,204 -> 0,201, Barycz 0,264 -> 0,254 (sam bilans: 0,226 i 0,276).
ANOMALY_TAU_D = _MODEL["anomaly_tau_d"].value   # rejestr: params.MODEL
ANOMALY_RAIN_MM = _MODEL["anomaly_rain_mm"].value   # rejestr: params.MODEL


def anomaly_weight(days: float, rain_mm: float) -> float:
    """Waga anomalii radaru po `days` dniach od sceny i `rain_mm` opadu w tym czasie."""
    return float(np.exp(-max(0.0, days) / ANOMALY_TAU_D - max(0.0, rain_mm) / ANOMALY_RAIN_MM))
STALE_HOURS = 3.0
DIRNAME = "dzienne"
DATES_DIR = "daty"
FORECAST_MAX_D = 15


def _q(grid: dict):
    """Gleby obszaru sprowadzone do unikalnych kombinacji (bilans liczony raz na kombinację)."""
    keys = np.stack([np.round(np.asarray(grid["sand_pct"]) / 2) * 2, np.round(np.asarray(grid["clay_pct"])),
                     np.round(np.asarray(grid["om_pct"]) * 2) / 2], axis=-1).reshape(-1, 3)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    return uniq, inv.reshape(np.asarray(grid["sand_pct"]).shape)


def _soil_grid(area_dir: str, shape, soil: dict) -> dict:
    for name in ("soil_used.npz", "soil_grid.npz"):
        p = os.path.join(area_dir, name)
        if os.path.exists(p):
            z = np.load(p)
            return {k: z[k] for k in ("sand_pct", "clay_pct", "om_pct")}
    return {k: np.full(shape, float(soil[k]), np.float32) for k in ("sand_pct", "clay_pct", "om_pct")}


def scene_rwc(area_dir: str, scene: date, background: bool = True, mi: np.ndarray | None = None) -> np.ndarray:
    from trafficability.area import SEASON, background_offset, load_background
    if mi is None:
        mi = np.load(os.path.join(area_dir, "moisture_last.npy"))
    forest = np.load(os.path.join(area_dir, "forest.npy"))
    with open(os.path.join(area_dir, "fit.json"), encoding="utf-8") as fh:
        fit = json.load(fh)
    a0 = __import__("trafficability.area", fromlist=["x"]).load_a0(fit)
    a0s = __import__("trafficability.area", fromlist=["x"]).a0_for(a0, scene.month)
    tlo, w = load_background(area_dir)
    bg = background_offset(tlo, w, scene.month) if background else 0.0
    from trafficability.area import radar_rwc
    a0 = __import__("trafficability.area", fromlist=["x"]).load_a0(fit)
    return np.where(forest, np.nan, radar_rwc(mi, scene.month, a0, fit["a1"], ~forest) + bg).astype(np.float32)


def combine_anomalies(scenes: list, anoms: list, k: int, half_life_d: float, max_age_d: int):
    """Średnia ważona anomalii radaru z k ostatnich scen (wiek liczony od najnowszej). Wagi 0,5 ** (wiek / T½),
    sceny starsze niż max_age_d od najnowszej pomijane. Zwraca (anomalia, użyte daty)."""
    order = sorted(range(len(scenes)), key=lambda i: scenes[i], reverse=True)
    last = scenes[order[0]]
    use = [i for i in order[:max(1, int(k))] if (last - scenes[i]).days <= max_age_d]
    w = np.array([0.5 ** ((last - scenes[i]).days / half_life_d) for i in use])
    acc = sum(wi * np.nan_to_num(anoms[i], nan=0.0) for wi, i in zip(w, use)) / w.sum()
    return acc, [scenes[i] for i in use]


def build(area_id: str, days: int = 10, today: date | None = None, weather=None, frost_days=None) -> dict:
    """Liczy mapy RCI na dni today..today+days i zapisuje je z metadanymi."""
    from trafficability import area
    m = area.load(area_id)
    if not m or not m.get("summary"):
        raise ValueError("obszar nie jest jeszcze policzony")
    today = today or date.today()
    scene = date.fromisoformat(m["summary"]["ostatnia_scena"])
    targets = [today + timedelta(days=i) for i in range(days + 1)]
    return _run(area_id, m, scene, None, targets, os.path.join(area._dir(area_id), DIRNAME), today, days, weather, frost_days)


def _scene_mi(area_dir: str, scene: date) -> np.ndarray:
    """Indeks wilgotności radaru dla dowolnej sceny z archiwum obszaru (jak w area.analyse)."""
    from trafficability import s1_archive as s1
    return s1.scene_mi(area_dir, scene)


def usable_scenes(area_id: str) -> list:
    """Daty użytecznych scen (bez mrozu, śniegu, zamarzniętej gleby), dla których jest plik w archiwum obszaru."""
    from trafficability import area
    d = area._dir(area_id)
    p = os.path.join(d, "catalog.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            cat = json.load(fh)
    else:
        sd = os.path.join(d, "scenes")
        cat = [{"datetime": f[:10] + "T00:00:00", "usable": True} for f in os.listdir(sd)] if os.path.isdir(sd) else []
    out = {date.fromisoformat(c["datetime"][:10]) for c in cat if c.get("usable")}
    return sorted(t for t in out if os.path.exists(os.path.join(d, "scenes", f"{t.isoformat()}.npz")))


def date_range(area_id: str, today: date | None = None) -> dict:
    today = today or date.today()
    sc = usable_scenes(area_id)
    return {"od": sc[0].isoformat() if sc else None, "do": (today + timedelta(days=FORECAST_MAX_D)).isoformat()}


def build_date(area_id: str, target: date, today: date | None = None, weather=None, frost_days=None) -> dict:
    """Mapa na wybrany dzień: najbliższa wcześniejsza scena radaru z archiwum + bilans wodny do tego dnia.
    Wynik w <obszar>/daty/<dzień>/, niezależnie od map na 10 dni (te przeliczają się codziennie)."""
    from trafficability import area
    m = area.load(area_id)
    if not m or not m.get("summary"):
        raise ValueError("obszar nie jest jeszcze policzony")
    today = today or date.today()
    if target > today + timedelta(days=FORECAST_MAX_D):
        raise ValueError(f"prognoza sięga najdalej {FORECAST_MAX_D} dni naprzód")
    last = date.fromisoformat(m["summary"]["ostatnia_scena"])
    sc = [t for t in usable_scenes(area_id) if t <= target]
    if target >= last:
        scene = last                          # jak mapy na 10 dni: ostatnia scena z podsumowania obszaru
    elif sc:
        scene = sc[-1]
    else:
        raise ValueError("brak sceny radaru przed tym dniem (archiwum obszaru zaczyna się później)")
    mi = None if scene == last and os.path.exists(os.path.join(area._dir(area_id), "moisture_last.npy")) else _scene_mi(area._dir(area_id), scene)
    od = os.path.join(area._dir(area_id), DATES_DIR, target.isoformat())
    fc = max(0, (target - today).days)
    meta = _run(area_id, m, scene, mi, [target], od, today, fc, weather, frost_days)
    meta["wybrany_dzien"] = target.isoformat()
    meta["dni_od_sceny"] = (target - scene).days
    with open(os.path.join(od, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False)
    return meta


def _gw_base(b, gf, year=0.0):
    """Tło modelu: bilans + poprawka mokry/suchy rok (365 dni), od dołu podparte płytką wodą gruntową."""
    b = b + year
    return b if gf is None else np.maximum(b, gf)


def _gw_day(area_id, t, rows, open_) -> dict:
    """Woda gruntowa do linii dnia i mapy: głębokość zwierciadła klas, podsumowanie, stan rzeki."""
    from trafficability import groundwater
    try:
        stt = groundwater.day_state(area_id, t, rows)
        if stt is None:
            return {}
        out = {"zwierciadlo_klasy": [round(float(x), 2) for x in stt[0]], **groundwater.summary(area_id, stt[0], open_)}
        rz = groundwater.river_now(area_id, t)
        if rz:
            out["rzeka"] = rz
        return out
    except Exception:
        return {}


def _run(area_id, m, scene: date, mi, targets: list, od: str, today: date, fc_days: int, weather=None, frost_days=None) -> dict:
    from trafficability import area, bucket, frost, groundwater, mobility, sources
    from trafficability import params as prm
    d = area._dir(area_id)
    forest = np.load(os.path.join(d, "forest.npy"))
    with open(os.path.join(d, "soil.json"), encoding="utf-8") as fh:
        soil = json.load(fh)
    grid = _soil_grid(d, forest.shape, soil)
    uniq, inv = _q(grid)
    lat, lon = m["center"]
    last_t = max(targets)
    rows = weather if weather is not None else sources.weather_for(lat, lon, scene, min(last_t, today), fc_days + 1 if fc_days else 0)   # dni prognozy liczą dziś
    b = bucket.run(uniq[:, 0], uniq[:, 1], np.minimum(uniq[:, 2], mobility.OM_MAX_SR), rows)
    idx = {x: i for i, x in enumerate(b["dates"])}
    k_tr = prm.BUCKET["transient_k"].value
    base = mobility.wet_rwc(b, rows, uniq[:, 0], uniq[:, 1], uniq[:, 2], k_tr)   # RWC + nadmiar wody po deszczu
    if scene not in idx:
        raise RuntimeError("bilans nie obejmuje dnia sceny")
    from trafficability.area import background_offset, load_background
    radar = scene_rwc(d, scene, background=False, mi=mi)   # anomalia sceny słabnie z czasem, tło (stałe mokradła) nie
    tlo, bg_w = load_background(d)
    bg_w = np.where(forest, 0.0, bg_w) if np.ndim(bg_w) else bg_w
    # las: radar nie widzi gleby pod koronami -> sam bilans (potrzebne dla dróg leśnych w trasach)
    # bilans + woda gruntowa jako tło; anomalia radaru liczona względem niego, więc w dniu sceny zostaje sam radar,
    # a z upływem dni (zanik anomalii) przejmuje model z wodą gruntową
    def bt(t, i):
        """Tło modelu na dzień: model jednolity (gleba + woda gruntowa), a bez niego bilans z podparciem."""
        p48 = float(b["rain_today_mm"][i]) + float(b["rain_prev24h_mm"][i])
        ub = groundwater.base_map(area_id, t, forest.shape, rows, p48)
        if ub is not None:
            return ub
        return _gw_base(base[i][inv], groundwater.floor(area_id, t, forest.shape, rows), groundwater.year_offset(area_id, t))

    extra = []                                                   # dodatkowe orbity Sentinel-1 (orbits.py)
    try:
        from trafficability import orbits
        for s2, orb, mi2 in orbits.latest(d, min(max(targets), today)):
            if s2 in idx and s2 != scene:
                r2 = scene_rwc(d, s2, background=False, mi=mi2)
                extra.append((s2, np.nan_to_num(r2 - bt(s2, idx[s2]), nan=0.0)))
    except Exception as e:
        log.warning("dodatkowe orbity: %s", e)
        extra = []
    from trafficability import orbits
    anom = np.nan_to_num(radar - bt(scene, idx[scene]), nan=0.0)
    props = mobility.soil_props(grid["sand_pct"], grid["clay_pct"], grid["om_pct"])
    fine = ~np.char.startswith(np.asarray(props["uscs"]).astype(str), "S")
    if frost_days is None:
        try:
            frost_days = frost.fetch(lat, lon, min(targets), min(last_t, today), fc_days, today=today)
        except Exception:
            frost_days = {}
    fc_dates = {r["date"] for r in rows if r.get("is_forecast")}
    from trafficability import dem
    from trafficability.fieldwork import calibration_scale
    scale = calibration_scale(m)                 # mnożnik nośności z pomiarów w terenie (1 = bez kalibracji)
    relief = dem.load(area_id)                   # nachylenie poza drogami (None: NMT jeszcze nie pobrany)
    slope = relief["slope_deg"] if relief else None
    os.makedirs(od, exist_ok=True)
    for f in os.listdir(od):                      # stare dni i obrazki z poprzedniego przeliczenia
        if os.path.isfile(os.path.join(od, f)):
            os.remove(os.path.join(od, f))
    out_days = []
    open_ = ~forest & area.inside_mask(m, forest.shape)
    for t in targets:
        if t not in idx:
            continue
        i = idx[t]
        rain_since = float(np.sum(np.asarray(b["rain_today_mm"], float)[idx[scene] + 1:i + 1])) if i > idx[scene] else 0.0
        decay = anomaly_weight((t - scene).days, rain_since)
        parts = [(decay, anom)]                                  # + najnowsze sceny dodatkowych orbit (średnia ważona)
        for s2, a2 in extra:
            if s2 <= t:
                r2 = float(np.sum(np.asarray(b["rain_today_mm"], float)[idx[s2] + 1:i + 1])) if i > idx[s2] else 0.0
                parts.append((anomaly_weight((t - s2).days, r2), a2))
        decay = max(w for w, _ in parts)
        gf = groundwater.floor(area_id, t, forest.shape, rows)    # płytka woda gruntowa podtrzymuje wilgotność od dołu
        rwc = bt(t, i) + orbits.blend(parts) + background_offset(tlo, bg_w, t.month)
        th = mobility.theta_from_rwc(rwc, props, k_tr)
        rci = (mobility.rci(th, props) * scale).astype(np.float16)
        np.save(os.path.join(od, f"rci_{t.isoformat()}.npy"), rci)
        fr = frost_days.get(t, {}) if frost_days else {}
        rain = float(b["rain_today_mm"][i])
        stats = {}
        from trafficability import flood
        fw, fscene = flood.current(area_id, t.isoformat(), rci.shape)
        sw, sinfo = flood.stage_water(area_id, t.isoformat(), rci.shape)
        wall = fw if sw is None else (sw if fw is None else (fw | sw))
        for cat in mobility.CATEGORIES:
            st = mobility.status_grid(rci, cat, props, 1, rain, fine, mobility.frost_arg(fr), fr.get("snow_m"), scale, slope)
            if wall is not None:
                st = np.where(wall & (st >= 0), 2, st)
            o = st[open_ & (st >= 0)]
            stats[cat] = {k: round(float(np.mean(o == v)) * 100) if o.size else None
                          for k, v in (("GO", 0), ("CAUTION", 1), ("NO-GO", 2))}
        out_days.append({"date": t.isoformat(), "is_forecast": t in fc_dates or t > today, "rain_mm": round(rain, 1),
                         "frost": fr.get("frost"), "snow_m": fr.get("snow_m"), "t_gleby_c": fr.get("t_top_c"),
                         "zmarzlina_cm": fr.get("zmarzlina_cm"), "rozmarzniete_cm": fr.get("rozmarzniete_cm"),
                         "zmarzlina_glebiej": fr.get("glebiej"),
                         "woda_radar_ha": round(float(fw.sum()) * 0.04, 1) if fw is not None else None,
                         "woda_radar_scena": fscene,
                         "zalew_rzeka_ha": round(float((sw & open_).sum()) * 0.04, 1) if sw is not None else None,
                         "zalew_rzeka": sinfo,
                         "rci_mediana": round(float(np.nanmedian(rci.astype(np.float32))), 1)
                         if np.isfinite(rci.astype(np.float32)).any() else None,
                         "radar_waga": round(decay, 2),
                         **_gw_day(area_id, t, rows, open_),
                         "podsiak_pct": round(float(np.mean(gf[open_] >= 0.9)) * 100) if gf is not None and open_.any() else None,
                         "stats": stats})
    if not out_days:
        raise RuntimeError("brak pogody dla wybranego dnia")
    meta = {"generated_at": datetime.now().isoformat(timespec="seconds"), "scene": scene.isoformat(),
            "sceny_dodatkowe": [s2.isoformat() for s2, _ in extra], "mnoznik_rci": scale,
            "nachylenie": relief is not None,
            "zanik_anomalii": {"tau_d": ANOMALY_TAU_D, "deszcz_mm": ANOMALY_RAIN_MM}, "days": out_days,
            "uwaga": "Mapa radarowa z dnia sceny przesunięta modelem wody gruntowej; im dalej od sceny, tym mniejsza waga "
                     "radaru (kolumna radar_waga) i większa niepewność. Las bez oceny na mapie (w trasach drogi leśne liczone "
                     "samym bilansem wodnym)."}
    with open(os.path.join(od, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False)
    return meta


def locate(area_id: str, day: str):
    """(katalog, meta, dzień z meta) dla mapy dnia: najpierw mapy na 10 dni, potem wybrane daty; FileNotFoundError."""
    from trafficability import area
    d = area._dir(area_id)
    for od in (os.path.join(d, DIRNAME), os.path.join(d, DATES_DIR, day)):
        p = os.path.join(od, "meta.json")
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as fh:
            meta = json.load(fh)
        info = next((x for x in meta.get("days", []) if x["date"] == day), None)
        if info is not None and os.path.exists(os.path.join(od, f"rci_{day}.npy")):
            return od, meta, info
    raise FileNotFoundError(day)


def load_meta(area_id: str) -> dict | None:
    from trafficability import area
    p = os.path.join(area._dir(area_id), DIRNAME, "meta.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def get_or_build(area_id: str, days: int = 10, force: bool = False) -> dict:
    meta = load_meta(area_id)
    if meta and not force:
        age = datetime.now() - datetime.fromisoformat(meta["generated_at"])
        if age < timedelta(hours=STALE_HOURS) and meta["days"] and meta["days"][0]["date"] == date.today().isoformat():
            return meta
    return build(area_id, days)


def png(area_id: str, day: str, category: str) -> str:
    """Ścieżka PNG mapy statusu na dzień (rysuje i zapisuje przy pierwszym żądaniu)."""
    from trafficability import area
    od, meta, info = locate(area_id, day)
    out = os.path.join(od, f"{category}_{day}.png")
    if os.path.exists(out):
        return out
    st = status_day(area_id, day, category)
    area.write_layers(area_id, {f"{category}_{day}": area._rgba_status(st)}, out_dir=od)
    return out


def status_day(area_id: str, day: str, category: str) -> np.ndarray:
    """Siatka statusu (0 GO, 1 CAUTION, 2 NO-GO, -1 las/woda/brak) dla dnia i pojazdu, jak na mapie dziennej."""
    from trafficability import area, dem, mobility
    d = area._dir(area_id)
    od, meta, info = locate(area_id, day)
    rci = np.load(os.path.join(od, f"rci_{day}.npy")).astype(np.float32)
    with open(os.path.join(d, "soil.json"), encoding="utf-8") as fh:
        grid = _soil_grid(d, rci.shape, json.load(fh))
    props = mobility.soil_props(grid["sand_pct"], grid["clay_pct"], grid["om_pct"])
    fine = ~np.char.startswith(np.asarray(props["uscs"]).astype(str), "S")
    relief = dem.load(area_id) if meta.get("nachylenie") else None
    st = mobility.status_grid(rci, category, props, 1, info["rain_mm"], fine, mobility.frost_arg(info), info.get("snow_m"),
                              meta.get("mnoznik_rci", 1.0), relief["slope_deg"] if relief else None)
    from trafficability import vegetation                                 # las: tylko tam, gdzie roślinność pozwala
    wp = os.path.join(d, "water.npy")
    st = vegetation.apply(area_id, category, st, np.load(os.path.join(d, "forest.npy")),
                          np.load(wp) if os.path.exists(wp) else None)[0]
    from trafficability import flood                                      # woda z radaru na ostatniej scenie: NO-GO
    st = flood.apply(area_id, day, st)
    m = area.load(area_id)
    return np.where(area.inside_mask(m, st.shape), st, -1)                # poza narysowanym wielokątem też brak oceny
