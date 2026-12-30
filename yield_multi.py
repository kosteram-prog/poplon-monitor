"""Wieloletnie strefy plonu + nawożenie zmienną dawką (rozszerzenie yield_mvi).

Wejście: płodozmian z plonami z kilku lat (np. 5) dla jednego pola. Dla
każdego roku liczymy WZGLĘDNĄ mapę plonu (rel = MVI+ / średnia MVI pola,
średnia pola = 1.0) w oknie sezonu danej uprawy. Mapy względne są
porównywalne między uprawami (kukurydza 10 t/ha i rzepak 3,5 t/ha), więc
strefy z wielolecia liczymy jako ŚREDNIĄ map względnych — piksel stale
słabszy przez 5 lat trafia do strefy niskiej niezależnie od uprawy.

Dawki nawozu: operator podaje dawkę ŚREDNIĄ [kg/ha] dla pola; rozdzielamy
ją na strefy jedną z dwóch strategii:
  - "potencjal"   — dawka proporcjonalna do potencjału strefy (więcej tam,
                    gdzie plon większy — nawożenie pod wynos składników),
  - "wyrownawcza" — odwrotnie (więcej w strefach słabych — odbudowa
                    zasobności); dawka = D × (2 − rel).
W obu strategiach średnia ważona powierzchnią stref = dawka podana
(zachowanie masy, jak w yield_mvi), potem zaokrąglenie do pełnych kg
(krok `rounding`, domyślnie 5 kg) i opcjonalne widełki min/max.

Próby glebowe: CSV z punktami (współrzędne + pH, P2O5, K2O, Mg, próchnica).
Punkty przypisujemy do stref (po rastrze stref) i liczymy średnie per
strefa — do raportu; dawek NIE korygujemy automatycznie o zasobność
(decyzja agronoma).

Plik dla siewnika/rozsiewacza: strefy z dawką jako Shapefile (ZIP, WGS84,
atrybut RATE) — format przyjmowany przez większość terminali (Trimble,
Topcon, Müller, John Deere przez konwersję) — oraz GeoJSON.

Pliki w uploads/yield_analyses/<id>/.
"""
import io
import json
import logging
import math
import os
import re
import zipfile
from datetime import date
from typing import Optional

import yield_mvi as ym

log = logging.getLogger("yield_multi")

ANALYSES_DIR = os.path.join("uploads", "yield_analyses")
MIN_YEARS_OK = 2                # minimum lat z udaną mapą względną
STABLE_CV_PCT = 10.0            # międzyroczny CV piksela poniżej — strefa stabilna
STRATEGIES = ("potencjal", "wyrownawcza")

# --------------------------------------------------------------------------
# Mapy względne per rok i ich łączenie
# --------------------------------------------------------------------------

def year_rel(arr, inside):
    """Z rastra [EVI2_med, NDMI_p75, MVI, n] liczy mapę WZGLĘDNĄ plonu
    (średnia pola = 1.0). Progi jakości jak w yield_mvi.disaggregate."""
    import numpy as np
    mvi, nscenes = arr[2], arr[3]
    valid = inside & np.isfinite(mvi) & (nscenes >= ym.MIN_VALID_SCENES)
    n_inside = int(np.count_nonzero(inside))
    n_valid = int(np.count_nonzero(valid))
    if n_inside == 0 or n_valid / n_inside < ym.MIN_VALID_FRAC:
        raise ValueError(f"za mało pikseli z co najmniej {ym.MIN_VALID_SCENES} czystymi scenami "
                         f"({n_valid} z {n_inside})")
    mvi_pos = np.where(valid, np.maximum(mvi, 0.0), np.nan)
    mean_mvi = float(np.nanmean(mvi_pos))
    if mean_mvi < ym.MIN_MEAN_MVI:
        raise ValueError(f"średni MVI bardzo niski ({mean_mvi:.3f}) — w oknie sezonu nie widać "
                         f"rozwiniętego łanu")
    rel = mvi_pos / mean_mvi
    cv = 100.0 * float(np.nanstd(rel[valid]) / np.nanmean(rel[valid]))
    return {"rel": rel, "valid": valid, "cv_pct": round(cv, 1), "mean_mvi": round(mean_mvi, 4),
            "median_scenes": int(np.nanmedian(nscenes[valid]))}


# --------------------------------------------------------------------------
# Brzeg pola
# --------------------------------------------------------------------------
#
# Wnętrze (piksele dalej niż EDGE_BUFFER_M od granicy) jest pewne. Bliżej
# granicy wyróżniamy piksele leżące W CAŁOŚCI w polu: niosą prawdziwy sygnał,
# ale ich poziom jest przesunięty — NDMI liczymy z pasm 20 m, więc sąsiad
# (miedza, droga, drzewa, inna uprawa) wchodzi w wartość piksela. Dlatego w
# każdym roku i dla każdego boku pola osobno przesuwamy je do poziomu
# najbliższego wnętrza (mediana różnicy); zostaje zmienność WZDŁUŻ brzegu.
# Bok, na którym poziom odbiega o więcej niż EDGE_MAX_SHIFT, jest w tym roku
# pomijany. Test 2026-12-29 (6 pól, 33 sezony): +9..28% powierzchni, spójność
# między latami bez zmian. Piksele częściowo poza polem dalej odpadają.
EDGE_FULL_COVER = 0.97         # min. część piksela leżąca w polu
EDGE_MAX_SHIFT = 0.25          # maks. odchyłka poziomu brzegu od wnętrza
EDGE_NEAR_M = 30.0             # promień „najbliższego wnętrza”
EDGE_MIN_PX = 5                # min. pikseli boku, żeby liczyć przesunięcie


def edge_ring(geom_4326, inside, transform):
    """Piksele w całości w polu, ale poza `inside`: słownik z indeksami,
    bokiem pola (0..3) i listą sąsiadów z wnętrza. None, gdy ich brak."""
    import numpy as np
    from affine import Affine
    from shapely.geometry import Point
    from shapely.ops import nearest_points, transform as shp_tr
    k = 10
    H, W = inside.shape
    fine = ym.field_mask(geom_4326, (H * k, W * k), transform @ Affine.scale(1.0 / k))
    cover = fine.reshape(H, k, W, k).mean(axis=(1, 3))
    ring = (cover >= EDGE_FULL_COVER) & ~inside
    if not ring.any() or not inside.any():
        return None
    lon0, lat0 = geom_4326.centroid.x, geom_4326.centroid.y
    my = 111320.0
    mx = my * max(0.2, math.cos(math.radians(lat0)))
    field = shp_tr(lambda x, y: ((np.asarray(x) - lon0) * mx, (np.asarray(y) - lat0) * my), geom_4326)
    def xy(idx):
        return np.c_[(transform.c + transform.a * (idx[:, 1] + 0.5) - lon0) * mx,
                     (transform.f + transform.e * (idx[:, 0] + 0.5) - lat0) * my]
    ri, ii = np.argwhere(ring), np.argwhere(inside)
    rxy, ixy = xy(ri), xy(ii)
    side = np.empty(len(ri), int)
    near = []
    for n, (x, y) in enumerate(rxy):
        q = nearest_points(Point(x, y), field.boundary)[1]
        side[n] = int(((math.degrees(math.atan2(q.y - y, q.x - x)) + 45) % 360) // 90)
        near.append(np.where(np.hypot(ixy[:, 0] - x, ixy[:, 1] - y) < EDGE_NEAR_M)[0])
    return {"ring": ri, "inside": ii, "side": side, "near": near}


def apply_edge(r: dict, arr, ring) -> dict:
    """Dokłada do mapy roku `r` (z year_rel) skorygowane piksele brzegu.
    Zwraca {"added_px", "dropped_sides", "level_pct"}; level_pct = surowy
    poziom brzegu względem wnętrza (100 = taki sam)."""
    import numpy as np
    info = {"added_px": 0, "dropped_sides": 0, "level_pct": None}
    if ring is None or not r.get("mean_mvi"):
        return info
    ri, ii = ring["ring"], ring["inside"]
    base = r["rel"][ii[:, 0], ii[:, 1]]
    raw = np.maximum(arr[2][ri[:, 0], ri[:, 1]], 0.0) / r["mean_mvi"]
    raw = np.where(arr[3][ri[:, 0], ri[:, 1]] >= ym.MIN_VALID_SCENES, raw, np.nan)
    ref = np.full(len(ri), np.nan)
    for n, k in enumerate(ring["near"]):
        v = base[k]
        v = v[np.isfinite(v)]
        if v.size >= 3:
            ref[n] = v.mean()
    ok = np.isfinite(raw) & np.isfinite(ref)
    if not ok.any():
        return info
    info["level_pct"] = round(100.0 * float(np.median(raw[ok]) / max(1e-6, np.median(ref[ok]))), 0)
    for s in range(4):
        m = ok & (ring["side"] == s)
        if m.sum() < EDGE_MIN_PX:
            continue
        q = float(np.median(raw[m]) / max(1e-6, np.median(ref[m])))
        if abs(q - 1.0) > EDGE_MAX_SHIFT:
            info["dropped_sides"] += 1
            continue
        px = ri[m]
        r["rel"][px[:, 0], px[:, 1]] = np.maximum(raw[m] + float(np.median(ref[m] - raw[m])), 0.0)
        r["valid"][px[:, 0], px[:, 1]] = True
        info["added_px"] += int(m.sum())
    return info


def combine_years(rels):
    """Średnia map względnych z lat + stabilność (międzyroczny CV piksela).
    Piksel ważny, gdy ma dane z >= połowy lat (min. 2)."""
    import numpy as np
    stack = np.stack([r["rel"] for r in rels])                    # [Y, H, W]
    n_ok = np.sum([r["valid"] for r in rels], axis=0)
    need = max(MIN_YEARS_OK, int(np.ceil(len(rels) / 2.0)))
    valid = n_ok >= need
    import warnings as _w
    with np.errstate(invalid="ignore"), _w.catch_warnings():
        # piksele poza polem to same NaN-y -> nanmean/nanstd ostrzegają o pustych
        # wycinkach; wynik i tak maskujemy przez `valid`
        _w.simplefilter("ignore", RuntimeWarning)
        rel_mean = np.where(valid, np.nanmean(stack, axis=0), np.nan)
        rel_std = np.where(valid & (n_ok >= 2), np.nanstd(stack, axis=0), np.nan)
    # renormalizacja: średnia pola dokładnie 1.0 (nanmean po maskowaniu)
    m = float(np.nanmean(rel_mean[valid])) if valid.any() else 0.0
    if m <= 0:
        raise ValueError("Połączona mapa względna jest pusta — żaden rok nie dał danych.")
    rel_mean = rel_mean / m
    with np.errstate(divide="ignore", invalid="ignore"):
        cv_px = 100.0 * rel_std / rel_mean
    return {"rel": rel_mean, "valid": valid, "cv_px": cv_px, "n_ok": n_ok}


def zones_from_rel(rel, valid):
    """Klasy stref 1..5 z mapy względnej (progi i sito jak w yield_mvi)."""
    import numpy as np
    zones = np.full(rel.shape, 0, dtype="uint8")
    zones[valid] = (np.digitize(rel[valid], ym.ZONE_BREAKS) + 1).astype("uint8")
    return ym._sieve(zones, valid)


def zone_stats_multi(rel, zones, valid, cv_px):
    import numpy as np
    px_ha = (ym.PIXEL_M * ym.PIXEL_M) / 10000.0
    n_valid = int(np.count_nonzero(valid))
    out = []
    for k in range(1, len(ym.ZONE_LABELS) + 1):
        m = zones == k
        cnt = int(np.count_nonzero(m))
        stab = float(np.nanmean(cv_px[m])) if cnt and np.isfinite(cv_px[m]).any() else None
        out.append({"zone": k, "label": ym.ZONE_LABELS[k - 1], "color": ym.ZONE_COLORS[k - 1],
                    "area_ha": round(cnt * px_ha, 2),
                    "share_pct": round(100.0 * cnt / n_valid, 1) if n_valid else 0.0,
                    "mean_rel_pct": round(100.0 * float(np.nanmean(rel[m])), 1) if cnt else None,
                    "interyear_cv_pct": round(stab, 1) if stab is not None else None})
    return out


# --------------------------------------------------------------------------
# Pełny przebieg analizy wieloletniej
# --------------------------------------------------------------------------

def build_analysis(geom_4326, years: list, analysis_id: int) -> dict:
    """years: [{year, crop, yield_t_ha, date_from?, date_to?}, ...]
    Liczy mapę względną dla każdego roku (osobne zapytanie Process API),
    łączy, wyznacza strefy i zapisuje pliki. Zwraca statystyki."""
    import numpy as np
    import water_geometry as wg
    import water_stress
    wg.check_field_extent(geom_4326)
    inner = water_stress.inner_buffer_utm(geom_4326, ym.EDGE_BUFFER_M)
    rels, year_infos, transform, bounds, shape = [], [], None, None, None
    inside = ring = None
    edge_info = []
    for y in sorted(years, key=lambda v: v["year"]):
        yr, crop = int(y["year"]), y.get("crop") or ""
        d0, d1 = ym.crop_window(crop, yr)
        t0 = date.fromisoformat(y["date_from"]) if y.get("date_from") else d0
        t1 = date.fromisoformat(y["date_to"]) if y.get("date_to") else d1
        info = {"year": yr, "crop": crop, "yield_t_ha": y.get("yield_t_ha"),
                "date_from": t0.isoformat(), "date_to": t1.isoformat(), "status": "ok"}
        try:
            arr, tr, bd = ym.fetch_mvi_raster(geom_4326, t0, t1)
            if shape is None:
                shape, transform, bounds = arr.shape[1:], tr, bd
                inside = ym.field_mask(inner, shape, tr)
                full = ym.field_mask(geom_4326, shape, tr)
                if inside.sum() < 0.5 * full.sum():
                    inside = full
                try:
                    ring = edge_ring(geom_4326, inside, tr)
                except Exception as e:      # brzeg to dodatek — bez niego jak dotąd
                    log.warning("Analiza %s: brzeg pola pominięty: %s", analysis_id, e)
            elif arr.shape[1:] != shape:
                raise ValueError(f"raster {arr.shape[1:]} niezgodny z {shape}")
            r = year_rel(arr, inside)
            info.update(cv_pct=r["cv_pct"], mean_mvi=r["mean_mvi"],
                        median_scenes=r["median_scenes"])
            edge_info.append(apply_edge(r, arr, ring))
            rels.append(r | {"year": yr})
        except Exception as e:          # rok bez danych nie przerywa całej analizy
            log.warning("Analiza %s, rok %s: %s", analysis_id, yr, e)
            info.update(status="error", error=str(e))
        year_infos.append(info)
    if len(rels) < MIN_YEARS_OK:
        errs = "; ".join(f"{i['year']}: {i.get('error', '?')}" for i in year_infos if i["status"] == "error")
        raise ValueError(f"Mapę wieloletnią liczę z co najmniej {MIN_YEARS_OK} udanych lat "
                         f"(udane: {len(rels)}). Błędy — {errs}")
    comb = combine_years(rels)
    zones = zones_from_rel(comb["rel"], comb["valid"])
    zstats = zone_stats_multi(comb["rel"], zones, comb["valid"], comb["cv_px"])
    out_dir = os.path.join(ANALYSES_DIR, str(analysis_id))
    os.makedirs(out_dir, exist_ok=True)
    ym.write_geotiff(os.path.join(out_dir, "rel_sredni.tif"), comb["rel"], transform)
    _write_zones_tif(os.path.join(out_dir, "strefy.tif"), zones, transform)
    for r in rels:
        with open(os.path.join(out_dir, f"rok_{r['year']}.png"), "wb") as f:
            f.write(ym.smooth_overlay_png(r["rel"], r["valid"], transform, geom_4326))
        ym.write_geotiff(os.path.join(out_dir, f"rel_{r['year']}.tif"), r["rel"], transform)
    with open(os.path.join(out_dir, "nakladka.png"), "wb") as f:
        f.write(ym.smooth_overlay_png(comb["rel"], comb["valid"], transform, geom_4326))
    ym.write_zones_view(out_dir, zones, transform, geom_4326)
    gj = ym.zones_geojson(zones, comb["valid"], transform)
    with open(os.path.join(out_dir, "strefy.geojson"), "w", encoding="utf-8") as f:
        json.dump(gj, f)
    with open(os.path.join(out_dir, "obrys.wkt"), "w", encoding="utf-8") as f:
        f.write(geom_4326.wkt)
    vals = comb["rel"][comb["valid"]]
    px_ha = (ym.PIXEL_M * ym.PIXEL_M) / 10000.0
    stats = {"years": year_infos, "years_ok": len(rels),
             "cv_pct": round(100.0 * float(np.nanstd(vals) / np.nanmean(vals)), 1),
             "p10_rel_pct": round(100.0 * float(np.nanpercentile(vals, 10)), 1),
             "p90_rel_pct": round(100.0 * float(np.nanpercentile(vals, 90)), 1),
             "valid_pixels": int(np.count_nonzero(comb["valid"])),
             "area_ha": round(int(np.count_nonzero(comb["valid"])) * px_ha, 2),
             "field_area_ha": wg.area_ha(geom_4326),
             "stable_share_pct": _stable_share(comb), "zones": zstats,
             "bounds": [bounds.left, bounds.bottom, bounds.right, bounds.top]}
    n_edge = int(np.count_nonzero(comb["valid"] & ~inside))
    lv = [e["level_pct"] for e in edge_info if e["level_pct"] is not None]
    stats["edge"] = {"inside_ha": round(int(np.count_nonzero(comb["valid"] & inside)) * px_ha, 2),
                     "added_ha": round(n_edge * px_ha, 2),
                     "level_pct": round(float(np.mean(lv)), 0) if lv else None,
                     "dropped_sides": sum(e["dropped_sides"] for e in edge_info)}
    stats["high_variability"] = stats["cv_pct"] > ym.HIGH_CV_PCT
    # kontrola różnych upraw w obrysie (1 zapytanie fenologii na rok) — błąd
    # sieci nie przerywa analizy, tylko zostawia brak kontroli
    mixed_mask = None
    try:
        phenos = {}
        for r in rels:
            arr_p, _, _ = fetch_pheno(geom_4326, r["year"])
            if arr_p.shape[1:] == tuple(shape):
                phenos[r["year"]] = arr_p
        mixed_mask, stats["mixed_crops"] = detect_mixed_crops(phenos, inside, px_ha)
        if mixed_mask is not None:
            write_mixed_geojson(out_dir, mixed_mask, transform, geom_4326)
    except Exception as e:
        log.warning("Analiza %s: kontrola różnych upraw nieudana: %s", analysis_id, e)
        stats["mixed_crops"] = {"error": str(e)}
    stats["suitability"] = vra_suitability([r["rel"] for r in rels], comb["valid"],
                                           exclude=mixed_mask, mixed=mixed_mask is not None)
    return stats


def _stable_share(comb):
    """Udział pikseli o międzyrocznym CV < STABLE_CV_PCT (stabilne strefy —
    tam zmienna dawka ma największy sens)."""
    import numpy as np
    ok = np.isfinite(comb["cv_px"])
    if not ok.any():
        return None
    return round(100.0 * float(np.count_nonzero(comb["cv_px"][ok] < STABLE_CV_PCT) / np.count_nonzero(ok)), 1)


def _write_zones_tif(path, zones, transform):
    import rasterio
    with rasterio.open(path, "w", driver="GTiff", height=zones.shape[0], width=zones.shape[1],
                       count=1, dtype="uint8", crs="EPSG:4326", transform=transform, nodata=0,
                       compress="deflate") as ds:
        ds.write(zones, 1)
        ds.set_band_description(1, "strefa 1-5 (0 = poza polem)")


# --------------------------------------------------------------------------
# Dawki nawozu per strefa
# --------------------------------------------------------------------------

def fertilizer_doses(zones_stats: list, avg_dose: float, strategy: str = "potencjal",
                     rounding: int = 5, dose_min: Optional[float] = None,
                     dose_max: Optional[float] = None) -> dict:
    """Rozdziela dawkę średnią [kg/ha] na strefy. Zwraca listę stref z dawką
    i podsumowanie. Zachowanie masy: średnia ważona powierzchnią = avg_dose
    (przed zaokrągleniem i widełkami; po nich raportujemy rzeczywistą)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Nieznana strategia '{strategy}' (dozwolone: {', '.join(STRATEGIES)})")
    if avg_dose <= 0:
        raise ValueError("Dawka średnia musi być dodatnia.")
    zs = [z for z in zones_stats if z.get("area_ha") and z.get("mean_rel_pct") is not None]
    if not zs:
        raise ValueError("Brak stref z powierzchnią — najpierw policz analizę.")
    area_total = sum(z["area_ha"] for z in zs)
    raw = {}
    for z in zs:
        rel = z["mean_rel_pct"] / 100.0
        raw[z["zone"]] = avg_dose * (rel if strategy == "potencjal" else max(0.0, 2.0 - rel))
    mean_raw = sum(raw[z["zone"]] * z["area_ha"] for z in zs) / area_total
    scale = avg_dose / mean_raw if mean_raw > 0 else 1.0
    out, step = [], max(1, int(rounding or 1))
    for z in zs:
        d = raw[z["zone"]] * scale
        if dose_min is not None:
            d = max(d, float(dose_min))
        if dose_max is not None:
            d = min(d, float(dose_max))
        d = round(d / step) * step
        out.append(dict(z, dose_kg_ha=round(d, 1), dose_total_kg=round(d * z["area_ha"], 0)))
    mean_eff = sum(z["dose_kg_ha"] * z["area_ha"] for z in out) / area_total
    return {"strategy": strategy, "avg_dose_kg_ha": float(avg_dose), "rounding_kg": step,
            "dose_min_kg_ha": dose_min, "dose_max_kg_ha": dose_max,
            "effective_avg_kg_ha": round(mean_eff, 1),
            "total_kg": round(sum(z["dose_total_kg"] for z in out), 0),
            "area_ha": round(area_total, 2), "zones": out}


# --------------------------------------------------------------------------
# Próby glebowe (CSV)
# --------------------------------------------------------------------------

_SOIL_COLS = {
    "id": ("id", "nr", "numer", "probka", "próbka", "sample", "punkt", "nr probki", "nr próbki"),
    "lat": ("lat", "latitude", "szerokosc", "szerokość", "y", "szer"),
    "lon": ("lon", "lng", "longitude", "dlugosc", "długość", "x", "dl", "dł"),
    "ph": ("ph", "ph kcl", "ph_kcl", "odczyn"),
    "p2o5": ("p2o5", "p", "fosfor", "p2o5 mg/100g", "p [mg/100g]"),
    "k2o": ("k2o", "k", "potas", "k2o mg/100g", "k [mg/100g]"),
    "mg": ("mg", "magnez", "mg mg/100g", "mg [mg/100g]"),
    "humus": ("humus", "prochnica", "próchnica", "corg", "c org", "om", "mo"),
}


def _norm_header(h: str) -> str:
    return re.sub(r"\s+", " ", (h or "").strip().lower().replace(",", "."))


def parse_soil_csv(data: bytes) -> dict:
    """CSV z wynikami prób glebowych: separator , ; lub tab, przecinek
    dziesiętny OK, nagłówki PL/EN (synonimy w _SOIL_COLS). Współrzędne WGS84
    (lat/lon) — opcjonalne; bez nich próbka trafia tylko do tabeli raportu."""
    import csv
    text = data.decode("utf-8-sig", errors="replace")
    sep = max(",;\t", key=lambda s: text.splitlines()[0].count(s) if text.splitlines() else 0)
    rows = list(csv.reader(io.StringIO(text), delimiter=sep))
    rows = [r for r in rows if any((c or "").strip() for c in r)]
    if len(rows) < 2:
        raise ValueError("CSV musi mieć nagłówek i co najmniej jeden wiersz z próbką.")
    hdr = [_norm_header(h) for h in rows[0]]
    col = {}
    for key, names in _SOIL_COLS.items():
        for i, h in enumerate(hdr):
            if h in names and key not in col:
                col[key] = i
    if "ph" not in col and "p2o5" not in col and "k2o" not in col and "mg" not in col:
        raise ValueError("Nie rozpoznałem kolumn z wynikami (szukam: pH, P2O5, K2O, Mg, próchnica). "
                         f"Nagłówek pliku: {', '.join(hdr[:10])}")

    def num(row, key):
        i = col.get(key)
        if i is None or i >= len(row):
            return None
        v = (row[i] or "").strip().replace(",", ".")
        if not v:
            return None
        try:
            return float(re.sub(r"[^0-9.\-]", "", v))
        except ValueError:
            return None

    samples, warn = [], []
    for n, row in enumerate(rows[1:], start=2):
        s = {"id": (row[col["id"]].strip() if "id" in col and col["id"] < len(row) and row[col["id"]].strip()
                    else str(n - 1)),
             "lat": num(row, "lat"), "lon": num(row, "lon"), "ph": num(row, "ph"),
             "p2o5": num(row, "p2o5"), "k2o": num(row, "k2o"), "mg": num(row, "mg"),
             "humus": num(row, "humus")}
        if s["lat"] is not None and not (49.0 <= s["lat"] <= 55.5 and s["lon"] and 14.0 <= s["lon"] <= 24.5):
            # współrzędne spoza Polski — możliwe PUWG 1992 albo zamienione kolumny
            if s["lat"] and s["lon"] and 14.0 <= s["lat"] <= 24.5 and 49.0 <= s["lon"] <= 55.5:
                s["lat"], s["lon"] = s["lon"], s["lat"]
                warn.append(f"wiersz {n}: zamienione lat/lon — poprawiłem")
            else:
                warn.append(f"wiersz {n}: współrzędne poza Polską (lat={s['lat']}, lon={s['lon']}) — "
                            "punkt bez strefy (oczekuję WGS84)")
                s["lat"] = s["lon"] = None
        samples.append(s)
    return {"samples": samples, "warnings": warn}


def assign_sample_zones(samples: list, zones_tif_path: str) -> list:
    """Dopisuje numer strefy do próbek ze współrzędnymi (lookup w strefy.tif)."""
    import rasterio
    with rasterio.open(zones_tif_path) as ds:
        pts = [(s["lon"], s["lat"]) for s in samples if s["lat"] is not None]
        vals = list(ds.sample(pts)) if pts else []
    it = iter(vals)
    for s in samples:
        if s["lat"] is not None:
            z = int(next(it)[0])
            s["zone"] = z if 1 <= z <= len(ym.ZONE_LABELS) else None
        else:
            s["zone"] = None
    return samples


def soil_zone_summary(samples: list) -> list:
    """Średnie wyników per strefa (tylko próbki przypisane do stref)."""
    out = []
    for k in range(1, len(ym.ZONE_LABELS) + 1):
        sub = [s for s in samples if s.get("zone") == k]
        if not sub:
            continue
        row = {"zone": k, "label": ym.ZONE_LABELS[k - 1], "n": len(sub)}
        for key in ("ph", "p2o5", "k2o", "mg", "humus"):
            vals = [s[key] for s in sub if s.get(key) is not None]
            row[key] = round(sum(vals) / len(vals), 2) if vals else None
        out.append(row)
    return out


# --------------------------------------------------------------------------
# Plik dla siewnika / rozsiewacza (mapa aplikacyjna)
# --------------------------------------------------------------------------

def prescription_geojson(analysis_dir: str, fert: dict) -> dict:
    """strefy.geojson + dawki -> GeoJSON aplikacyjny (atrybut rate_kg_ha)."""
    with open(os.path.join(analysis_dir, "strefy.geojson"), encoding="utf-8") as f:
        gj = json.load(f)
    dose = {z["zone"]: z["dose_kg_ha"] for z in fert["zones"]}
    feats = []
    for ft in gj["features"]:
        k = ft["properties"]["zone"]
        if k not in dose:
            continue
        ft = {"type": "Feature", "geometry": ft["geometry"],
              "properties": dict(ft["properties"], rate_kg_ha=dose[k],
                                 fert=fert.get("fert_name") or "",
                                 application=fert.get("label") or "",
                                 term=fert.get("term") or "")}
        feats.append(ft)
    edge = edge_geometry(analysis_dir)
    if edge is not None and fert.get("edge_dose_kg_ha") is not None:
        from shapely.geometry import mapping
        feats.append({"type": "Feature", "geometry": mapping(edge),
                      "properties": {"zone": 0, "label": EDGE_LABEL, "color": "#9e9e9e",
                                     "rate_kg_ha": fert["edge_dose_kg_ha"],
                                     "fert": fert.get("fert_name") or "",
                                     "application": fert.get("label") or "",
                                     "term": fert.get("term") or ""}})
    return {"type": "FeatureCollection", "features": feats}


EDGE_LABEL = "pas brzegowy"
EDGE_MIN_HA = 0.01


def edge_geometry(analysis_dir: str):
    """Część pola poza strefami: pas brzegowy (bufor EDGE_BUFFER_M) i piksele
    bez danych z połowy lat. Bez niej plik siewnika nie pokrywałby całego
    pola — terminal dałby tam dawkę domyślną (często 0). None, gdy brak
    obrysu (stare analizy) albo pas pomijalnie mały."""
    p = os.path.join(analysis_dir, "obrys.wkt")
    sp = os.path.join(analysis_dir, "strefy.geojson")
    if not (os.path.exists(p) and os.path.exists(sp)):
        return None
    from shapely import wkt as shapely_wkt
    from shapely.geometry import shape
    from shapely.ops import unary_union
    import water_geometry as wg
    field = shapely_wkt.loads(open(p, encoding="utf-8").read())
    with open(sp, encoding="utf-8") as f:
        zones = [shape(ft["geometry"]) for ft in json.load(f)["features"]]
    edge = field.difference(unary_union(zones)) if zones else field
    edge = edge.buffer(0)
    if edge.is_empty or wg.area_ha(edge) < EDGE_MIN_HA:
        return None
    return edge


def add_edge_dose(fert: dict, field_area_ha: Optional[float]):
    """Dopisuje do wyniku dawek pas brzegowy: powierzchnia = pole − strefy,
    dawka = średnia rzeczywista zabiegu (zaokrąglona krokiem planu, w
    widełkach). Sumy kg — dla CAŁEGO pola (tyle nawozu trzeba kupić)."""
    edge_ha = max(0.0, float(field_area_ha or 0.0) - float(fert["area_ha"]))
    step = fert.get("rounding_kg") or 5
    d = fert["effective_avg_kg_ha"]
    if fert.get("dose_min_kg_ha") is not None:
        d = max(d, float(fert["dose_min_kg_ha"]))
    if fert.get("dose_max_kg_ha") is not None:
        d = min(d, float(fert["dose_max_kg_ha"]))
    d = round(d / step) * step
    fert["edge_area_ha"] = round(edge_ha, 2)
    fert["edge_dose_kg_ha"] = round(float(d), 1) if edge_ha >= EDGE_MIN_HA else None
    fert["field_total_kg"] = round(fert["total_kg"] + (d * edge_ha if edge_ha >= EDGE_MIN_HA else 0.0), 0)
    return fert


# --------------------------------------------------------------------------
# Strefy dopasowane do maszyny (szerokość robocza)
# --------------------------------------------------------------------------
#
# Strefy z analizy mają rozdzielczość pikseli Sentinel-2 (10 m): granice to
# schodki, są wąskie wypustki i drobne wysepki. Rozsiewacz o szerokości
# roboczej 24–36 m i z kilkusekundowym opóźnieniem zmiany dawki i tak ich
# nie odtworzy — za to każda drobnica to dodatkowe przełączenie dawki
# i dodatkowe poligony w terminalu. Dlatego plik dla maszyny powstaje ze
# stref uogólnionych do szerokości roboczej W:
#   1. siatka 10 m -> siatka ~2 m i „głosowanie" rozmytych masek klas
#      (promień ~W/4): znikają wypustki i przewężenia węższe niż ~W/2,
#      granice robią się gładkie; bez dziur i nakładek między strefami,
#   2. fragmenty mniejsze niż 2·W² (jeden przejazd × dwie szerokości)
#      doklejane do sąsiedniej strefy,
#   3. poligony upraszczane RAZEM (shapely.coverage_simplify, tolerancja
#      W/6 w granicach 3–6 m) — wspólne
#      granice zostają wspólne, więc nie powstają szczeliny (terminal dałby
#      tam dawkę domyślną) ani nakładki (nie wiadomo, która dawka).
# Powierzchnie stref liczone od nowa (geodezyjnie), dawki rozdzielane na
# nie z zachowaniem masy; pas brzegowy = pole − strefy. Tabela stref
# w raporcie i GeoTIFF zostają w rozdzielczości analizy.

DEFAULT_WORKING_WIDTH_M = 24.0
MACHINE_CELL_M = 2.0            # rozmiar komórki siatki roboczej
MACHINE_SMOOTH_FRAC = 0.25      # promień wygładzania = W/4
MACHINE_MIN_AREA_W2 = 2.0       # min. fragment strefy = 2·W²
MACHINE_SIMPLIFY_FRAC = 1 / 6.0  # tolerancja upraszczania granic = W/6 …
MACHINE_SIMPLIFY_MIN_M = 3.0    # … w granicach 3–6 m (2 m zostawia drobne schodki siatki)
MACHINE_SIMPLIFY_MAX_M = 6.0
MACHINE_MAX_GRID = 3000         # górna granica rozmiaru siatki roboczej [komórki]
_M_PER_DEG = 111320.0


# wygładzanie wspólne z mapami w aplikacji i raportem (raster_smooth.py)
from raster_smooth import box_blur, majority_upsample  # noqa: E402,F401


def machine_zones(analysis_dir: str, working_width_m: float = DEFAULT_WORKING_WIDTH_M) -> dict:
    """Strefy uogólnione do szerokości roboczej maszyny (opis wyżej).
    Zwraca {"width_m", "zones": [statystyki jak w stats["zones"] —
    zone/label/color/area_ha/mean_rel_pct], "features": [(zone, geom WGS84)],
    "n_polygons", "n_vertices", "dropped": [strefy, które zniknęły]}."""
    import numpy as np
    import rasterio
    from shapely import wkt as shapely_wkt
    import raster_smooth as rs
    import water_geometry as wg

    W = float(working_width_m or DEFAULT_WORKING_WIDTH_M)
    if not (1.0 <= W <= 100.0):
        raise ValueError("Szerokość robocza poza zakresem 1–100 m.")
    with rasterio.open(os.path.join(analysis_dir, "strefy.tif")) as ds:
        zones = ds.read(1).astype("uint8")
        tr = ds.transform
    with rasterio.open(os.path.join(analysis_dir, "rel_sredni.tif")) as ds:
        rel = ds.read(1).astype("float32")
    field = None
    p = os.path.join(analysis_dir, "obrys.wkt")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            field = shapely_wkt.loads(fh.read())

    tol = min(MACHINE_SIMPLIFY_MAX_M, max(MACHINE_SIMPLIFY_MIN_M, W * MACHINE_SIMPLIFY_FRAC))
    g = rs.generalize_zones(zones, tr, field, smooth_r_m=W * MACHINE_SMOOTH_FRAC,
                            min_area_m2=MACHINE_MIN_AREA_W2 * W * W, simplify_m=tol,
                            cell_m=MACHINE_CELL_M, max_grid=MACHINE_MAX_GRID)
    feats, lab, f = g["features"], g["lab"], g["f"]
    if not feats:
        raise ValueError(f"Przy szerokości roboczej {W:g} m pole jest za wąskie/małe na strefy "
                         "— zastosuj dawkę stałą.")
    n_vert = sum(len(pg.exterior.coords) + sum(len(i.coords) for i in pg.interiors) for _, pg in feats)
    rel_up = np.repeat(np.repeat(rel, f, 0), f, 1) if f > 1 else rel

    stats, present = [], set()
    for k in range(1, len(ym.ZONE_LABELS) + 1):
        gk = [g for kk, g in feats if kk == k]
        if not gk:
            continue
        present.add(k)
        m = lab == k
        mr = rel_up[m]
        mr = mr[np.isfinite(mr)]
        stats.append({"zone": k, "label": ym.ZONE_LABELS[k - 1], "color": ym.ZONE_COLORS[k - 1],
                      "area_ha": round(sum(wg.area_ha(g) for g in gk), 2),
                      "mean_rel_pct": round(100.0 * float(mr.mean()), 1) if mr.size else None})
    dropped = sorted(int(k) for k in set(np.unique(zones)) - {0} - present)
    return {"width_m": W, "zones": stats, "features": feats, "n_polygons": len(feats),
            "n_vertices": n_vert, "dropped": dropped}


def machine_prescription_geojson(analysis_dir: str, fert: dict, mz: dict) -> dict:
    """Jak prescription_geojson, ale ze stref uogólnionych do maszyny
    (machine_zones); pas brzegowy = obrys pola − strefy, więc plik pokrywa
    całe pole bez szczelin i nakładek."""
    from shapely import wkt as shapely_wkt
    from shapely.geometry import mapping
    from shapely.ops import unary_union
    import water_geometry as wg
    dose = {z["zone"]: z["dose_kg_ha"] for z in fert["zones"]}
    common = {"fert": fert.get("fert_name") or "", "application": fert.get("label") or "",
              "term": fert.get("term") or "", "width_m": mz["width_m"]}
    feats = []
    for k, g in mz["features"]:
        if k not in dose:
            continue
        feats.append({"type": "Feature", "geometry": mapping(g),
                      "properties": dict(common, zone=k, label=ym.ZONE_LABELS[k - 1],
                                         color=ym.ZONE_COLORS[k - 1], rate_kg_ha=dose[k])})
    p = os.path.join(analysis_dir, "obrys.wkt")
    if os.path.exists(p) and fert.get("edge_dose_kg_ha") is not None:
        with open(p, encoding="utf-8") as fh:
            field = shapely_wkt.loads(fh.read())
        edge = field.difference(unary_union([g for _, g in mz["features"]])).buffer(0)
        if not edge.is_empty and wg.area_ha(edge) >= EDGE_MIN_HA:
            feats.append({"type": "Feature", "geometry": mapping(edge),
                          "properties": dict(common, zone=0, label=EDGE_LABEL, color="#9e9e9e",
                                             rate_kg_ha=fert["edge_dose_kg_ha"])})
    return {"type": "FeatureCollection", "features": feats}


# --------------------------------------------------------------------------
# Kontrole pola: różne uprawy w obrysie + przydatność do zmiennej dawki
# --------------------------------------------------------------------------
#
# 1) Różne uprawy w obrysie. Analiza zakłada jedną uprawę na całym polu
#    w danym roku (okno sezonu wg uprawy). Gdy obrys obejmuje dwie działki
#    z innym płodozmianem (test „Test 1" z raportem Syngenty, 2026-11-16:
#    wschodni pas ~2 ha ze zbożem, reszta kukurydza), część „inna" wypada
#    jako bardzo słaba strefa, choć to nie gleba, tylko inny termin wegetacji.
#    Wykrywamy to fenologią: dla każdego piksela mediana NDVI wiosną (IV–V)
#    minus latem (VII–VIII). Ozime/rzepak ≈ +0,5, kukurydza/burak ≈ −0,6.
#    Piksel „inny" w danym roku: |różnica − mediana pola| > 0,3. Obszar
#    „inny" w ≥ 2 latach, zwarty (≥ 0,3 ha i ≥ 5% pola) = inna uprawa.
#    Na 3 działkach LENs bez takiego problemu: max 0,08 ha rozproszonych
#    pikseli (brak alarmu); na „Test 1": ~3 ha w 4 z 5 lat.
# 2) Przydatność do zmiennej dawki (jak kwadranty „zmienność × spójność"):
#    kontrast = CV mapy średniej z lat [%], spójność = średnia korelacja
#    rang map z poszczególnych lat (czy słabe/mocne miejsca są co roku
#    tam samo). Progi dobrane na 5 analizach z testów na żywo.

EVALSCRIPT_PHENO = """//VERSION=3
// PHENO: mediana NDVI wiosną (IV–V) i latem (VII–VIII) z czystych scen.
// Wyjście FLOAT32: [NDVI_wiosna, NDVI_lato, n_wiosna, n_lato]
function setup() {
  return {
    input: [{ bands: ["B04", "B08", "SCL", "dataMask"] }],
    output: { id: "default", bands: 4, sampleType: "FLOAT32" },
    mosaicking: "ORBIT"
  };
}
const BAD = [0, 1, 3, 8, 9, 10, 11];
function med(a) {
  if (!a.length) return NaN;
  a.sort((x, y) => x - y);
  const m = Math.floor(a.length / 2);
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
}
function evaluatePixel(samples, scenes) {
  const sp = [], su = [];
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    if (s.dataMask !== 1 || BAD.indexOf(s.SCL) !== -1) continue;
    const mo = new Date(scenes.orbits[i].dateFrom).getUTCMonth() + 1;
    const v = (s.B08 - s.B04) / (s.B08 + s.B04 + 1e-9);
    if (mo >= 4 && mo <= 5) sp.push(v); else if (mo >= 7 && mo <= 8) su.push(v);
  }
  return [med(sp), med(su), sp.length, su.length];
}
"""
PHENO_DIFF = 0.30
MIXED_MIN_YEARS = 2
MIXED_MIN_HA = 0.3
MIXED_MIN_SHARE = 0.05
MIXED_FILE = "inna_uprawa.geojson"
SPLIT_BUFFER_M = 15.0          # odstęp od części z inną uprawą przy podziale pola
SPLIT_MIN_HA = 0.5

CONTRAST_LOW, CONTRAST_HIGH = 8.0, 12.0      # CV mapy średniej [%]
CONSIST_LOW, CONSIST_HIGH = 0.3, 0.5         # średnia korelacja rang map rocznych
VERDICTS = ("split", "uniform", "investigate", "vra", "unknown")


def fetch_pheno(geom_4326, year: int):
    """Fenologia jednego roku (4 pasma, ta sama siatka co mapy MVI)."""
    return ym.fetch_mvi_raster(geom_4326, date(int(year), 4, 1), date(int(year), 8, 31),
                               evalscript=EVALSCRIPT_PHENO)


def detect_mixed_crops(phenos: dict, inside, px_ha: float):
    """phenos: {rok: tablica 4×H×W z EVALSCRIPT_PHENO}. Zwraca (maska obszaru
    z inną uprawą albo None, info {checked_years, area_ha?, share_pct?, years?})."""
    import numpy as np
    from rasterio.features import sieve
    cnt, per_year = None, {}
    for y in sorted(phenos):
        arr = phenos[y]
        sp, su = arr[0], arr[1]
        ok = inside & np.isfinite(sp) & np.isfinite(su)
        if ok.sum() < 10:
            continue
        d = sp - su
        med = float(np.median(d[ok]))
        odd = ok & (np.abs(d - med) > PHENO_DIFF)
        per_year[int(y)] = odd
        cnt = odd.astype("int16") if cnt is None else cnt + odd
    info = {"checked_years": sorted(per_year)}
    if cnt is None:
        return None, info
    flag = (cnt >= MIXED_MIN_YEARS) & inside
    if flag.sum() > 0.5 * inside.sum():              # „inna" = mniejsza część pola
        flag = inside & ~flag
    if flag.any():
        min_px = max(2, int(round(MIXED_MIN_HA / px_ha)))
        flag = sieve(flag.astype("uint8"), size=min_px, mask=inside).astype(bool) & inside
    n_in = max(1, int(inside.sum()))
    area, share = float(flag.sum()) * px_ha, float(flag.sum()) / n_in
    if area < MIXED_MIN_HA or share < MIXED_MIN_SHARE:
        return None, info
    years = [y for y, odd in per_year.items() if odd[flag].mean() > 0.5]
    info.update(area_ha=round(area, 2), share_pct=round(100.0 * share, 1), years=years)
    return flag, info


def write_mixed_geojson(out_dir: str, mask, transform, field=None):
    """Obszar z inną uprawą jako gładkie poligony (inna_uprawa.geojson)."""
    import raster_smooth as rs
    from shapely.geometry import mapping
    g = rs.generalize_zones(mask.astype("uint8"), transform, field, smooth_r_m=5.0, simplify_m=3.0)
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": mapping(geom), "properties": {"label": "inna uprawa"}}
        for _, geom in g["features"]]}
    with open(os.path.join(out_dir, MIXED_FILE), "w", encoding="utf-8") as f:
        json.dump(gj, f)
    return gj


def vra_suitability(rel_maps: list, valid, exclude=None, mixed: bool = False) -> dict:
    """Kontrast × spójność -> werdykt: split (najpierw podziel pole),
    uniform (stała dawka wystarczy), investigate (najpierw zbadaj przyczynę —
    słabe miejsca co roku gdzie indziej), vra (zmienna dawka ma sens).
    Liczone bez obszaru z inną uprawą (exclude), każdy rok znormalizowany
    do średniej z tego samego obszaru."""
    import numpy as np
    out = {"verdict": "unknown", "contrast_cv_pct": None, "consistency_r": None,
           "n_years": len(rel_maps), "mixed": bool(mixed)}
    if len(rel_maps) < 2:
        return dict(out, verdict="split" if mixed else "unknown")
    M = np.array(rel_maps, dtype="float64")
    m = valid & np.all(np.isfinite(M), axis=0)
    if exclude is not None:
        m &= ~exclude
    if m.sum() < 20:
        return dict(out, verdict="split" if mixed else "unknown")
    X = M[:, m]
    X = X / X.mean(axis=1, keepdims=True)
    mean = X.mean(axis=0)
    contrast = 100.0 * float(mean.std() / mean.mean())
    R = np.argsort(np.argsort(X, axis=1), axis=1).astype("float64")
    rs_ = [float(np.corrcoef(R[i], R[j])[0, 1]) for i in range(len(R)) for j in range(i + 1, len(R))]
    consistency = float(np.nanmean(rs_))
    lvl = lambda v, lo, hi: "low" if v < lo else ("high" if v >= hi else "medium")
    if mixed:
        verdict = "split"
    elif contrast < CONTRAST_LOW:
        verdict = "uniform"
    elif consistency < CONSIST_LOW:
        verdict = "investigate"
    else:
        verdict = "vra"
    strong = contrast >= CONTRAST_HIGH and consistency >= CONSIST_HIGH
    return dict(out, verdict=verdict, contrast_cv_pct=round(contrast, 1),
                consistency_r=round(consistency, 2),
                contrast_level=lvl(contrast, CONTRAST_LOW, CONTRAST_HIGH),
                consistency_level=lvl(consistency, CONSIST_LOW, CONSIST_HIGH),
                strength="strong" if verdict == "vra" and strong else ("moderate" if verdict == "vra" else None),
                analysed_ha=round(int(m.sum()) * (ym.PIXEL_M * ym.PIXEL_M) / 10000.0, 2))


def _read_year_maps(analysis_dir: str):
    import glob
    import rasterio
    maps, years, tr, shape = [], [], None, None
    for p in sorted(glob.glob(os.path.join(analysis_dir, "rel_[0-9][0-9][0-9][0-9].tif"))):
        with rasterio.open(p) as ds:
            maps.append(ds.read(1))
            tr, shape = ds.transform, ds.shape
        years.append(int(os.path.basename(p)[4:8]))
    return maps, years, tr, shape


def _mixed_mask_from_file(analysis_dir: str, shape, transform):
    p = os.path.join(analysis_dir, MIXED_FILE)
    if not os.path.exists(p):
        return None
    from rasterio.features import rasterize
    from shapely.geometry import shape as _shape
    with open(p, encoding="utf-8") as f:
        feats = json.load(f)["features"]
    if not feats:
        return None
    return rasterize([(_shape(ft["geometry"]), 1) for ft in feats], out_shape=shape,
                     transform=transform, fill=0, dtype="uint8").astype(bool)


def suitability_from_files(analysis_dir: str, stats: Optional[dict] = None) -> Optional[dict]:
    """Ocena przydatności dla zapisanej analizy — z rel_RRRR.tif, bez sieci
    (analizy sprzed tej funkcji)."""
    import numpy as np
    maps, years, tr, shape = _read_year_maps(analysis_dir)
    if len(maps) < 2:
        return None
    valid = np.all(np.isfinite(np.array(maps)), axis=0)
    mixed = _mixed_mask_from_file(analysis_dir, shape, tr)
    flagged = bool((stats or {}).get("mixed_crops", {}).get("area_ha")) or mixed is not None
    return vra_suitability(maps, valid, exclude=mixed, mixed=flagged)


def check_field(analysis_dir: str, geom_4326, years: list) -> tuple:
    """Kontrola różnych upraw (zapytania fenologii, 1 na rok) + ocena
    przydatności dla zapisanej analizy. Zwraca (mixed_info, suitability)."""
    import numpy as np
    import water_stress
    maps, map_years, tr, shape = _read_year_maps(analysis_dir)
    if not maps:
        raise ValueError("Brak map z poszczególnych lat — najpierw policz analizę.")
    inner = water_stress.inner_buffer_utm(geom_4326, ym.EDGE_BUFFER_M)
    inside = ym.field_mask(inner, shape, tr)
    full = ym.field_mask(geom_4326, shape, tr)
    if inside.sum() < 0.5 * full.sum():
        inside = full
    phenos = {}
    for y in (years or map_years):
        arr, _, _ = fetch_pheno(geom_4326, y)
        if arr.shape[1:] == tuple(shape):
            phenos[int(y)] = arr
    px_ha = (ym.PIXEL_M * ym.PIXEL_M) / 10000.0
    mask, info = detect_mixed_crops(phenos, inside, px_ha)
    p = os.path.join(analysis_dir, MIXED_FILE)
    if mask is not None:
        write_mixed_geojson(analysis_dir, mask, tr, geom_4326)
    elif os.path.exists(p):
        os.remove(p)
    valid = np.all(np.isfinite(np.array(maps)), axis=0)
    return info, vra_suitability(maps, valid, exclude=mask, mixed=mask is not None)


def split_geometry(analysis_dir: str, field):
    """Obrys pola bez części z inną uprawą (+ odstęp SPLIT_BUFFER_M), tylko
    kawałki ≥ SPLIT_MIN_HA — do nowej analizy „bez tej części"."""
    import numpy as np
    from shapely.geometry import shape as _shape
    from shapely.ops import transform as sh_transform, unary_union
    import water_geometry as wg
    p = os.path.join(analysis_dir, MIXED_FILE)
    if not os.path.exists(p):
        raise ValueError("W tej analizie nie wykryto części z inną uprawą.")
    with open(p, encoding="utf-8") as f:
        mixed = unary_union([_shape(ft["geometry"]) for ft in json.load(f)["features"]])
    lat0 = field.centroid.y
    kx, ky = _M_PER_DEG * max(0.2, math.cos(math.radians(lat0))), _M_PER_DEG
    to_m = lambda x, y, z=None: (np.asarray(x) * kx, np.asarray(y) * ky)
    from_m = lambda x, y, z=None: (np.asarray(x) / kx, np.asarray(y) / ky)
    rest = sh_transform(to_m, field).difference(sh_transform(to_m, mixed).buffer(SPLIT_BUFFER_M)).buffer(0)
    parts = [g for g in getattr(rest, "geoms", [rest])
             if g.geom_type == "Polygon" and g.area >= SPLIT_MIN_HA * 10000.0]
    if not parts:
        raise ValueError("Po odjęciu części z inną uprawą nie zostaje fragment ≥ 0,5 ha.")
    geom = sh_transform(from_m, unary_union(parts))
    return geom, wg.area_ha(geom)


def fert_slug(name, idx):
    """Krótka nazwa pliku z nazwy nawozu: 'Polifoska 6 (NPK 6-20-30)' -> 'polifoska_6_npk_6_20_30'."""
    import unicodedata
    base = _ascii(name)
    slug = re.sub(r"[^a-z0-9]+", "_", base.lower()).strip("_")[:40]
    return slug or f"nawoz{idx}"


_WGS84_PRJ = ('GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,'
              '298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]')


def prescription_shapefile_zip(prescription_gj: dict, out_zip_path: str, arcname: str = None):
    """Zapisuje mapę aplikacyjną jako Shapefile (ZIP: shp/shx/dbf/prj, WGS84).
    Atrybuty: ZONE, LABEL, RATE (kg/ha) — czytane przez terminale maszyn.
    `arcname` — nazwa plików wewnątrz ZIP-a (np. slug nawozu, widoczny
    w terminalu); domyślnie nazwa ZIP-a."""
    import shapefile                      # pyshp
    base = out_zip_path[:-4] if out_zip_path.lower().endswith(".zip") else out_zip_path
    w = shapefile.Writer(base, shapeType=shapefile.POLYGON)
    w.field("ZONE", "N", decimal=0)
    w.field("LABEL", "C", size=32)
    w.field("RATE", "N", decimal=1)
    w.field("PRODUCT", "C", size=40)
    for ft in prescription_gj["features"]:
        pr = ft["properties"]
        # Shapefile: obwód zewnętrzny ZGODNIE z ruchem wskazówek zegara, dziury
        # przeciwnie (odwrotnie niż GeoJSON). Bez tego (test na żywo 2026-11-14)
        # wszystkie strefy zapisywały się jako same "dziury" — terminal/GIS
        # może je odrzucić i nie dać dawki. orient(sign=-1) = zewnętrzny CW.
        from shapely.geometry import shape as _shape
        from shapely.geometry.polygon import orient
        g = _shape(ft["geometry"]).buffer(0)
        rings = []
        for poly in getattr(g, "geoms", [g]):
            if poly.geom_type != "Polygon" or poly.is_empty:
                continue
            poly = orient(poly, sign=-1.0)
            rings.append([list(pt) for pt in poly.exterior.coords])
            rings += [[list(pt) for pt in r.coords] for r in poly.interiors]
        if not rings:
            continue
        w.poly(rings)
        w.record(pr["zone"], pr.get("label") or "", pr["rate_kg_ha"], _ascii(pr.get("fert"))[:40])
    w.close()
    with open(base + ".prj", "w") as f:
        f.write(_WGS84_PRJ)
    inner = arcname or os.path.basename(base)
    with zipfile.ZipFile(out_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for ext in (".shp", ".shx", ".dbf", ".prj"):
            zf.write(base + ext, inner + ext)
    for ext in (".shp", ".shx", ".dbf", ".prj"):
        try:
            os.remove(base + ext)
        except OSError:
            pass
    return out_zip_path


# --------------------------------------------------------------------------
# Plan nawożenia: skład nawozów, suma składników, pakiet plików
# --------------------------------------------------------------------------

def _ascii(text) -> str:
    import unicodedata
    # "ł"/"Ł" nie rozkładają się w NFKD na literę + znak diakrytyczny — ręcznie
    text = str(text or "").replace("ł", "l").replace("Ł", "L")
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


_NUM = r"(\d+(?:\.\d+)?)"


def parse_composition(name) -> Optional[dict]:
    """Zawartość składników [%] z nazwy nawozu: 'NPK 6-20-30', 'NP 18-46',
    '46% N', '40% P2O5', '60% K2O', '(13% N + 46% K2O)'. Nie rozpoznano -> None
    (np. wapno, kizeryt — bez N/P/K w nazwie)."""
    if not name:
        return None
    t = str(name).replace(",", ".")
    m = re.search(r"\bNPK\s*" + _NUM + r"\s*-\s*" + _NUM + r"\s*-\s*" + _NUM, t, re.I)
    if m:
        return {"n": float(m.group(1)), "p2o5": float(m.group(2)), "k2o": float(m.group(3))}
    m = re.search(r"\bNP\s*" + _NUM + r"\s*-\s*" + _NUM, t, re.I)
    if m:
        return {"n": float(m.group(1)), "p2o5": float(m.group(2)), "k2o": 0.0}
    out = {}
    for key, pat in (("n", _NUM + r"\s*%\s*N\b"), ("p2o5", _NUM + r"\s*%\s*P2O5"),
                     ("k2o", _NUM + r"\s*%\s*K2O")):
        mm = re.search(pat, t, re.I)
        if mm:
            out[key] = float(mm.group(1))
    if not out:
        return None
    return {"n": out.get("n", 0.0), "p2o5": out.get("p2o5", 0.0), "k2o": out.get("k2o", 0.0)}


def plan_nutrients(ferts: list) -> Optional[dict]:
    """Czyste składniki [kg/ha] per strefa, zsumowane po zabiegach planu,
    których skład udało się odczytać z nazwy nawozu."""
    used, rows = [], {}
    for f in ferts:
        comp = f.get("composition") or parse_composition(f.get("fert_name"))
        if not comp:
            continue
        used.append(f.get("idx"))
        for z in f["zones"]:
            r = rows.setdefault(z["zone"], {"zone": z["zone"], "label": z["label"], "color": z["color"],
                                            "area_ha": z["area_ha"], "n": 0.0, "p2o5": 0.0, "k2o": 0.0})
            for k in ("n", "p2o5", "k2o"):
                r[k] += z["dose_kg_ha"] * comp.get(k, 0.0) / 100.0
    if not used:
        return None
    zones = []
    for k in sorted(rows):
        r = rows[k]
        zones.append(dict(r, n=round(r["n"], 1), p2o5=round(r["p2o5"], 1), k2o=round(r["k2o"], 1)))
    area = sum(z["area_ha"] for z in zones) or 1.0
    avg = {k: round(sum(z[k] * z["area_ha"] for z in zones) / area, 1) for k in ("n", "p2o5", "k2o")}
    skipped = [f.get("idx") for f in ferts if f.get("idx") not in used]
    return {"apps_used": used, "apps_skipped": skipped, "zones": zones, "field_avg": avg}


def app_file_stem(fert: dict) -> str:
    """Nazwa pliku/warstwy zabiegu dla terminala: '01_n1_ruszenie_wegetacji'."""
    idx = int(fert.get("idx") or 1)
    return f"{idx:02d}_" + fert_slug(fert.get("label") or fert.get("fert_name"), idx)[:32]


def plan_bundle_zip(analysis_dir: str, ferts: list, out_path: str, report_pdf: Optional[str] = None):
    """Pakiet do pobrania jednym kliknięciem: dla każdego zabiegu folder
    z plikami SHP (shp/shx/dbf/prj) i GeoJSON, plus raport PDF i strefy."""
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as out:
        if report_pdf and os.path.exists(report_pdf):
            out.write(report_pdf, "raport.pdf")
        sg = os.path.join(analysis_dir, "strefy.geojson")
        if os.path.exists(sg):
            out.write(sg, "strefy.geojson")
        for f in ferts:
            i, stem = f["idx"], app_file_stem(f)
            shp = os.path.join(analysis_dir, f"dawki_{i}_shp.zip")
            if os.path.exists(shp):
                with zipfile.ZipFile(shp) as zin:
                    for n in zin.namelist():
                        out.writestr(f"{stem}/{n}", zin.read(n))
            gj = os.path.join(analysis_dir, f"dawki_{i}.geojson")
            if os.path.exists(gj):
                out.write(gj, f"{stem}/{stem}.geojson")
    return out_path
