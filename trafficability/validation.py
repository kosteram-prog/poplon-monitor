"""Sprawdzenie map przejezdności bez pracy w terenie — trzy niezależne źródła.

1. BDOT10k (GUGiK, kartowanie z ortofotomapy i terenu): tereny podmokłe i bagna (OT_OIMK_A) kontra roślinność
   trawiasta i grunty orne (OT_PTTR_A). Miara: częstość NO-GO w archiwum scen radaru dla każdej klasy i AUC
   (czy częstość NO-GO odróżnia mokradła od reszty terenu otwartego; 0,5 = losowo, 1 = idealnie).
2. Sentinel-2 L2A (optyka, inny czujnik niż model): stojąca woda (MNDWI > próg albo klasa SCL "woda") na
   bezchmurnych scenach do ±2 dni od sceny radaru. Miara: odsetek pikseli z wodą, które model ma jako NO-GO,
   na tle odsetka NO-GO w całym terenie otwartym (trafność względem losowego zgadywania).
3. NISAR GCOV (radar pasma L, przenika roślinność głębiej niż pasmo C): korelacja rang (Spearman) HH z
   wilgotnością modelu na terenie otwartym, sceny do ±3 dni.

Model jest liczony tak jak w aplikacji (radar -> RWC -> gleba piksela -> RCI -> status), bez opadu i zmarzliny
(sceny z mrozem i śniegiem są i tak odrzucone jako nieużyteczne).
"""
from __future__ import annotations

import io
import json
import os
from datetime import date, timedelta

import numpy as np

S2_EVALSCRIPT = """//VERSION=3
function setup(){return {input:[{bands:["B03","B08","B11","SCL"]}],output:{bands:3,sampleType:"UINT8"}};}
function evaluatePixel(s){
  var m=(s.B03-s.B11)/(s.B03+s.B11+1e-6);
  var clear=[4,5,6,7].indexOf(s.SCL)>=0?1:0;
  return [Math.max(0,Math.min(255,Math.round(m*100+100))), clear, s.SCL==6?1:0];
}"""
MNDWI_WATER = 0.1
BDOT_URL = "https://opendata.geoportal.gov.pl/bdot10k/schemat2021/SHP/{woj}/{teryt}_SHP.zip"


# ------------------------------------------------------------------------------------------------ model
def scene_stack(area_id: str, category: str = "osobowy", gw_mask=None):
    """(daty, RWC [n,h,w], status [n,h,w]) dla użytecznych pełnych scen archiwum obszaru. gw_mask: piksele, w których
    płytka woda gruntowa (groundwater.floor) podnosi RWC ze sceny; domyślnie nigdzie (radar w dniu sceny ma
    pierwszeństwo: podniesienie całego dna doliny obniżało AUC z mokradłami BDOT w Biebrzy z 0,82 do 0,66)."""
    from trafficability import area, daily, groundwater, mobility, s1_archive as s1
    from trafficability import params as prm
    d = area._dir(area_id)
    with open(os.path.join(d, "catalog.json"), encoding="utf-8") as fh:
        cat = json.load(fh)
    refs = {"dry_db": np.load(os.path.join(d, "dry_db.npy")), "wet_db": np.load(os.path.join(d, "wet_db.npy")),
            "sensitivity_db": np.load(os.path.join(d, "sens_db.npy"))}
    forest = np.load(os.path.join(d, "forest.npy"))
    with open(os.path.join(d, "fit.json"), encoding="utf-8") as fh:
        fit = json.load(fh)
    a0 = __import__("trafficability.area", fromlist=["x"]).load_a0(fit)
    tlo, bg_w = area.load_background(d)
    from trafficability.fieldwork import calibration_scale
    scale = calibration_scale(area_id)
    with open(os.path.join(d, "soil.json"), encoding="utf-8") as fh:
        grid = daily._soil_grid(d, forest.shape, json.load(fh))
    props = mobility.soil_props(grid["sand_pct"], grid["clay_pct"], grid["om_pct"])
    fine = ~np.char.startswith(np.asarray(props["uscs"]).astype(str), "S")
    k = prm.BUCKET["transient_k"].value
    dates, rwcs, sts = [], [], []
    for sc in cat:
        if not sc.get("usable"):
            continue
        f = os.path.join(d, "scenes", f"{sc['datetime'][:10]}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        if z["mask"].mean() < 0.98:
            continue
        t = date.fromisoformat(sc["datetime"][:10])
        mi = s1.scene_mi(d, t, refs)
        rwc = np.where(forest, np.nan, area.radar_rwc(mi, t.month, a0, fit["a1"], ~forest)
                       + area.background_offset(tlo, bg_w, t.month))
        gf = groundwater.floor(area_id, t, rwc.shape) if gw_mask is not None else None
        if gf is not None:
            rwc = np.where(forest, np.nan, np.where(gw_mask, np.maximum(rwc, gf), rwc))
        rci = mobility.rci(mobility.theta_from_rwc(rwc, props, k), props) * scale
        dates.append(t)
        rwcs.append(rwc.astype(np.float32))
        sts.append(mobility.status_grid(rci, category, props, 1, 0.0, fine).astype(np.int8))
    return dates, np.stack(rwcs), np.stack(sts)


def auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    """Pole pod krzywą ROC (Mann-Whitney) dla wartości w klasie pozytywnej i negatywnej."""
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if pos.size == 0 or neg.size == 0:
        return None
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 50:
        return None
    from scipy.stats import spearmanr
    return float(spearmanr(a[ok], b[ok]).statistic)


# ------------------------------------------------------------------------------------------------ BDOT10k
def bdot_masks(bdot_dir: str, bbox, epsg: int, shape) -> dict:
    """Maski klas BDOT10k w siatce obszaru: mokradlo (teren podmokły, bagno), trawiasta, orna, woda."""
    import glob
    import shapefile
    from pyproj import CRS, Transformer
    from rasterio import features as rfeat
    from rasterio.transform import from_bounds
    from shapely.geometry import mapping, shape as shp
    from shapely.ops import transform
    tr = from_bounds(*bbox, shape[1], shape[0])

    def layer(code, pick=None):
        files = glob.glob(os.path.join(bdot_dir, f"*OT_{code}.shp"))
        if not files:
            return np.zeros(shape, bool)
        r = shapefile.Reader(files[0])
        prj = files[0][:-4] + ".prj"
        src = CRS.from_wkt(open(prj).read()) if os.path.exists(prj) else CRS.from_epsg(2180)
        t = Transformer.from_crs(src, epsg, always_xy=True).transform
        geoms = [mapping(transform(t, shp(s.__geo_interface__))) for s, rec in zip(r.shapes(), r.records())
                 if pick is None or rec["RODZAJ"] in pick]
        if not geoms:
            return np.zeros(shape, bool)
        return rfeat.rasterize([(g, 1) for g in geoms], out_shape=shape, transform=tr, fill=0, dtype="uint8").astype(bool)

    return {"mokradlo": layer("OIMK_A"), "trawiasta": layer("PTTR_A", {"roślinność trawiasta"}),
            "orna": layer("PTTR_A", {"uprawa na gruntach ornych"}), "woda": layer("PTWP_A")}


def compare_bdot(status: np.ndarray, forest: np.ndarray, masks: dict) -> dict:
    """Częstość NO-GO (archiwum scen) w klasach BDOT10k i AUC mokradła kontra reszta terenu otwartego."""
    valid = (status >= 0).sum(0)
    freq = np.where(valid > 0, (status == 2).sum(0) / np.maximum(valid, 1), np.nan)
    open_ = ~forest & ~masks["woda"]
    out = {"czestosc_nogo": {}}
    for k in ("mokradlo", "trawiasta", "orna"):
        sel = open_ & masks[k] & (k == "mokradlo" or ~masks["mokradlo"])
        out["czestosc_nogo"][k] = round(float(np.nanmean(freq[sel])) * 100, 1) if np.isfinite(freq[sel]).any() else None
        out.setdefault("piksele", {})[k] = int(sel.sum())
    wet = open_ & masks["mokradlo"]
    out["auc_mokradlo"] = auc(freq[wet], freq[open_ & ~masks["mokradlo"]])
    out["auc_trawiasta_vs_orna"] = auc(freq[open_ & masks["trawiasta"] & ~masks["mokradlo"]],
                                       freq[open_ & masks["orna"] & ~masks["mokradlo"]])
    return {**out, "_freq": freq}


def bdot_download(teryt_powiat: str, out_dir: str) -> str:
    import requests
    import zipfile
    os.makedirs(out_dir, exist_ok=True)
    url = BDOT_URL.format(woj=teryt_powiat[:2], teryt=teryt_powiat)
    r = requests.get(url, timeout=300)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for n in z.namelist():
            if any(c in n for c in ("OT_OIMK_A", "OT_PTTR_A", "OT_PTWP_A")):
                z.extract(n, out_dir)
    return out_dir


# ------------------------------------------------------------------------------------------------ Sentinel-2
def s2_water(bbox, epsg: int, shape, day: date, token: str, days: int = 2, timeout: int = 120) -> dict | None:
    """Woda i maska bezchmurna z najmniej zachmurzonej sceny S2 L2A w oknie ±days."""
    import rasterio
    import requests
    from trafficability import s1_archive as s1
    t0 = (day - timedelta(days=days)).isoformat() + "T00:00:00Z"
    t1 = (day + timedelta(days=days)).isoformat() + "T23:59:59Z"
    payload = {"input": {"bounds": {"bbox": list(bbox), "properties": {"crs": f"http://www.opengis.net/def/crs/EPSG/0/{epsg}"}},
                         "data": [{"type": "sentinel-2-l2a", "dataFilter": {"timeRange": {"from": t0, "to": t1},
                                                                            "mosaickingOrder": "leastCC",
                                                                            "maxCloudCoverage": 60}}]},
               "output": {"width": shape[1], "height": shape[0],
                          "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}]},
               "evalscript": S2_EVALSCRIPT}
    r = requests.post(s1.PROCESS_URL, json=payload, timeout=timeout,
                      headers={"Authorization": f"Bearer {token}", "Accept": "image/tiff"})
    if r.status_code != 200:
        raise RuntimeError(f"Process API {r.status_code}: {r.text[:200]}")
    with rasterio.open(io.BytesIO(r.content)) as ds:
        a = ds.read()
    clear = a[1] == 1
    if clear.mean() < 0.05:
        return None
    mndwi = (a[0].astype(np.float32) - 100) / 100
    return {"clear": clear, "water": clear & ((mndwi > MNDWI_WATER) | (a[2] == 1)), "mndwi": mndwi}


def compare_s2(status: np.ndarray, forest: np.ndarray, s2: dict, permanent_water: np.ndarray) -> dict | None:
    """Trafność NO-GO na pikselach ze stojącą wodą (bez stałych zbiorników) względem bazowego odsetka NO-GO."""
    open_ = ~forest & ~permanent_water & s2["clear"] & (status >= 0)
    w = open_ & s2["water"]
    if w.sum() < 25 or open_.sum() < 1000:
        return None
    hit = float(np.mean(status[w] == 2))
    base = float(np.mean(status[open_] == 2))
    return {"piksele_woda": int(w.sum()), "nogo_na_wodzie_pct": round(hit * 100, 1),
            "nogo_ogolem_pct": round(base * 100, 1), "go_na_wodzie_pct": round(float(np.mean(status[w] == 0)) * 100, 1),
            "przewaga": round(hit / base, 2) if base > 0 else None}


# ------------------------------------------------------------------------------------------------ NISAR
def compare_nisar(rwc: np.ndarray, hh_db: np.ndarray, forest: np.ndarray) -> float | None:
    """Spearman HH (pasmo L) z RWC modelu na terenie otwartym."""
    return spearman(np.where(forest, np.nan, hh_db).ravel(), rwc.ravel())


def anomaly_smoothing(area_id: str, masks: dict, variants=((1, 10.0), (2, 10.0), (3, 10.0), (3, 6.0), (4, 10.0)),
                      max_age_d: int = 30, weather=None) -> dict:
    """Czy uśrednianie anomalii radaru z kilku scen poprawia mapy? Dla każdego wariantu (k scen, T½ wag):
    - bdot: AUC wilgotności (dzień sceny) z mokradłami BDOT10k wg pór roku,
    - prognoza: jak dobrze mapa z dnia sceny i (anomalia słabnąca jak w mapach dziennych) przewiduje radar
      w następnej scenie (do 14 dni): RMSE RWC na terenie otwartym, błąd średniej, Spearman przestrzenny,
    - skoki: odchylenie zmian mediany RWC terenu otwartego między kolejnymi scenami,
    - era5: Spearman średniej RWC terenu otwartego z wilgotnością ERA5-Land 0-7 cm w dni scen.
    Wariant (1, ...) to dzisiejsza metoda (jedna scena); "sam bilans" w prognozie to odniesienie bez radaru."""
    from trafficability import area, bucket, daily, mobility, sources, s1_archive as s1
    from trafficability import params as prm
    d = area._dir(area_id)
    m = area.load(area_id)
    refs = {"dry_db": np.load(os.path.join(d, "dry_db.npy")), "wet_db": np.load(os.path.join(d, "wet_db.npy")),
            "sensitivity_db": np.load(os.path.join(d, "sens_db.npy"))}
    forest = np.load(os.path.join(d, "forest.npy"))
    open_ = ~forest & ~masks.get("woda", np.zeros_like(forest))
    with open(os.path.join(d, "fit.json"), encoding="utf-8") as fh:
        fit = json.load(fh)
    a0 = __import__("trafficability.area", fromlist=["x"]).load_a0(fit)
    tlo, bg_w = area.load_background(d)
    with open(os.path.join(d, "soil.json"), encoding="utf-8") as fh:
        grid = daily._soil_grid(d, forest.shape, json.load(fh))
    uniq, inv = daily._q(grid)
    dates, radar = [], []
    for t in daily.usable_scenes(area_id):
        z = np.load(os.path.join(d, "scenes", f"{t.isoformat()}.npz"))
        if "mask" in z.files and z["mask"].mean() < 0.98:
            continue
        mi = s1.scene_mi(d, t, refs)
        dates.append(t)
        radar.append(np.where(forest, np.nan, area.radar_rwc(mi, t.month, a0, fit["a1"], ~forest)).astype(np.float32))
    lat, lon = m["center"]
    rows = weather if weather is not None else sources.weather_for(lat, lon, dates[0], dates[-1], 0)
    b = bucket.run(uniq[:, 0], uniq[:, 1], np.minimum(uniq[:, 2], mobility.OM_MAX_SR), rows)
    idx = {x: i for i, x in enumerate(b["dates"])}
    base = mobility.wet_rwc(b, rows, uniq[:, 0], uniq[:, 1], uniq[:, 2], prm.BUCKET["transient_k"].value)
    keep = [i for i, t in enumerate(dates) if t in idx]
    dates = [dates[i] for i in keep]
    radar = [radar[i] for i in keep]
    bases = [base[idx[t]][inv].astype(np.float32) for t in dates]
    anoms = [np.where(forest, np.nan, r - bb) for r, bb in zip(radar, bases)]
    bg = [np.asarray(area.background_offset(tlo, bg_w, t.month), dtype=np.float32) for t in dates]
    mon = np.array([t.month for t in dates])
    seasons = {"wiosna": (mon >= 3) & (mon <= 5), "lato": (mon >= 6) & (mon <= 8), "jesień": (mon >= 9) & (mon <= 11),
               "zima": (mon == 12) | (mon <= 2), "cały rok": np.ones(len(dates), bool)}
    wet, oth = open_ & masks["mokradlo"], open_ & ~masks["mokradlo"]
    era = None
    try:
        import weather as wmod
        from shapely.geometry import Point
        er = wmod.fetch_weather_series(Point(float(lon), float(lat)), dates[0], dates[-1])
        era = {r["date"]: r.get("sm_0_7") for r in er}
    except Exception:
        era = None

    def run_variant(k, hl):
        sm = []
        for i in range(len(dates)):
            j0 = max(0, i - 6)
            a, _ = daily.combine_anomalies(dates[j0:i + 1], anoms[j0:i + 1], k, hl, max_age_d)
            sm.append(np.where(forest, np.nan, a).astype(np.float32))
        return sm

    def metrics(sm):
        out = {"bdot": {}, "prognoza": {}, "skoki": None, "era5": None}
        rwc = np.stack([bases[i] + sm[i] + bg[i] for i in range(len(dates))]) if sm is not None else None
        for nm, sel in (seasons.items() if sm is not None else ()):
            if sel.sum():
                mr = np.nanmean(rwc[sel], 0)
                out["bdot"][nm] = auc(mr[wet], mr[oth])
        rm, lv, sp = [], [], []
        for i in range(len(dates) - 1):
            gap = (dates[i + 1] - dates[i]).days
            if gap > 14:
                continue
            decay = 0.5 ** (gap / daily.ANOMALY_HALF_LIFE_D)
            pred = bases[i + 1] + (decay * sm[i] if sm is not None else 0) + bg[i + 1]
            truth = radar[i + 1] + bg[i + 1]
            pv, tv = pred[open_], truth[open_]
            ok = np.isfinite(pv) & np.isfinite(tv)
            rm.append(float(np.sqrt(np.mean((pv[ok] - tv[ok]) ** 2))))
            lv.append(abs(float(np.mean(pv[ok]) - np.mean(tv[ok]))))
            if sm is not None:
                sp.append(spearman(pv[ok][::7], tv[ok][::7]))
        out["prognoza"] = {"n": len(rm), "rmse": round(float(np.mean(rm)), 3), "blad_sredniej": round(float(np.mean(lv)), 3),
                           "spearman": round(float(np.nanmean([x for x in sp if x is not None])), 3) if sp else None}
        if sm is None:
            return out
        med = np.array([np.nanmedian(r[open_]) for r in rwc])
        out["skoki"] = round(float(np.std(np.diff(med))), 3)
        if era:
            e = np.array([era.get(t) if era.get(t) is not None else np.nan for t in dates], float)
            ok = np.isfinite(e)
            out["era5"] = spearman(np.array([np.nanmean(r[open_]) for r in rwc])[ok], e[ok]) if ok.sum() > 10 else None
        return out

    res = {"sceny": len(dates), "od": dates[0].isoformat(), "do": dates[-1].isoformat(), "warianty": {}}
    for k, hl in variants:
        res["warianty"][f"k={k}, T½={hl:g} d"] = metrics(run_variant(k, hl))
    res["sam bilans (prognoza)"] = metrics(None)["prognoza"]
    return res
