"""Monitor barier wodnych: czy stale mokre miejsca (mokradła, doliny, rozlewiska) pozostają nieprzejezdne.

Obiekty: płaty terenu otwartego z wysokim wskaźnikiem tła (stale mokre, tlo_w >= OBJ_BG) albo z wiosennymi podtopieniami
(barrier.npy), co najmniej OBJ_MIN_HA. Dla każdego obiektu:
  BEI (barrier effectiveness index) = udział powierzchni obiektu w klasie NO-GO dla pojazdu odniesienia
  (domyślnie ciężki gąsienicowy), dziś i w prognozie na 10 dni (mapy dzienne),
  historia BEI z archiwum scen 2023-2026 -> typowy BEI dla miesiąca (mediana) i odchylenie (MAD),
  udział wody otwartej z radaru na każdej scenie.
Alerty: luka (BEI < GAP_BEI: bariera przejezdna), słabsza niż zwykle (z <= -1.5 i o >= 0,15 poniżej mediany miesiąca),
zmarzlina (gruba zmarzlina niesie pojazd), wysychanie (średni wiosenny BEI spada trzeci rok z rzędu).
Progi robocze. Mapy barier i luk są wrażliwe: tylko w aplikacji, bez publikowania.
"""
from __future__ import annotations

import json
import os
from datetime import date

import numpy as np
from trafficability.params import MODEL as _MODEL

OBJ_BG = _MODEL["barrier_bg"].value   # rejestr: params.MODEL
OBJ_MIN_HA = _MODEL["barrier_min_ha"].value   # rejestr: params.MODEL
GAP_BEI = _MODEL["barrier_gap_bei"].value   # rejestr: params.MODEL
WEAKER_Z = -1.5
WEAKER_MIN = 0.15
REF_VEHICLE = "gasienicowy_ciezki"
DIRNAME = "bariery"
VERSION = 2


def _dir(area_id: str) -> str:
    from trafficability import area
    p = os.path.join(area._dir(area_id), DIRNAME)
    os.makedirs(p, exist_ok=True)
    return p


def _tag(area_id: str) -> str:
    from trafficability import area
    d = area._dir(area_id)
    parts = [VERSION]
    for f in ("tlo_w.npy", "fit.json", "catalog.json", "forest.npy", "woda_gruntowa.npz"):
        p = os.path.join(d, f)
        parts.append(int(os.path.getmtime(p)) if os.path.exists(p) else 0)
    return "_".join(map(str, parts))


def objects(area_id: str) -> tuple[np.ndarray, list]:
    """(siatka numerów obiektów 0 = brak, [{nr, ha}]) — liczone z map obszaru, zapamiętane."""
    from scipy import ndimage as ndi
    from trafficability import area
    d = area._dir(area_id)
    p = os.path.join(_dir(area_id), "obiekty.npz")
    tag = _tag(area_id)
    if os.path.exists(p):
        z = np.load(p)
        if str(z["tag"]) == tag:
            return z["lab"], json.loads(str(z["info"]))
    forest = np.load(os.path.join(d, "forest.npy"))
    bw = np.load(os.path.join(d, "tlo_w.npy")) if os.path.exists(os.path.join(d, "tlo_w.npy")) else np.zeros(forest.shape)
    bp = os.path.join(d, "barrier.npy")
    spring = np.load(bp) if os.path.exists(bp) else np.zeros(forest.shape, bool)
    m = area.load(area_id)
    mask = ~forest & ((np.nan_to_num(bw) >= OBJ_BG) | spring) & area.inside_mask(m, forest.shape)
    mask = ndi.binary_opening(mask)
    lab, n = ndi.label(mask)
    px_ha = (m["bbox"][2] - m["bbox"][0]) / forest.shape[1] * (m["bbox"][3] - m["bbox"][1]) / forest.shape[0] / 1e4
    sizes = ndi.sum(mask, lab, np.arange(1, n + 1)) * px_ha
    order = [i + 1 for i in np.argsort(-sizes) if sizes[i] >= OBJ_MIN_HA]
    remap = np.zeros(n + 1, np.int32)
    info = []
    for k, old in enumerate(order, 1):
        remap[old] = k
        info.append({"nr": k, "ha": round(float(sizes[old - 1]), 1)})
    lab = remap[lab]
    np.savez_compressed(p, lab=lab, info=json.dumps(info), tag=tag)
    return lab, info


def bei(status: np.ndarray, lab: np.ndarray, n: int) -> np.ndarray:
    """BEI każdego obiektu (1..n): udział NO-GO wśród pikseli z oceną; NaN gdy brak oceny."""
    ok = (status >= 0) & (lab > 0)
    tot = np.bincount(lab[ok], minlength=n + 1)[1:].astype(float)
    ng = np.bincount(lab[ok & (status == 2)], minlength=n + 1)[1:].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, ng / tot, np.nan)


def history(area_id: str, category: str = REF_VEHICLE) -> dict | None:
    """Historia BEI i wody z archiwum scen (zapamiętana; liczenie ok. 1-2 min)."""
    from trafficability import flood, validation
    p = os.path.join(_dir(area_id), f"historia_{category}.json")
    tag = _tag(area_id)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            h = json.load(fh)
        if h.get("tag") == tag:
            return h
    lab, info = objects(area_id)
    n = len(info)
    dates, _, st = validation.scene_stack(area_id, category, gw_mask=lab > 0)   # bariery: z wodą gruntową
    rows = []
    for t, s in zip(dates, st):
        b = bei(s, lab, n)
        try:
            w = flood.scene_water(area_id, t.isoformat())
            wa = np.bincount(lab[w & (lab > 0)], minlength=n + 1)[1:] / np.maximum(np.bincount(lab[lab > 0], minlength=n + 1)[1:], 1)
        except Exception:
            wa = np.full(n, np.nan)
        rows.append({"data": t.isoformat(), "bei": [None if not np.isfinite(x) else round(float(x), 3) for x in b],
                     "woda": [round(float(x), 3) for x in wa]})
    h = {"tag": tag, "pojazd": category, "sceny": rows}
    with open(p + ".part", "w", encoding="utf-8") as fh:      # zapis przez plik tymczasowy
        json.dump(h, fh)
    os.replace(p + ".part", p)
    return h


def _robust(vals):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    if v.size < 3:
        return None, None, int(v.size)
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826
    return med, mad, int(v.size)


def report(area_id: str, category: str = REF_VEHICLE, hist: dict | None = None) -> dict:
    """Obiekty z BEI dziś i w prognozie, typowym BEI miesiąca, odchyleniem, trendem wiosennym i alertami."""
    from trafficability import daily, mobility
    lab, info = objects(area_id)
    n = len(info)
    meta = daily.load_meta(area_id) or {"days": []}
    days = []
    for x in meta.get("days", []):
        try:
            st = daily.status_day(area_id, x["date"], category)
        except FileNotFoundError:
            continue
        f_eff, _ = mobility.frost_for(mobility.frost_arg(x), category)
        days.append((x["date"], bei(st, lab, n), f_eff))
    today = days[0] if days else None
    out = []
    for i, o in enumerate(info):
        r = dict(o)
        if today is not None:
            r["bei_dzis"] = None if not np.isfinite(today[1][i]) else round(float(today[1][i]), 2)
            r["prognoza"] = [{"dzien": d_, "bei": None if not np.isfinite(b[i]) else round(float(b[i]), 2), "zmarzlina": fz == "zmarzlina"}
                             for d_, b, fz in days]
        alerts = []
        if hist:
            m0 = date.fromisoformat(today[0]).month if today else date.today().month
            same = [s["bei"][i] for s in hist["sceny"] if int(s["data"][5:7]) == m0]
            med, mad, cnt = _robust(same)
            r.update({"typowo_mies": None if med is None else round(med, 2), "scen_mies": cnt})
            spring = {}
            for s in hist["sceny"]:
                if 3 <= int(s["data"][5:7]) <= 5 and s["bei"][i] is not None:
                    spring.setdefault(int(s["data"][:4]), []).append(s["bei"][i])
            sp = {y: round(float(np.mean(v)), 2) for y, v in sorted(spring.items()) if len(v) >= 2}
            r["wiosna_lata"] = sp
            ys = list(sp)
            if len(ys) >= 4 and sp[ys[-1]] < sp[ys[-2]] < sp[ys[-3]] < sp[ys[-4]]:
                alerts.append({"typ": "wysychanie", "opis": f"wiosenny BEI spada trzeci rok z rzędu ({', '.join(f'{y}: {sp[y]}' for y in ys[-4:])})"})
            if med is not None and r.get("bei_dzis") is not None:
                z = (r["bei_dzis"] - med) / mad if mad and mad > 1e-6 else (0.0 if r["bei_dzis"] >= med else -9.0)
                r["odchylenie"] = round(float(r["bei_dzis"] - med), 2)
                if z <= WEAKER_Z and med - r["bei_dzis"] >= WEAKER_MIN:
                    alerts.append({"typ": "slabsza", "opis": f"BEI {r['bei_dzis']} wobec typowo {round(med, 2)} w tym miesiącu"})
            r["woda_typowo"] = None
            ws = [s["woda"][i] for s in hist["sceny"] if int(s["data"][5:7]) == m0]
            if ws:
                r["woda_typowo"] = round(float(np.nanmedian(ws)), 3)
        if r.get("bei_dzis") is not None and r["bei_dzis"] < GAP_BEI:
            alerts.append({"typ": "luka", "opis": f"tylko {round(r['bei_dzis'] * 100)}% obiektu nieprzejezdne"})
        fz = [p["dzien"] for p in r.get("prognoza", []) if p["zmarzlina"]]
        if fz:
            alerts.append({"typ": "zmarzlina", "opis": f"zmarzlina niesie pojazd: {', '.join(fz[:3])}{'…' if len(fz) > 3 else ''}"})
        r["alerty"] = alerts
        out.append(r)
    return {"pojazd": category, "dzien": today[0] if today else None, "obiekty": out, "historia": bool(hist),
            "sceny_historii": len(hist["sceny"]) if hist else 0,
            "opis": "BEI = udział obiektu nieprzejezdny (NO-GO) dla pojazdu. Obiekty: stale mokre miejsca z modelu. "
                    "Progi robocze, bez kalibracji w terenie."}


def geojson(area_id: str, category: str = REF_VEHICLE, hist: dict | None = None) -> dict:
    """Obiekty jako wielokąty WGS84 z wynikami raportu."""
    from pyproj import Transformer
    from rasterio import features as rfeat
    from rasterio.transform import from_bounds
    from shapely.geometry import mapping, shape
    from shapely.ops import transform, unary_union
    from trafficability import area
    m = area.load(area_id)
    lab, info = objects(area_id)
    rep = report(area_id, category, hist)
    by = {o["nr"]: o for o in rep["obiekty"]}
    h, w = lab.shape
    tw = Transformer.from_crs(m["epsg"], 4326, always_xy=True).transform
    geoms: dict = {}
    for g, v in rfeat.shapes(lab.astype(np.int32), mask=lab > 0, transform=from_bounds(*m["bbox"], w, h)):
        geoms.setdefault(int(v), []).append(shape(g))
    feats = []
    for nr, gs in geoms.items():
        if nr not in by:
            continue
        g = unary_union(gs).simplify(10)
        feats.append({"type": "Feature", "geometry": mapping(transform(tw, g)), "properties": by[nr]})
    return {"type": "FeatureCollection", "features": feats, **{k: v for k, v in rep.items() if k != "obiekty"}}


def alerts_new(area_id: str, category: str = REF_VEHICLE) -> list:
    """Alerty barier, których nie było przy poprzednim wywołaniu (do automatycznej aktualizacji)."""
    hist = None
    try:
        hist = history(area_id, category)
    except Exception:
        hist = None
    rep = report(area_id, category, hist)
    p = os.path.join(_dir(area_id), "ostatnie_alerty.json")
    old = set()
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            old = set(tuple(x) for x in json.load(fh))
    now = {(o["nr"], a["typ"]) for o in rep["obiekty"] for a in o["alerty"]}
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(sorted(now), fh)
    out = []
    for o in rep["obiekty"]:
        for a in o["alerty"]:
            if (o["nr"], a["typ"]) not in old:
                out.append({"dzien": rep["dzien"], "typ": f"bariera_{a['typ']}", "obiekt": o["nr"], "ha": o["ha"], "opis": a["opis"]})
    return out
