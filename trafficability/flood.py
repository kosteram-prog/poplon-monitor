"""Woda z radaru na bieżąco: otwarta woda na ostatniej użytecznej scenie Sentinel-1 poza wodą stałą (rozlewiska,
zalane łąki, napełnione stawy). Takie piksele są NO-GO dla wszystkich pojazdów, także na drogach gruntowych.

Detekcja: gładka tafla VV < -18 dB i VH < -24 dB (s1_archive.open_water), bez plamek < MIN_PX. Tylko sceny
użyteczne (bez mrozu i śniegu: lód i mokry śnieg też są ciemne) i nie starsze niż MAX_AGE_D od dnia mapy.
Walidacja z Sentinel-2 (MNDWI, dolina Baryczy 2024-2026, 27 scen bez chmur): cała woda precyzja 0,95, czułość 0,78;
woda okresowa poza maską stałą: precyzja 0,52, czułość 0,18 (radar nie widzi wody wśród roślinności, brzegi stawów
mieszają się w pikselu 20 m). Las wyłączony: pod koronami radar C nie widzi wody.
"""
from __future__ import annotations

import json
import os
from datetime import date

import numpy as np
from trafficability.params import MODEL as _MODEL

MAX_AGE_D = _MODEL["flood_max_age_d"].value   # rejestr: params.MODEL
MIN_PX = _MODEL["flood_min_px"].value   # rejestr: params.MODEL
DIRNAME = "woda_radar"


def detect(vv_db, vh_db, las=None, permanent=None) -> np.ndarray:
    from scipy import ndimage as ndi
    from trafficability import s1_archive as s1
    w = s1.open_water(vv_db, vh_db)
    if las is not None:
        w &= ~np.asarray(las, bool)
    if permanent is not None:
        w &= ~np.asarray(permanent, bool)
    lab, n = ndi.label(w)
    if n:
        sz = ndi.sum(w, lab, np.arange(1, n + 1))
        w = np.r_[False, sz >= MIN_PX][lab]
    return w


_SCENES: dict = {}


def _scenes(d: str) -> list:
    """Daty użytecznych, pobranych scen (pamięć wg czasu zmiany katalogu: jeden odczyt katalogu zamiast setek stat)."""
    p = os.path.join(d, "catalog.json")
    if not os.path.exists(p):
        return []
    key = (d, os.path.getmtime(p))
    if key not in _SCENES:
        with open(p, encoding="utf-8") as fh:
            cat = json.load(fh)
        sd = os.path.join(d, "scenes")
        have = {f[:10] for f in os.listdir(sd)} if os.path.isdir(sd) else set()
        _SCENES.clear()
        _SCENES[key] = sorted({c["datetime"][:10] for c in cat if c.get("usable") and c["datetime"][:10] in have})
    return _SCENES[key]


def scene_for(area_id: str, day: str) -> str | None:
    """Najnowsza użyteczna, pełna scena nie późniejsza niż dzień i nie starsza niż MAX_AGE_D."""
    from trafficability import area
    t = date.fromisoformat(day)
    best = None
    for s in _scenes(area._dir(area_id)):
        ds = date.fromisoformat(s)
        if ds <= t and (t - ds).days <= MAX_AGE_D:
            best = s
    return best


_WATER: dict = {}


def scene_water(area_id: str, scene: str) -> np.ndarray:
    from trafficability import area, s1_archive as s1
    d = area._dir(area_id)
    if (d, scene) in _WATER:
        return _WATER[(d, scene)]
    out = os.path.join(d, DIRNAME, f"{scene}.npy")
    if os.path.exists(out):
        w = np.load(out)
        if len(_WATER) > 32:
            _WATER.clear()
        _WATER[(d, scene)] = w
        return w
    z = np.load(os.path.join(d, "scenes", f"{scene}.npz"))
    las = np.load(os.path.join(d, "las.npy")) if os.path.exists(os.path.join(d, "las.npy")) else None
    wp = os.path.join(d, "water.npy")
    w = detect(s1.decode(z["vv"]), s1.decode(z["vh"]), las, np.load(wp) if os.path.exists(wp) else None)
    w &= np.asarray(z["mask"], bool)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.save(out, w)
    return w


def current(area_id: str, day: str, shape=None):
    """(maska wody okresowej, data sceny) albo (None, None)."""
    s = scene_for(area_id, day)
    if s is None:
        return None, None
    w = scene_water(area_id, s)
    if shape is not None and w.shape != tuple(shape):
        return None, None
    return w, s


STAGE_Q = _MODEL["stage_flood_q"].value   # rejestr: params.MODEL
STAGE_MAX_SHARE = _MODEL["stage_flood_max_share"].value   # rejestr: params.MODEL
STAGE_TEST_Q = 95
_HAND: dict = {}
_PLAUS: dict = {}


def _below(hand, lev, dk):
    """Piksele poniżej poziomu wody połączone z korytem (HAND < 0,15 m) bez przejścia przez wał."""
    below = hand < lev
    if dk is not None and dk.shape == below.shape and dk.any():
        from scipy import ndimage as ndi
        b2 = below & ~dk
        lab, _ = ndi.label(b2)
        keep = np.unique(lab[b2 & (hand < 0.15)])
        below = np.isin(lab, keep[keep > 0])
    return below


def _plausible(d: str, key, hand, dk, vals) -> tuple:
    """(czy reguła ma sens, udział zalanego terenu otwartego przy stanie z STAGE_TEST_Q percentyla)."""
    k = (key, None if dk is None else int(dk.sum()))
    if k not in _PLAUS:
        lev = (float(np.percentile(vals, STAGE_TEST_Q)) - float(np.percentile(vals, STAGE_Q))) / 100.0
        op = np.ones(hand.shape, bool)
        for f in ("forest.npy", "water.npy"):
            p = os.path.join(d, f)
            if os.path.exists(p):
                a = np.load(p).astype(bool)
                if a.shape == op.shape:
                    op &= ~a
        share = float((_below(hand, lev, dk) & op).sum() / max(1, op.sum())) if lev > 0 else 0.0
        _PLAUS.clear()
        _PLAUS[k] = (share <= STAGE_MAX_SHARE, round(share, 2))
    return _PLAUS[k]


def stage_water(area_id: str, day: str, shape=None):
    """Zalew dna doliny ze stanu wodowskazu IMGW (19.12.2026): piksele niżej nad ciekiem (HAND) niż stan ponad
    STAGE_Q-ty percentyl stanów. Radar wiosną nie widzi wody w gęstych turzycach (odbicie zwierciadlane, ciemna
    scena), stan rzeki widzi. Zwraca (maska, {stacja, stan_cm, poziom_m}) albo (None, None)."""
    from trafficability import area, groundwater
    rz = groundwater.river_now(area_id, day)
    if not rz:
        return None, None
    d = area._dir(area_id)
    path = os.path.join(os.path.dirname(d), "_imgw", f"imgw_{groundwater._load(d)['info']['rzeka']['id']}.json")
    try:
        with open(path, encoding="utf-8") as fh:
            vals = [v for v in json.load(fh).get("stany", {}).values() if v is not None]
    except (OSError, ValueError, KeyError, TypeError):
        return None, None
    if len(vals) < 300:
        return None, None
    lev = (rz["stan_cm"] - float(np.percentile(vals, STAGE_Q))) / 100.0
    info = {"stacja": rz.get("nazwa"), "rzeka": rz.get("rzeka"), "stan_cm": rz["stan_cm"], "data": rz.get("data"),
            "poziom_m": round(lev, 2)}
    if lev <= 0:
        return None, info
    hp = os.path.join(d, "teren_dem.npz")
    if not os.path.exists(hp):
        return None, info
    key = (hp, os.path.getmtime(hp))
    if key not in _HAND:
        _HAND.clear()
        _HAND[key] = np.nan_to_num(np.load(hp)["hand"].astype(np.float32), nan=99.0)
    hand = _HAND[key]
    if shape is not None and hand.shape != tuple(shape):
        return None, info
    try:                                                   # wały z BDOT10k: woda dochodzi od koryta, nie przez wał
        from trafficability import roads
        dk = roads.dikes(area_id, fetch=False)
    except Exception:
        dk = None
    ok, share = _plausible(d, key, hand, dk, vals)
    info["udzial_przy_q95"] = share
    if not ok:                                             # np. Barycz: wodowskaz nie opisuje zalewu doliny
        info["wylaczona"] = True
        return None, info
    if dk is not None and dk.any():
        info["waly"] = True
    return _below(hand, lev, dk), info


def combined(area_id: str, day: str, shape=None):
    """Maska NO-GO z wody: radar (ostatnia scena) albo zalew ze stanu rzeki. (maska|None, scena, stan)."""
    w, s = current(area_id, day, shape)
    sw, si = stage_water(area_id, day, shape if shape is not None else (w.shape if w is not None else None))
    if sw is not None and w is not None and sw.shape == w.shape:
        return w | sw, s, si
    return (w if w is not None else sw), s, si


def apply(area_id: str, day: str, *statuses):
    """Statusy z NO-GO na wodzie z radaru i zalewie ze stanu rzeki (te same kształty)."""
    w, _, _ = combined(area_id, day, statuses[0].shape if statuses else None)
    if w is None or not w.any():
        return statuses if len(statuses) != 1 else statuses[0]
    out = tuple(np.where(w & (s >= 0), 2, s).astype(s.dtype) for s in statuses)
    return out if len(out) != 1 else out[0]


def geojson(area_id: str, day: str) -> dict:
    """Wielokąty wody z radaru (WGS84) dla dnia mapy."""
    from trafficability import area
    m = area.load(area_id)
    w, s = current(area_id, day)
    feats = []
    if w is not None and w.any():
        from pyproj import Transformer
        from rasterio import features as rfeat
        from rasterio.transform import from_bounds
        from shapely.geometry import mapping, shape
        from shapely.ops import transform
        h, wd = w.shape
        tw = Transformer.from_crs(m["epsg"], 4326, always_xy=True).transform
        for g, v in rfeat.shapes(w.astype(np.uint8), mask=w, transform=from_bounds(*m["bbox"], wd, h)):
            p = shape(g)
            feats.append({"type": "Feature", "geometry": mapping(transform(tw, p.simplify(5))),
                          "properties": {"ha": round(p.area / 1e4, 2)}})
    return {"type": "FeatureCollection", "features": feats, "scena": s, "dzien": day,
            "ha": round(sum(f["properties"]["ha"] for f in feats), 1),
            "opis": "Otwarta woda na scenie Sentinel-1 poza wodą stałą i lasem (NO-GO). Radar nie widzi wody wśród "
                    "roślinności ani pod koronami."}
