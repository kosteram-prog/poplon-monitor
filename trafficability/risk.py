"""Niepewność mapy przejezdności: zespół (ensemble) zaburzonych map nośności -> szansa NO-GO na piksel
i szansa przejazdu całej trasy.

Każdy członek zespołu mnoży RCI dnia przez exp(b + e):
  b  — błąd wspólny dla całego obszaru (kalibracja RCI z wilgotności, próg VCI pojazdu, poziom wilgotności z radaru
       i bilansu); rośnie z odległością od sceny radarowej (prognoza pogody, gasnąca waga radaru),
  e  — błąd lokalny (szum radaru, gleba z mapy), skorelowany przestrzennie na ok. CORR_M.
Status liczymy tym samym ciągiem co mapa dnia (mróz, śnieg, nachylenie, roślinność). Szansa NO-GO piksela =
udział członków, w których piksel jest NO-GO. Szansa przejazdu trasy = udział członków, w których żaden piksel trasy
nie jest NO-GO — błąd wspólny sprawia, że piksele trasy zawodzą razem, więc to nie jest iloczyn szans pikseli.

Wszystkie odchylenia są robocze (do zawężenia pomiarami terenowymi: po kalibracji mnożnika RCI błąd wspólny maleje).
"""
from __future__ import annotations

import os
from datetime import date

import numpy as np
from trafficability.params import MODEL as _MODEL

N_MEMBERS = 40
SIGMA_BIAS = _MODEL["sigma_bias"].value   # rejestr: params.MODEL
SIGMA_BIAS_CALIBRATED = _MODEL["sigma_bias_calibrated"].value   # rejestr: params.MODEL
SIGMA_LOCAL = _MODEL["sigma_local"].value   # rejestr: params.MODEL
SIGMA_LOCAL_NO_RADAR = _MODEL["sigma_local_no_radar"].value   # rejestr: params.MODEL
SIGMA_PER_DAY = _MODEL["sigma_per_day"].value   # rejestr: params.MODEL
CORR_M = _MODEL["corr_m"].value   # rejestr: params.MODEL
SEED = 20261217
VERSION = 1


def sigmas(meta: dict, info: dict, day: str) -> dict:
    """Odchylenia (ln RCI) dla dnia mapy."""
    calibrated = abs(float(meta.get("mnoznik_rci", 1.0)) - 1.0) > 1e-6
    b0 = SIGMA_BIAS_CALIBRATED if calibrated else SIGMA_BIAS
    try:
        lead = max(0, (date.fromisoformat(day) - date.fromisoformat(str(meta.get("scene"))[:10])).days)
    except (TypeError, ValueError):
        lead = 0
    w = float(info.get("radar_waga", 0.5) if info.get("radar_waga") is not None else 0.5)
    w = min(1.0, max(0.0, w))
    return {"wspolny": round(float(np.hypot(b0, SIGMA_PER_DAY * lead)), 3),
            "lokalny": round(SIGMA_LOCAL * w + SIGMA_LOCAL_NO_RADAR * (1 - w), 3),
            "dni_od_sceny": lead, "skalibrowane": calibrated}


def iter_factors(shape, sig: dict, res_m: float, n: int = N_MEMBERS, seed: int = SEED):
    """Mnożniki RCI członków po kolei, (h, w) każdy: bez trzymania (n, h, w) w pamięci (obszar 44 x 33 km: 0,6 GB).
    Członkowie są parami antytetyczni (średnia zespołu bez dryfu)."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    h, w = shape
    half = (n + 1) // 2
    b = rng.standard_normal(half) * sig["wspolny"]
    s_px = max(0.5, CORR_M / res_m / 2)
    k = 0
    for i in range(half):
        f = gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), s_px)
        f *= sig["lokalny"] / (f.std() or 1.0)
        for sgn in (1, -1):
            if k < n:
                yield np.exp(sgn * (b[i] + f)).astype(np.float32)
                k += 1


def factors(shape, sig: dict, res_m: float, n: int = N_MEMBERS, seed: int = SEED) -> np.ndarray:
    """(n, h, w) mnożniki RCI."""
    return np.stack(list(iter_factors(shape, sig, res_m, n, seed)))


def ensemble(g: dict, n: int = N_MEMBERS):
    """Statusy członków: (off, un, gr) każde (n, h, w) int8, plus odchylenia. g = routing.grids(...)."""
    from trafficability import routing
    sig = sigmas(g["meta"], g["info"], g["day"])
    rci = g["rci"]
    off = np.empty((n,) + rci.shape, np.int8)
    un, gr = np.empty_like(off), np.empty_like(off)
    for k, f in enumerate(iter_factors(rci.shape, sig, routing.RES_M, n)):
        off[k], un[k], gr[k] = g["member"](rci * f)
    return off, un, gr, sig


def p_nogo_stream(g: dict, n: int = N_MEMBERS):
    """Szansa NO-GO poza drogami liczona członek po członku (tylko liczniki w pamięci)."""
    from trafficability import routing
    sig = sigmas(g["meta"], g["info"], g["day"])
    rci = g["rci"]
    cnt = np.zeros(rci.shape, np.uint8)
    valid = np.zeros(rci.shape, bool)
    for f in iter_factors(rci.shape, sig, routing.RES_M, n):
        off = g["member"](rci * f)[0]
        cnt += (off == 2)
        valid |= off >= 0
    return np.where(valid, cnt / np.float32(n), np.nan).astype(np.float32), sig


def p_nogo(st: np.ndarray) -> np.ndarray:
    """Szansa NO-GO piksela (NaN tam, gdzie brak oceny we wszystkich członkach)."""
    valid = (st >= 0).any(axis=0)
    p = (st == 2).mean(axis=0).astype(np.float32)
    return np.where(valid, p, np.nan)


def quantile_status(st: np.ndarray, confidence: float) -> np.ndarray:
    """Status, którego nie przekracza się z prawdopodobieństwem `confidence` (np. 0.9 -> NO-GO, gdy >10% członków
    daje NO-GO). -1 (brak oceny) zostaje -1."""
    srt = np.sort(st, axis=0)
    k = min(st.shape[0] - 1, int(np.ceil(confidence * st.shape[0])) - 1)
    q = srt[max(k, 0)]
    return np.where((st < 0).all(axis=0), -1, q).astype(np.int8)


def path_success(path, lay: dict, off, un, gr) -> float:
    """Udział członków, w których żaden piksel trasy nie jest NO-GO (wg nawierzchni piksela)."""
    if not path:
        return float("nan")
    rr = np.array([p[0] for p in path])
    cc = np.array([p[1] for p in path])
    surf = lay["road"][rr, cc].astype(int)
    du = lay.get("dukt")
    off_px = surf == 0
    dk = np.zeros_like(off_px)
    if du is not None:                                  # możliwy dukt: nośność jak droga gruntowa
        dk = off_px & np.asarray(du, bool)[rr, cc]
        off_px = off_px & ~dk
    ok = np.ones(off.shape[0], bool)
    for arr, s in ((off, off_px), (un, (surf == 2) | dk), (gr, surf == 3)):
        if s.any():
            ok &= ~(arr[:, rr[s], cc[s]] == 2).any(axis=1)
    return float(ok.mean())


def prob_map(area_id: str, day: str, category: str) -> tuple[np.ndarray, dict]:
    """Szansa NO-GO poza drogami (teren otwarty i las z wjazdem) na dzień; zapis w katalogu dnia."""
    import json
    from trafficability import daily, routing, vegetation, roads
    od, meta, info = daily.locate(area_id, day)
    tag = f"v{VERSION}{vegetation.tag(area_id)}{roads.tag(area_id)}"
    p = os.path.join(od, f"ryzyko_{tag}_{category}_{day}.npz")
    if os.path.exists(p):
        z = np.load(p)
        return z["p"], json.loads(str(z["sig"]))
    g = routing.grids(area_id, category, day)
    pm, sig = p_nogo_stream(g)
    pm = np.where(g["forest"] & (g["st_off"] < 0), np.nan, pm).astype(np.float32)
    with open(p + ".part", "wb") as fh:                      # zapis przez plik tymczasowy
        np.savez_compressed(fh, p=pm.astype(np.float16), sig=json.dumps(sig))
    os.replace(p + ".part", p)
    return pm, sig


RISK_STOPS = ((0.0, (46, 158, 68)), (0.1, (166, 217, 106)), (0.3, (255, 224, 102)), (0.5, (253, 141, 60)),
              (0.7, (215, 48, 31)), (1.0, (128, 0, 38)))


def rgba(pm: np.ndarray) -> np.ndarray:
    """Kolory szansy NO-GO: zielony (pewnie przejezdne) -> bordowy (pewnie nieprzejezdne); NaN przezroczyste."""
    h, w = pm.shape
    out = np.zeros((h, w, 4), np.uint8)
    v = np.nan_to_num(pm, nan=-1.0)
    xs = [s[0] for s in RISK_STOPS]
    for ch in range(3):
        out[..., ch] = np.interp(np.clip(v, 0, 1), xs, [s[1][ch] for s in RISK_STOPS]).astype(np.uint8)
    out[..., 3] = np.where(v >= 0, 200, 0)
    return out


def png(area_id: str, day: str, category: str) -> str:
    from trafficability import area, daily
    od, _, _ = daily.locate(area_id, day)
    pm, _ = prob_map(area_id, day, category)
    name = f"ryzyko_{category}_{day}"
    area.write_layers(area_id, {name: rgba(pm)}, out_dir=od)
    return os.path.join(od, f"{name}.png")
