"""Dodatkowe orbity Sentinel-1 (więcej scen, młodszy radar w prognozie).

Test 17.12.2026 (Biebrza, 2024-2026): nad obszarem są 4 orbity po ok. 145 przelotów; archiwum używało jednej.
Orbity zstępujące (ok. 4 UTC) zwykle nie pokrywają całego obszaru. Druga orbita wznosząca (ta sama pora co główna)
pokrywa go: zgodność map z główną orbitą przy różnicy <= 1 dnia r = 0,69 (dwie kolejne sceny tej samej orbity 0,63).
Sama najnowsza scena z dowolnej orbity pogarsza prognozę (0,147 -> 0,150), ale średnia ważona najnowszej sceny
z każdej orbity poprawia ją o 8% (0,147 -> 0,135; wiek radaru 6,9 -> 2,3 dnia). Stąd: osobne referencje suche/mokre
na orbitę i łączenie anomalii w daily (wagi = zanik anomalii).

Pliki obszaru: orbity.json, scenes_o<orbita>/ (sceny + catalog.json), refs_o<orbita>.npz, indeks_o<orbita>/.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import numpy as np

MIN_FULL = 0.98            # scena musi pokrywać obszar w tylu procentach (jak w archiwum głównym)
MIN_SCENES = 30            # orbita z mniejszą liczbą pełnych scen nie jest używana
PROBE_N = 3                # tyle najnowszych przelotów sprawdzamy, czy orbita pokrywa obszar
WORKERS = 2                # Sentinel Hub: przy 4 wątkach limit 429
MAX_AGE_D = 20             # starsza scena dodatkowej orbity nie wchodzi do prognozy


def _dir(area_dir: str, orb: int) -> str:
    return os.path.join(area_dir, f"scenes_o{orb}")


def config(area_dir: str) -> dict:
    p = os.path.join(area_dir, "orbity.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def _enc(a):
    from trafficability import s1_archive as s1
    return np.where(np.isfinite(a), np.clip(np.round((a + s1.DB_OFFSET) * s1.DB_SCALE), 1, 65535), 0).astype(np.uint16)


def _fetch(m: dict, s: dict, token: str, fetch=None):
    from trafficability import s1_archive as s1
    fetch = fetch or s1.fetch_scene
    for k in range(4):
        try:
            return fetch(m["bbox"], m["epsg"], s["datetime"] if isinstance(s["datetime"], datetime)
                         else datetime.fromisoformat(s["datetime"]), s["orbit_state"], token)
        except RuntimeError as e:
            if "429" not in str(e) or k == 3:
                raise
            time.sleep(6 * (k + 1))


def _save_scene(folder: str, day: str, vv, vh, mask):
    p = os.path.join(folder, f"{day}.npz")
    with open(p + ".part", "wb") as fh:
        np.savez_compressed(fh, vv=_enc(vv), vh=_enc(vh), mask=np.asarray(mask, bool))
    os.replace(p + ".part", p)


def choose(area_id: str, token: str, catalog: list, fetch=None) -> dict:
    """Wybiera dodatkowe orbity: ten sam kierunek co główna, pełne pokrycie obszaru w próbnych scenach."""
    from trafficability import area
    d = area._dir(area_id)
    m = area.load(area_id)
    from trafficability import s1_archive as s1
    main = s1.pick_orbit(catalog)                    # ta sama reguła co przy budowie archiwum głównego
    state = next((s.get("orbit_state") or "" for s in catalog if s["relative_orbit"] == main), "").lower()
    cands = {}
    for s in catalog:
        if s["relative_orbit"] != main and (s.get("orbit_state") or "").lower() == state:
            cands.setdefault(s["relative_orbit"], []).append(s)
    extra, test = [], {}
    for orb, sc in sorted(cands.items(), key=lambda kv: -len(kv[1])):
        folder = _dir(d, orb)
        os.makedirs(folder, exist_ok=True)
        cover = []
        for s in sorted(sc, key=lambda x: x["datetime"])[-PROBE_N:]:
            try:
                vv, vh, mask = _fetch(m, s, token, fetch)
            except Exception:
                continue
            cover.append(float(np.mean(mask)))
            if cover[-1] >= MIN_FULL:
                _save_scene(folder, _day(s), vv, vh, mask)
        ok = bool(cover) and float(np.median(cover)) >= MIN_FULL and len(sc) >= MIN_SCENES
        test[str(orb)] = {"przeloty": len(sc), "pokrycie_proby": [round(c, 3) for c in cover], "uzyta": ok}
        if ok:
            extra.append(orb)
    cfg = {"glowna": main, "dodatkowe": extra, "test": test, "wybrano": datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(d, "orbity.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False)
    return cfg


def _day(s) -> str:
    t = s["datetime"]
    return (t.isoformat() if isinstance(t, datetime) else str(t))[:10]


def sync(area_id: str, token: str, catalog: list, budget_s: float = 600, fetch=None) -> dict:
    """Pobiera brakujące sceny dodatkowych orbit i zapisuje ich katalog z flagą użyteczności (mróz, śnieg)."""
    from trafficability import area, s1_archive as s1
    d = area._dir(area_id)
    m = area.load(area_id)
    cfg = config(d)
    t0 = time.time()
    res = {}
    for orb in cfg.get("dodatkowe", []):
        folder = _dir(d, orb)
        os.makedirs(folder, exist_ok=True)
        sc = [s for s in catalog if s["relative_orbit"] == orb]
        todo = [s for s in sc if not os.path.exists(os.path.join(folder, f"{_day(s)}.npz"))]

        def job(s):
            if time.time() - t0 > budget_s:
                return 0
            try:
                vv, vh, mask = _fetch(m, s, token, fetch)
            except Exception:
                return 0
            _save_scene(folder, _day(s), vv, vh, mask)
            return 1
        with ThreadPoolExecutor(WORKERS) as ex:
            n = sum(ex.map(job, todo))
        cp = os.path.join(folder, "catalog.json")
        old = {}
        if os.path.exists(cp):
            with open(cp, encoding="utf-8") as fh:
                old = {c["datetime"][:10]: c for c in json.load(fh)}
        new = [s for s in sc if _day(s) not in old and os.path.exists(os.path.join(folder, f"{_day(s)}.npz"))]
        if new:
            dts = [s["datetime"] if isinstance(s["datetime"], datetime) else datetime.fromisoformat(s["datetime"])
                   for s in new]
            lat, lon = m["center"]
            try:
                flags = s1.scene_flags(lat, lon, dts)
            except Exception:
                flags = [{"usable": True}] * len(new)
            for s, t, f in zip(new, dts, flags):
                old[_day(s)] = {"datetime": t.isoformat(), "relative_orbit": orb, "usable": bool(f.get("usable"))}
            with open(cp + ".part", "w", encoding="utf-8") as fh:
                json.dump(sorted(old.values(), key=lambda c: c["datetime"]), fh)
            os.replace(cp + ".part", cp)
        res[str(orb)] = {"pobrano": n, "brakuje": len(todo) - n, "scen": len(old)}
    return res


def refs(area_dir: str, orb: int) -> dict | None:
    """Referencje sucha/mokra/czułość dla orbity (jak dla głównej), przeliczane gdy przybyło > 10% scen."""
    from trafficability import s1_archive as s1
    folder = _dir(area_dir, orb)
    cp = os.path.join(folder, "catalog.json")
    if not os.path.exists(cp):
        return None
    with open(cp, encoding="utf-8") as fh:
        cat = [c for c in json.load(fh) if c.get("usable")]
    rp = os.path.join(area_dir, f"refs_o{orb}.npz")
    if os.path.exists(rp):
        z = np.load(rp)
        if int(z["n_kat"]) * 1.1 >= len(cat):
            return {"dry_db": z["dry_db"], "wet_db": z["wet_db"], "sensitivity_db": z["sensitivity_db"]}
    files, shape = [], None
    for c in cat:
        f = os.path.join(folder, f"{c['datetime'][:10]}.npz")
        if os.path.exists(f):
            z = np.load(f)
            if z["mask"].mean() >= MIN_FULL:
                files.append(f)
                shape = z["vv"].shape
    if len(files) < MIN_SCENES:
        return None
    r = s1.strip_stats(files, ("vv",), lambda st: s1.references(st["vv"], np.ones(len(files), bool)), shape)
    with open(rp + ".part", "wb") as fh:
        np.savez_compressed(fh, dry_db=r["dry_db"], wet_db=r["wet_db"], sensitivity_db=r["sensitivity_db"],
                            n_kat=len(cat))
    os.replace(rp + ".part", rp)
    return {k: r[k] for k in ("dry_db", "wet_db", "sensitivity_db")}


def latest(area_dir: str, day: date) -> list:
    """[(data, orbita, indeks mi)] - najnowsza użyteczna pełna scena każdej dodatkowej orbity, nie później niż day
    i nie starsza niż MAX_AGE_D."""
    from trafficability import s1_archive as s1
    out = []
    for orb in config(area_dir).get("dodatkowe", []):
        folder = _dir(area_dir, orb)
        cp = os.path.join(folder, "catalog.json")
        if not os.path.exists(cp):
            continue
        with open(cp, encoding="utf-8") as fh:
            cat = [c for c in json.load(fh) if c.get("usable")]
        cands = sorted((date.fromisoformat(c["datetime"][:10]) for c in cat), reverse=True)
        r = None
        for t in cands:
            if t > day or (day - t).days > MAX_AGE_D:
                continue
            f = os.path.join(folder, f"{t.isoformat()}.npz")
            if not os.path.exists(f) or np.load(f)["mask"].mean() < MIN_FULL:
                continue
            r = r or refs(area_dir, orb)
            if r is None:
                break
            out.append((t, orb, _mi(area_dir, orb, t, r)))
            break
    return out


def _mi(area_dir: str, orb: int, t: date, r: dict) -> np.ndarray:
    from trafficability import s1_archive as s1
    cache = os.path.join(area_dir, f"indeks_o{orb}")
    os.makedirs(cache, exist_ok=True)
    p = os.path.join(cache, f"{t.isoformat()}.npy")
    rp = os.path.join(area_dir, f"refs_o{orb}.npz")
    if os.path.exists(p) and os.path.getmtime(p) >= os.path.getmtime(rp):
        a = np.load(p)
        return np.where(a == 255, np.nan, a / s1.MI_SCALE).astype(np.float32)
    z = np.load(os.path.join(_dir(area_dir, orb), f"{t.isoformat()}.npz"))
    mi = s1.box_mean(s1.moisture_index(s1.decode(z["vv"]), r), 2)
    enc = np.where(np.isfinite(mi), np.clip(np.round(mi * s1.MI_SCALE), 0, 254), 255).astype(np.uint8)
    np.save(p + ".part.npy", enc)
    os.replace(p + ".part.npy", p)
    return np.where(enc == 255, np.nan, enc / s1.MI_SCALE).astype(np.float32)


def blend(anoms: list) -> np.ndarray | float:
    """anoms: [(waga zaniku w, anomalia a)]. Prognoza = suma w^2 a / suma w (dla jednej sceny = w a)."""
    den = sum(w for w, _ in anoms)
    if den <= 0:
        return 0.0
    return sum(w * w * a for w, a in anoms) / den
