"""Gdzie da się wjechać: płaty terenu poza drogami, przejezdne danego dnia i osiągalne z sieci dróg.

Dla pojazdu i dnia liczymy czas dojazdu z dróg utwardzonych (a gdy ich nie ma, z dowolnych dróg) do każdego piksela,
tym samym modelem co trasy (routing.cost_grid): las, woda, zabudowa i tory blokują jazdę poza drogą, cieki blokują
pojazdy drogowe, a terenowym dodają czas. Płat to spójny kawałek terenu poza drogą ze statusem GO albo CAUTION
(drogi gruntowe i szutrowe przez płat go nie dzielą),
do którego da się dojechać, co najmniej MIN_HA. Dla każdego płatu: powierzchnia, czas dojazdu, punkt wjazdu (pierwszy
piksel płatu na najszybszej drodze dojazdu) i udział CAUTION.

"Pewny" płat: co najmniej STABLE_SHARE jego pikseli jest przejezdnych (GO/CAUTION) w każdym dniu map na 10 dni.
Liczone tylko, gdy wybrany dzień należy do tych map. Wynik: dzienne/dojazd_v<wersja>_<pojazd>_<dzień>.json.
"""
from __future__ import annotations

import json
import os

import numpy as np

VERSION = 3
MIN_HA = 1.0
STABLE_SHARE = 0.8


def _stable_mask(area_id: str, category: str, shape) -> np.ndarray | None:
    """Piksele przejezdne (GO/CAUTION) w każdym dniu map na 10 dni; None bez map dziennych."""
    from trafficability import daily
    meta = daily.load_meta(area_id)
    if not meta or not meta.get("days"):
        return None
    ok = np.ones(shape, bool)
    for x in meta["days"]:
        st = daily.status_day(area_id, x["date"], category)
        ok &= (st >= 0) & (st <= 1)
    return ok


def reachable(area_id: str, day: str | None, category: str, min_ha: float = MIN_HA) -> dict:
    from pyproj import Transformer
    from rasterio import features
    from rasterio.transform import from_bounds
    from scipy import ndimage as ndi
    from shapely.geometry import mapping, shape as shp
    from shapely.ops import transform as sh_transform
    from skimage.graph import MCP_Geometric
    from trafficability import area, daily, routing
    g = routing.grids(area_id, category, day)
    day = g["day"]
    od = daily.locate(area_id, day)[0]
    d = area._dir(area_id)
    from trafficability import vegetation
    from trafficability import forest_lines
    from trafficability import roads as _roads
    tag = vegetation.tag(area_id) + forest_lines.tag(area_id) + _roads.tag(area_id) + \
          ("p" if os.path.exists(os.path.join(d, "przeszkody.npz")) else "b")
    cache = os.path.join(od, f"dojazd_v{VERSION}{tag}_{category}_{day}.json")
    if os.path.exists(cache) and min_ha == MIN_HA:
        with open(cache, encoding="utf-8") as fh:
            return json.load(fh)
    m, lay, st = g["m"], g["lay"], g["st_off"]
    road = lay["road"]
    cost = routing.cost_grid(category, lay, st, g["st_un"], g["forest"], False, g["st_gr"])
    h, w = cost.shape
    src = np.argwhere((road == 1) & (cost > 0))
    zrodlo = "drogi utwardzone"
    if not len(src):
        src, zrodlo = np.argwhere((road > 0) & (cost > 0)), "drogi"
    x0, y0, x1, y1 = m["bbox"]
    pix = (x1 - x0) / w
    ha_px = pix ** 2 / 10000
    inside = area.inside_mask(m, (h, w))
    out = {"type": "FeatureCollection", "dzien": day, "pojazd": category, "min_ha": min_ha, "zrodlo": zrodlo,
           "features": [], "suma_ha": 0.0, "pewne": 0, "teren_ha": round(float(inside.sum()) * ha_px, 1),
           "stabilnosc": None}
    if len(src):
        mcp = MCP_Geometric(np.where(cost > 0, cost, -1.0), fully_connected=True)
        cum, _ = mcp.find_costs([tuple(p) for p in src])
        cum = np.where(np.isfinite(cum), cum, np.inf)
        cand = (road == 0) & (cost > 0) & np.isfinite(cum) & (st >= 0) & (st <= 1) & inside
        # drogi gruntowe i szutrowe przez łąkę nie dzielą płatu: łączymy przez nie, ale liczymy tylko teren poza drogą
        link = cand | ((road >= 2) & (cost > 0) & np.isfinite(cum) & inside)
        lab, n = ndi.label(link, np.ones((3, 3), bool))
        lab = np.where(cand, lab, 0)
        min_px = max(1, int(round(min_ha / ha_px)))
        stable = _stable_mask(area_id, category, (h, w)) if any(x["date"] == day for x in
                                                                (daily.load_meta(area_id) or {}).get("days", [])) else None
        out["stabilnosc"] = "10 dni map" if stable is not None else None
        tf = from_bounds(x0, y0, x1, y1, w, h)
        to_wgs = Transformer.from_crs(m["epsg"], 4326, always_xy=True).transform
        if n:
            idx = np.arange(1, n + 1)
            sizes = ndi.sum(cand, lab, idx)
            keep = idx[sizes >= min_px]
            keep_set = set(int(k) for k in keep)
            lab = np.where(np.isin(lab, keep), lab, 0).astype(np.int32)
            tmin = ndi.minimum(cum, lab, keep) if len(keep) else []
            tpos = ndi.minimum_position(cum, lab, keep) if len(keep) else []
            caut = ndi.mean(st == 1, lab, keep) if len(keep) else []
            stab = ndi.mean(stable, lab, keep) if (stable is not None and len(keep)) else [None] * len(keep)
            info = {int(k): (float(t), p, float(c), s) for k, t, p, c, s in zip(keep, tmin, tpos, caut, stab)}
            geoms = {}
            for geom, v in features.shapes(lab, mask=lab > 0, transform=tf):
                v = int(v)
                if v in keep_set:
                    geoms.setdefault(v, []).append(shp(geom))
            feats = []
            for k, parts in geoms.items():
                from shapely.ops import unary_union
                poly = unary_union(parts).buffer(pix * 0.5, join_style=1).buffer(-pix * 0.5, join_style=1).simplify(pix * 0.5)
                if poly.is_empty:
                    continue
                t, (r, c), cshare, sshare = info[k]
                lon, lat = to_wgs(x0 + (c + 0.5) * pix, y1 - (r + 0.5) * pix)
                ha = float(sizes[k - 1]) * ha_px
                feats.append({"type": "Feature", "geometry": mapping(sh_transform(to_wgs, poly)),
                              "properties": {"ha": round(ha, 1), "czas_min": max(1, round(t / 60)),
                                             "wjazd": [round(float(lat), 6), round(float(lon), 6)],
                                             "caution_pct": round(cshare * 100),
                                             "pewny": None if sshare is None else bool(sshare >= STABLE_SHARE),
                                             "pewny_pct": None if sshare is None else round(float(sshare) * 100)}})
            feats.sort(key=lambda f: (f["properties"]["czas_min"], -f["properties"]["ha"]))
            for i, f in enumerate(feats, 1):
                f["properties"]["nr"] = i
            out["features"] = feats
            out["suma_ha"] = round(sum(f["properties"]["ha"] for f in feats), 1)
            out["pewne"] = sum(1 for f in feats if f["properties"]["pewny"])
    out = json.loads(json.dumps(out))
    if min_ha == MIN_HA:
        tmp = cache + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False)
        os.replace(tmp, cache)
    return out
