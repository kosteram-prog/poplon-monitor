"""API analiz wieloletnich stref plonu (/api/yield/analysis).

Logika w yield_multi.py, raport PDF w yield_report.py. Liczenie (N lat ×
jedno zapytanie Process API) trwa do kilku minut, więc POST startuje
wątek w tle, a UI odpytuje listę o status (wzorzec status pending/
running/done/error jak w yield_maps).
"""
import json
import logging
import os
import re
from threading import Thread
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

import db
import yield_multi as ymu
import yield_mvi as ym
from auth import require_operator_key

log = logging.getLogger("yield_multi_api")
router = APIRouter(prefix="/api/yield/analysis", tags=["yield"])


class YearEntry(BaseModel):
    year: int = Field(..., ge=2017, le=2100)
    crop: str = Field(..., min_length=2, max_length=40)
    yield_t_ha: float = Field(..., gt=0, le=200)
    date_from: Optional[str] = None
    date_to: Optional[str] = None


class FertParams(BaseModel):
    label: Optional[str] = Field(None, max_length=60, description="nazwa zabiegu, np. N1 — ruszenie wegetacji")
    term: Optional[str] = Field(None, max_length=40, description="termin, np. marzec / BBCH 30 / 2026-03-15")
    fert_name: Optional[str] = Field(None, max_length=80, description="np. NPK 6-20-30, mocznik")
    avg_dose_kg_ha: float = Field(..., gt=0, le=5000)
    strategy: str = Field("potencjal")
    rounding_kg: int = Field(5, ge=1, le=100)
    dose_min_kg_ha: Optional[float] = Field(None, ge=0)
    dose_max_kg_ha: Optional[float] = Field(None, gt=0)
    working_width_m: float = Field(ymu.DEFAULT_WORKING_WIDTH_M, ge=3, le=60,
                                   description="szerokość robocza rozsiewacza/siewnika [m]")

    @field_validator("strategy")
    @classmethod
    def _s(cls, v):
        if v not in ymu.STRATEGIES:
            raise ValueError(f"strategia: {' albo '.join(ymu.STRATEGIES)}")
        return v


class PlanRequest(BaseModel):
    fertilizers: List[FertParams] = Field(..., min_length=1, max_length=12)


class AnalysisRequest(BaseModel):
    label: Optional[str] = Field(None, max_length=120)
    parcel_id: Optional[str] = Field(None, max_length=600)
    geometry_wkt: Optional[str] = None
    years: List[YearEntry] = Field(..., min_length=2, max_length=10)
    fertilizer: Optional[FertParams] = None                      # stare API (jeden nawóz)
    fertilizers: Optional[List[FertParams]] = Field(None, max_length=12)   # plan nawożenia

    @field_validator("years")
    @classmethod
    def _unique_years(cls, v):
        ys = [e.year for e in v]
        if len(set(ys)) != len(ys):
            raise ValueError("lata w płodozmianie muszą być różne")
        return v


def _resolve_geometry(parcel_id, geometry_wkt):
    import core
    import water_geometry as wg
    from shapely import wkt as shapely_wkt
    if geometry_wkt:
        geom = shapely_wkt.loads(geometry_wkt)
    elif parcel_id and wg.is_polish_parcel_ids(parcel_id):
        try:
            geom = shapely_wkt.loads(wg.geometry_from_parcel_ids(parcel_id)["geometry_wkt"])
        except core.AppError as e:
            raise HTTPException(status_code=422, detail=str(e))
    else:
        raise HTTPException(status_code=422, detail="Podaj numer działki TERYT albo obrys pola (mapa / WKT).")
    try:
        wg.check_field_extent(geom)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return geom


def _run_analysis(aid: int, geom, years: list, plan: Optional[list]):
    try:
        stats = ymu.build_analysis(geom, years, aid)
        if plan:
            _apply_plan(aid, stats, plan)
        db.update_yield_analysis(aid, status="done", stats_json=json.dumps(stats))
    except Exception as e:
        log.exception("Analiza wieloletnia %s nieudana", aid)
        db.update_yield_analysis(aid, status="error", error=str(e))


def _apply_plan(aid: int, stats: dict, plan: list):
    """Liczy dawki dla każdego nawozu planu i zapisuje pliki aplikacyjne
    (dawki_<i>.geojson + dawki_<i>_shp.zip). Wynik w stats['fertilizers'];
    błędy pojedynczych nawozów w stats['fertilizer_errors']."""
    import glob
    adir = os.path.join(ymu.ANALYSES_DIR, str(aid))
    for path in glob.glob(os.path.join(adir, "dawki*")):
        try:
            os.remove(path)
        except OSError:
            pass
    obrys = os.path.join(adir, "obrys.wkt")
    if not os.path.exists(obrys):          # analizy sprzed zapisu obrysu
        row = db.get_yield_analysis(aid)
        if row and row.get("geometry_wkt") and os.path.isdir(adir):
            with open(obrys, "w", encoding="utf-8") as fh:
                fh.write(row["geometry_wkt"])
    ferts, errors, mz_cache = [], [], {}
    for i, fert in enumerate(plan, start=1):
        try:
            # strefy uogólnione do szerokości roboczej maszyny (osobno dla
            # każdej szerokości — PK i N mogą iść różnymi rozsiewaczami);
            # dawki rozdzielane na ICH powierzchnie, więc plik = raport = kg
            width = float(fert.get("working_width_m") or ymu.DEFAULT_WORKING_WIDTH_M)
            if width not in mz_cache:
                mz_cache[width] = ymu.machine_zones(adir, width)
            mz = mz_cache[width]
            f = ymu.fertilizer_doses(mz["zones"], fert["avg_dose_kg_ha"], fert["strategy"],
                                     fert.get("rounding_kg", 5), fert.get("dose_min_kg_ha"),
                                     fert.get("dose_max_kg_ha"))
            f["working_width_m"] = width
            f["n_polygons"] = mz["n_polygons"]
            f["n_vertices"] = mz["n_vertices"]
            f["merged_zones"] = mz["dropped"]
            f["fert_name"] = fert.get("fert_name")
            f["label"] = (fert.get("label") or "").strip() or None
            f["term"] = (fert.get("term") or "").strip() or None
            f["idx"] = i
            f["composition"] = ymu.parse_composition(f["fert_name"])
            ymu.add_edge_dose(f, stats.get("field_area_ha"))
            _write_prescription(aid, f, i, mz)
            ferts.append(f)
        except ValueError as e:
            errors.append(f"{fert.get('label') or fert.get('fert_name') or f'zabieg {i}'}: {e}")
    stats["fertilizers"] = ferts
    nutr = ymu.plan_nutrients(ferts)
    if nutr:
        stats["nutrients"] = nutr
    else:
        stats.pop("nutrients", None)
    stats.pop("fertilizer", None)
    stats.pop("fertilizer_error", None)
    if errors:
        stats["fertilizer_errors"] = errors
    else:
        stats.pop("fertilizer_errors", None)


def _write_prescription(aid: int, fert: dict, idx: int, mz: Optional[dict] = None):
    adir = os.path.join(ymu.ANALYSES_DIR, str(aid))
    gj = (ymu.machine_prescription_geojson(adir, fert, mz) if mz is not None
          else ymu.prescription_geojson(adir, fert))
    fert["n_polygons"] = len(gj["features"])          # = liczba rekordów w SHP (z pasem brzegowym)
    with open(os.path.join(adir, f"dawki_{idx}.geojson"), "w", encoding="utf-8") as f:
        json.dump(gj, f)
    ymu.prescription_shapefile_zip(gj, os.path.join(adir, f"dawki_{idx}_shp.zip"),
                                   arcname=ymu.app_file_stem(fert))


@router.post("")
def analysis_create(req: AnalysisRequest, _auth=Depends(require_operator_key)):
    geom = _resolve_geometry(req.parcel_id, req.geometry_wkt)
    years = [e.model_dump() for e in req.years]
    plan = ([f.model_dump() for f in req.fertilizers] if req.fertilizers
            else ([req.fertilizer.model_dump()] if req.fertilizer else None))
    return _start_analysis(req.label or req.parcel_id, req.parcel_id, geom, years, plan)


def _start_analysis(label, parcel_id, geom, years: list, plan: Optional[list]) -> dict:
    aid = db.add_yield_analysis(label=label, parcel_id=parcel_id,
                                geometry_wkt=geom.wkt, years_json=json.dumps(years),
                                fert_json=json.dumps(plan) if plan else None)
    db.update_yield_analysis(aid, status="running")
    Thread(target=_run_analysis, args=(aid, geom, years, plan), daemon=True).start()
    return {"id": aid, "status": "running"}


def _a_or_404(aid: int) -> dict:
    a = db.get_yield_analysis(aid)
    if not a:
        raise HTTPException(status_code=404, detail="Nie ma takiej analizy")
    return a


def _public(a: dict, with_geojson=False) -> dict:
    out = {k: a[k] for k in ("id", "label", "parcel_id", "status", "error", "created_at")}
    out["years"] = json.loads(a["years_json"]) if a.get("years_json") else []
    out["fertilizer_params"] = json.loads(a["fert_json"]) if a.get("fert_json") else None
    out["stats"] = json.loads(a["stats_json"]) if a.get("stats_json") else None
    soil = json.loads(a["soil_json"]) if a.get("soil_json") else None
    out["soil"] = soil
    adir = os.path.join(ymu.ANALYSES_DIR, str(a["id"]))
    st = out["stats"]
    if st and "suitability" not in st and os.path.isdir(adir):
        try:                               # analizy sprzed oceny przydatności — z zapisanych map
            st["suitability"] = ymu.suitability_from_files(adir, st)
        except Exception as e:
            log.info("Ocena przydatności analizy %s niedostępna: %s", a["id"], e)
    if with_geojson:
        mp = os.path.join(adir, ymu.MIXED_FILE)
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as f:
                out["mixed_geojson"] = json.load(f)
        out["geometry_wkt"] = a.get("geometry_wkt")
        p = os.path.join(ymu.ANALYSES_DIR, str(a["id"]), "strefy.geojson")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                out["zones_geojson"] = json.load(f)
            out["zones_view_geojson"] = _zones_view(a)
    return out


def _field(a: dict):
    """Obrys pola: obrys.wkt w katalogu analizy albo geometria z bazy."""
    try:
        from shapely import wkt as shapely_wkt
        p = os.path.join(ymu.ANALYSES_DIR, str(a["id"]), "obrys.wkt")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                return shapely_wkt.loads(fh.read())
        return shapely_wkt.loads(a["geometry_wkt"]) if a.get("geometry_wkt") else None
    except Exception:
        return None


def _zones_view(a: dict):
    """Strefy z gładkimi granicami do mapy w aplikacji; dla starszych analiz
    liczone raz z strefy.tif i zapisywane (strefy_widok.geojson)."""
    adir = os.path.join(ymu.ANALYSES_DIR, str(a["id"]))
    vp = os.path.join(adir, ym.ZONES_VIEW)
    if os.path.exists(vp):
        with open(vp, encoding="utf-8") as f:
            return json.load(f)
    tp = os.path.join(adir, "strefy.tif")
    if not os.path.exists(tp):
        return None
    try:
        import rasterio
        with rasterio.open(tp) as ds:
            z, tr = ds.read(1), ds.transform
        return ym.write_zones_view(adir, z, tr, _field(a))
    except Exception as e:
        log.warning("Gładkie strefy analizy %s niedostępne: %s", a["id"], e)
        return None


@router.get("")
def analysis_list():
    return [_public(a) for a in db.get_yield_analyses()]


@router.get("/{aid}")
def analysis_get(aid: int):
    return _public(_a_or_404(aid), with_geojson=True)


@router.post("/{aid}/fertilizer")
def analysis_set_fertilizer(aid: int, req: PlanRequest, _auth=Depends(require_operator_key)):
    """Ustawia/przelicza CAŁY plan nawożenia (1–10 nawozów) — bez nowych
    zapytań satelitarnych. Pliki aplikacyjne per nawóz: dawki_<i>.geojson,
    dawki_<i>_shp.zip."""
    a = _a_or_404(aid)
    if a["status"] != "done" or not a.get("stats_json"):
        raise HTTPException(status_code=409, detail="Analiza jeszcze nie jest policzona.")
    stats = json.loads(a["stats_json"])
    plan = [f.model_dump() for f in req.fertilizers]
    _apply_plan(aid, stats, plan)
    if not stats.get("fertilizers") and stats.get("fertilizer_errors"):
        raise HTTPException(status_code=422, detail="; ".join(stats["fertilizer_errors"]))
    db.update_yield_analysis(aid, stats_json=json.dumps(stats), fert_json=json.dumps(plan))
    return {"id": aid, "fertilizers": stats["fertilizers"],
            "errors": stats.get("fertilizer_errors", [])}


@router.post("/{aid}/mixed_check")
def analysis_mixed_check(aid: int, _auth=Depends(require_operator_key)):
    """Kontrola różnych upraw w obrysie dla analizy policzonej wcześniej
    (1 zapytanie fenologii na rok, kilkanaście sekund)."""
    a = _a_or_404(aid)
    if a.get("status") != "done" or not a.get("stats_json"):
        raise HTTPException(status_code=409, detail="Analiza nie jest jeszcze policzona.")
    stats = json.loads(a["stats_json"])
    field = _field(a)
    if field is None:
        raise HTTPException(status_code=409, detail="Brak obrysu pola w tej analizie.")
    years = [y["year"] for y in stats.get("years", []) if y.get("status") == "ok"]
    try:
        info, suit = ymu.check_field(os.path.join(ymu.ANALYSES_DIR, str(aid)), field, years)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    stats["mixed_crops"], stats["suitability"] = info, suit
    db.update_yield_analysis(aid, stats_json=json.dumps(stats))
    return {"mixed_crops": info, "suitability": suit}


@router.post("/{aid}/split")
def analysis_split(aid: int, _auth=Depends(require_operator_key)):
    """Nowa analiza tego pola BEZ części z inną uprawą (ten sam płodozmian
    i plan nawożenia) — strefy i dawki bez fałszywej „słabej strefy"."""
    a = _a_or_404(aid)
    field = _field(a)
    if field is None:
        raise HTTPException(status_code=409, detail="Brak obrysu pola w tej analizie.")
    try:
        geom, ha = ymu.split_geometry(os.path.join(ymu.ANALYSES_DIR, str(aid)), field)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    years = json.loads(a["years_json"]) if a.get("years_json") else []
    plan = json.loads(a["fert_json"]) if a.get("fert_json") else None
    label = ((a.get("label") or a.get("parcel_id") or f"analiza {aid}")[:80]
             + " — bez części z inną uprawą")
    out = _start_analysis(label, a.get("parcel_id"), geom, years, plan)
    return out | {"area_ha": ha, "source_id": aid}


@router.post("/{aid}/soil")
async def analysis_upload_soil(aid: int, file: UploadFile = File(...),
                               _auth=Depends(require_operator_key)):
    a = _a_or_404(aid)
    data = await file.read()
    if len(data) > 2_000_000:
        raise HTTPException(status_code=413, detail="Plik za duży (limit 2 MB).")
    try:
        parsed = ymu.parse_soil_csv(data)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    samples = parsed["samples"]
    zones_tif = os.path.join(ymu.ANALYSES_DIR, str(aid), "strefy.tif")
    if a["status"] == "done" and os.path.exists(zones_tif):
        samples = ymu.assign_sample_zones(samples, zones_tif)
    soil = {"filename": file.filename, "samples": samples, "warnings": parsed["warnings"],
            "zone_summary": ymu.soil_zone_summary(samples)}
    db.update_yield_analysis(aid, soil_json=json.dumps(soil))
    return {"id": aid, "n_samples": len(samples), "warnings": parsed["warnings"],
            "zone_summary": soil["zone_summary"]}


@router.get("/{aid}/report.pdf")
def analysis_report(aid: int):
    a = _a_or_404(aid)
    if a["status"] != "done":
        raise HTTPException(status_code=409, detail="Analiza jeszcze nie jest policzona.")
    import yield_report
    path = yield_report.build_analysis_pdf(_public(a, with_geojson=True))
    label = re.sub(r"[^\w\-]+", "_", (a.get("label") or f"analiza_{aid}"))[:60]
    return FileResponse(path, media_type="application/pdf",
                        filename=f"strefy_plonu_{label}.pdf")


@router.get("/{aid}/pakiet.zip")
def analysis_bundle(aid: int):
    """Jeden ZIP: raport PDF + dla każdego zabiegu folder z SHP i GeoJSON."""
    a = _a_or_404(aid)
    if a["status"] != "done":
        raise HTTPException(status_code=409, detail="Analiza jeszcze nie jest policzona.")
    pub = _public(a, with_geojson=True)
    ferts = (pub["stats"] or {}).get("fertilizers") or []
    if not ferts:
        raise HTTPException(status_code=409, detail="Najpierw zapisz plan nawożenia.")
    import yield_report
    pdf = yield_report.build_analysis_pdf(pub)
    adir = os.path.join(ymu.ANALYSES_DIR, str(aid))
    out = ymu.plan_bundle_zip(adir, ferts, os.path.join(adir, "pakiet.zip"), report_pdf=pdf)
    label = re.sub(r"[^\w\-]+", "_", (a.get("label") or f"analiza_{aid}"))[:60]
    return FileResponse(out, media_type="application/zip",
                        filename=f"plan_nawozenia_{label}.zip")


_FILE_RE = re.compile(r"^(nakladka\.png|strefy\.geojson|strefy\.tif|rel_sredni\.tif|"
                      r"dawki\.geojson|dawki_shp\.zip|dawki_\d{1,2}\.geojson|"
                      r"dawki_\d{1,2}_shp\.zip|rok_\d{4}\.png|rel_\d{4}\.tif)$")
_MIME = {".png": "image/png", ".geojson": "application/geo+json", ".tif": "image/tiff",
         ".zip": "application/zip", ".pdf": "application/pdf"}


@router.get("/{aid}/file/{name}")
def analysis_file(aid: int, name: str):
    a = _a_or_404(aid)
    if not _FILE_RE.match(name):
        raise HTTPException(status_code=404, detail="Nieznany plik")
    path = os.path.join(ymu.ANALYSES_DIR, str(aid), name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Plik nie istnieje")
    if name.endswith(".png"):             # stare nakładki (piksele 10 m) -> wygładzone, raz
        import raster_smooth
        tif = "rel_sredni.tif" if name == "nakladka.png" else name.replace("rok_", "rel_").replace(".png", ".tif")
        raster_smooth.ensure_overlay(path, os.path.join(os.path.dirname(path), tif), _field(a))
    ext = os.path.splitext(name)[1]
    return FileResponse(path, media_type=_MIME.get(ext, "application/octet-stream"),
                        filename=f"analiza_{aid}_{name}")


@router.delete("/{aid}")
def analysis_delete(aid: int, _auth=Depends(require_operator_key)):
    import shutil
    _a_or_404(aid)
    db.delete_yield_analysis(aid)
    shutil.rmtree(os.path.join(ymu.ANALYSES_DIR, str(aid)), ignore_errors=True)
    return {"status": "deleted"}
