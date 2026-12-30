"""API obszarów terenu (/api/teren) i strona /teren. Logika w trafficability/area.py."""
from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from auth import require_operator_key
from trafficability import area, daily, fieldplan, fieldwork, access, mobility, point, roads, routing, update, zones

router = APIRouter(tags=["teren"])
PAGE = Path(__file__).resolve().parent.parent / "static" / "teren.html"
OLD_PAGE = PAGE.with_name("teren_stary.html")
VEHICLES = mobility.CATEGORIES


class AreaRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    geometry_wkt: str = Field(..., min_length=10, max_length=20000, description="Wielokąt WKT w WGS84")
    years: int = Field(area.ARCHIVE_YEARS, ge=1, le=5)


@router.get("/teren")
def teren_page():
    return FileResponse(str(PAGE), headers={"Cache-Control": "no-cache"})


@router.get("/teren/stary")
def teren_old_page():
    """Poprzednia wersja strony (jedna kolumna), na wszelki wypadek."""
    return FileResponse(str(OLD_PAGE), headers={"Cache-Control": "no-cache"})


@router.get("/api/teren/pojazdy")
def teren_vehicles():
    return {k: {"label": v["label"], "note": v["note"], "vci1": v["vci1"], "vci50": v["vci50"]}
            for k, v in VEHICLES.items()}


_resumed = False


@router.get("/api/teren/obszary")
def teren_list():
    global _resumed
    if not _resumed:                             # po restarcie aplikacji: dokończ przerwane kafle
        _resumed = True
        try:
            area.resume_groups()
        except Exception:
            pass
    return area.list_areas()


@router.post("/api/teren/obszary")
def teren_create(req: AreaRequest, _auth=Depends(require_operator_key)):
    try:
        m = area.create(req.name, req.geometry_wkt)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if m.get("grupa") is True:                   # duży obszar: kafle liczone po kolei
        area.start_group(m["id"], req.years)
    else:
        area.start(m["id"], req.years)
    return m


def _area(area_id: str) -> dict:
    m = area.load(area_id)
    if m is None:
        raise HTTPException(status_code=404, detail="Nie ma takiego obszaru")
    return m


@router.get("/api/teren/obszary/{area_id}")
def teren_get(area_id: str):
    m = _area(area_id)
    p = os.path.join(area._dir(area_id), "warstwy", "warstwy.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            m["warstwy"] = json.load(fh)
    return m


@router.post("/api/teren/obszary/{area_id}/odswiez")
def teren_refresh(area_id: str, _auth=Depends(require_operator_key)):
    _area(area_id)
    if not area.start(area_id):
        raise HTTPException(status_code=409, detail="Obszar jest już liczony")
    return {"ok": True}


@router.delete("/api/teren/obszary/{area_id}")
def teren_delete(area_id: str, _auth=Depends(require_operator_key)):
    _area(area_id)
    if not area.delete(area_id):
        raise HTTPException(status_code=409, detail="Nie można usunąć obszaru w trakcie liczenia")
    return {"ok": True}


@router.get("/api/teren/obszary/{area_id}/warstwa/{name}.png")
def teren_layer(area_id: str, name: str):
    _area(area_id)
    if not name.replace("_", "").isalnum():
        raise HTTPException(status_code=400, detail="Zła nazwa warstwy")
    p = os.path.join(area._dir(area_id), "warstwy", f"{name}.png")
    if not os.path.exists(p):
        raise HTTPException(status_code=404, detail="Brak warstwy")
    return FileResponse(p, media_type="image/png")


@router.get("/api/teren/obszary/{area_id}/prognoza")
def teren_forecast(area_id: str, pojazd: str = "terenowy", dni: int = 10, przejazdy: Optional[int] = 1):
    _area(area_id)
    if pojazd not in VEHICLES:
        raise HTTPException(status_code=422, detail=f"Nieznany pojazd: {pojazd}")
    try:
        return area.forecast(area_id, pojazd, max(1, min(int(przejazdy or 1), 50)), days=max(1, min(int(dni), 16)))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Prognoza niedostępna: {str(e)[:200]}")


@router.get("/api/teren/obszary/{area_id}/mapy_dzienne")
def teren_daily(area_id: str, odswiez: bool = False):
    """Mapy GO/NO-GO na dziś i 10 kolejnych dni (liczone przy pierwszym żądaniu, ważne STALE_HOURS)."""
    m = _area(area_id)
    if m.get("status") != "done":
        raise HTTPException(status_code=409, detail="Obszar nie jest jeszcze policzony")
    try:
        return daily.get_or_build(area_id, force=odswiez)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Mapy dzienne niedostępne: {str(e)[:200]}")


@router.get("/api/teren/obszary/{area_id}/zakres_dat")
def teren_date_range(area_id: str):
    """Od pierwszej użytecznej sceny w archiwum obszaru do końca prognozy."""
    m = _area(area_id)
    if m.get("status") != "done":
        raise HTTPException(status_code=409, detail="Obszar nie jest jeszcze policzony")
    return daily.date_range(area_id)


@router.get("/api/teren/obszary/{area_id}/mapa_na_dzien")
def teren_chosen_day(area_id: str, dzien: str, odswiez: bool = False):
    """Mapa na wybrany dzień (przeszły albo do 15 dni naprzód). Dni z map na 10 dni są brane stamtąd."""
    m = _area(area_id)
    if m.get("status") != "done":
        raise HTTPException(status_code=409, detail="Obszar nie jest jeszcze policzony")
    try:
        t = date.fromisoformat(dzien)
    except ValueError:
        raise HTTPException(status_code=400, detail="Zła data")
    if not odswiez:
        try:
            od, meta, info = daily.locate(area_id, dzien)
            fresh = t < date.today() - timedelta(days=7) or \
                datetime.now() - datetime.fromisoformat(meta["generated_at"]) < timedelta(hours=daily.STALE_HOURS)
            if fresh:
                return {**{k: v for k, v in meta.items() if k != "days"}, "days": [info]}
        except FileNotFoundError:
            pass
    try:
        return daily.build_date(area_id, t)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Mapa na ten dzień niedostępna: {str(e)[:200]}")


@router.get("/api/teren/obszary/{area_id}/mapa_dzienna/{day}/{pojazd}.png")
def teren_daily_png(area_id: str, day: str, pojazd: str):
    _area(area_id)
    if pojazd not in VEHICLES:
        raise HTTPException(status_code=422, detail=f"Nieznany pojazd: {pojazd}")
    try:
        date.fromisoformat(day)
    except ValueError:
        raise HTTPException(status_code=400, detail="Zła data")
    try:
        return FileResponse(daily.png(area_id, day, pojazd), media_type="image/png")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Brak mapy na ten dzień")


class RouteRequest(BaseModel):
    start: list[float] = Field(..., min_length=2, max_length=2, description="[lat, lon]")
    cel: list[float] = Field(..., min_length=2, max_length=2, description="[lat, lon]")
    pojazd: str = "terenowy"
    dzien: Optional[str] = None
    pewnosc: Optional[float] = Field(None, ge=0.5, le=0.99, description="omijaj miejsca z szansą NO-GO > 1 - pewnosc")
    przejazdy: int = Field(1, ge=1, le=50, description="liczba pojazdów w kolumnie (przejazdów tym samym śladem)")
    szerokosc_m: Optional[float] = Field(None, ge=0, le=200, description="wymagana szerokość korytarza poza drogami")


@router.get("/api/teren/obszary/{area_id}/ryzyko/{day}/{pojazd}.png")
def teren_risk_png(area_id: str, day: str, pojazd: str):
    """Szansa NO-GO na piksel (zespół niepewności): zielony pewnie przejezdne, bordowy pewnie nieprzejezdne."""
    from trafficability import risk
    m = _area(area_id)
    if m.get("status") != "done":
        raise HTTPException(status_code=409, detail="Obszar nie jest jeszcze policzony")
    if pojazd not in VEHICLES:
        raise HTTPException(status_code=422, detail=f"Nieznany pojazd: {pojazd}")
    try:
        return FileResponse(risk.png(area_id, day, pojazd), media_type="image/png")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Brak mapy na dzień {day}")


@router.get("/api/teren/obszary/{area_id}/woda_gruntowa/{day}.png")
def teren_groundwater_png(area_id: str, day: str):
    """Głębokość płytkiego zwierciadła wody gruntowej z modelu (granat: woda na powierzchni, jasny: ok. 0,8 m)."""
    from trafficability import area, daily, groundwater
    m = _area(area_id)
    if m.get("status") != "done":
        raise HTTPException(status_code=409, detail="Obszar nie jest jeszcze policzony")
    try:
        od, _, info = daily.locate(area_id, day)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Brak mapy na dzień {day}")
    cls = groundwater.class_map(area_id)
    if cls is None or info.get("zwierciadlo_klasy") is None:
        raise HTTPException(status_code=404, detail="Model wody gruntowej jeszcze niepoliczony")
    name = f"woda_gruntowa_{day}"
    area.write_layers(area_id, {name: groundwater.depth_rgba(groundwater.class_depths_to_map(cls, info["zwierciadlo_klasy"]))},
                      out_dir=od)
    return FileResponse(os.path.join(od, f"{name}.png"), media_type="image/png")


@router.get("/api/teren/obszary/{area_id}/woda_radar/{day}.geojson")
def teren_radar_water(area_id: str, day: str):
    """Otwarta woda z ostatniej użytecznej sceny Sentinel-1 (do 12 dni przed dniem) poza wodą stałą: NO-GO."""
    from trafficability import flood
    m = _area(area_id)
    if m.get("status") != "done":
        raise HTTPException(status_code=409, detail="Obszar nie jest jeszcze policzony")
    try:
        date.fromisoformat(day)
    except ValueError:
        raise HTTPException(status_code=422, detail="Dzień w formacie RRRR-MM-DD")
    return flood.geojson(area_id, day)


_BAR_RUNNING: set = set()


@router.get("/api/teren/obszary/{area_id}/bariery.geojson")
def teren_barriers(area_id: str, pojazd: str = "gasienicowy_ciezki"):
    """Monitor barier wodnych: obiekty stale mokre z BEI (udział NO-GO) dziś, w prognozie i na tle historii scen.
    Historia (archiwum 2023-2026) liczy się w tle przy pierwszym wywołaniu."""
    import threading
    from trafficability import barriers
    m = _area(area_id)
    if m.get("status") != "done":
        raise HTTPException(status_code=409, detail="Obszar nie jest jeszcze policzony")
    if pojazd not in VEHICLES:
        raise HTTPException(status_code=422, detail=f"Nieznany pojazd: {pojazd}")
    p = os.path.join(barriers._dir(area_id), f"historia_{pojazd}.json")
    hist = None
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            h = json.load(fh)
        hist = h if h.get("tag") == barriers._tag(area_id) else None
    key = (area_id, pojazd)
    if hist is None and key not in _BAR_RUNNING:
        _BAR_RUNNING.add(key)

        def run():
            try:
                barriers.history(area_id, pojazd)
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning("historia barier: %s", e)
            finally:
                _BAR_RUNNING.discard(key)
        threading.Thread(target=run, daemon=True, name=f"bariery-{area_id}").start()
    g = barriers.geojson(area_id, pojazd, hist)
    g["historia_w_toku"] = key in _BAR_RUNNING
    return g


@router.get("/api/teren/obszary/{area_id}/przeprawy")
def teren_crossings(area_id: str):
    """Mosty i przepusty: droga schodzi się z ciekiem. Bród jest tylko na policzonej trasie."""
    _area(area_id)
    try:
        return roads.crossings_geojson(area_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Brak warstwy dróg dla tego obszaru")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Przeprawy niedostępne: {str(e)[:200]}")


@router.post("/api/teren/obszary/{area_id}/trasa")
def teren_route(area_id: str, req: RouteRequest):
    """Najszybsza trasa A->B dla pojazdu na dzień z suwaka + porównanie z trasą tylko po drogach utwardzonych."""
    m = _area(area_id)
    if m.get("status") != "done":
        raise HTTPException(status_code=409, detail="Obszar nie jest jeszcze policzony")
    if req.pojazd not in VEHICLES:
        raise HTTPException(status_code=422, detail=f"Nieznany pojazd: {req.pojazd}")
    lo, la, hi, ha = m["bbox_wgs"]
    for lat, lon in (req.start, req.cel):
        if not (la <= lat <= ha and lo <= lon <= hi):
            raise HTTPException(status_code=422, detail="Start i cel muszą leżeć w obszarze")
    try:
        return routing.plan(area_id, req.start, req.cel, req.pojazd, req.dzien, req.pewnosc, req.przejazdy, req.szerokosc_m)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Trasa niedostępna: {str(e)[:200]}")


@router.get("/api/teren/obszary/{area_id}/dojazd/{day}/{pojazd}.geojson")
def teren_access(area_id: str, day: str, pojazd: str, min_ha: float = access.MIN_HA):
    """Gdzie da się wjechać: płaty terenu poza drogami przejezdne tego dnia i osiągalne z dróg (czas dojazdu, wjazd)."""
    m = _area(area_id)
    if m.get("status") != "done":
        raise HTTPException(status_code=409, detail="Obszar nie jest jeszcze policzony")
    if pojazd not in VEHICLES:
        raise HTTPException(status_code=422, detail=f"Nieznany pojazd: {pojazd}")
    try:
        date.fromisoformat(day)
        return access.reachable(area_id, day, pojazd, max(0.1, min(float(min_ha), 50.0)))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Brak mapy na ten dzień")
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e)[:200])


@router.get("/api/teren/obszary/{area_id}/strefy_stale.geojson")
def teren_permanent_zones(area_id: str, pojazd: str | None = None):
    """Stałe przeszkody (las, woda stała, zabudowa, tory) jako wielokąty WGS84, NO-GO poza drogami. Z pojazdem: las
    tylko tam, gdzie roślinność go nie przepuszcza."""
    m = _area(area_id)
    if m.get("status") != "done":
        raise HTTPException(status_code=409, detail="Obszar nie jest jeszcze policzony")
    if pojazd is not None and pojazd not in VEHICLES:
        raise HTTPException(status_code=422, detail=f"Nieznany pojazd: {pojazd}")
    z = zones.permanent(area_id, fetch=False, category=pojazd)
    bdot_done = os.path.exists(os.path.join(area._dir(area_id), "bdot_powiaty.json"))
    if not z.get("przeszkody_osm") or not z.get("roslinnosc") or not z.get("lidar_sprawdzony") or not bdot_done:
        _fetch_obstacles_bg(area_id)             # zabudowa i tory z OSM: czytanie wyciągu wojewódzkiego trwa 1-3 min
        z["przeszkody_w_toku"] = True
    return z


_OBST_RUNNING: set = set()


def _fetch_obstacles_bg(area_id: str):
    import threading
    from trafficability import roads
    if area_id in _OBST_RUNNING:
        return
    _OBST_RUNNING.add(area_id)

    def run():
        try:
            try:                                     # drogi BDOT10k (ok. 20 MB na powiat): uzupełniają OSM
                if not os.path.exists(os.path.join(area._dir(area_id), "bdot_powiaty.json")):
                    roads.bdot_fetch(area_id)
                    roads.ensure(area_id)
                    from trafficability import forest_lines
                    forest_lines.reflag(area_id)
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning("BDOT10k: %s", e)
            roads.obstacles(area_id, fetch=True)
            from trafficability import vegetation
            vegetation.ensure(area_id)               # model Meta/WRI: ok. 1-2 min
            vegetation.ensure(area_id, lidar=True)   # LiDAR GUGiK: kilkanaście-kilkadziesiąt minut
        finally:
            _OBST_RUNNING.discard(area_id)
    threading.Thread(target=run, daemon=True, name=f"przeszkody-{area_id}").start()


_LINES_RUNNING: set = set()


@router.get("/api/teren/obszary/{area_id}/dukty_bdl.geojson")
def teren_forest_lines(area_id: str, wszystkie: bool = False):
    """Możliwe dukty: linie oddziałowe z Banku Danych o Lasach bez drogi w OSM (tylko grunty Lasów Państwowych).
    Pierwsze wywołanie pobiera dane w tle (kilkadziesiąt sekund)."""
    import threading
    from trafficability import forest_lines
    m = _area(area_id)
    if m.get("status") != "done":
        raise HTTPException(status_code=409, detail="Obszar nie jest jeszcze policzony")
    z = forest_lines.geojson(area_id, only_new=not wszystkie)
    if not z["pobrane"] and area_id not in _LINES_RUNNING:
        _LINES_RUNNING.add(area_id)

        def run():
            try:
                forest_lines.fetch(area_id)
            except Exception as e:                   # serwis BDL niedostępny: spróbujemy przy następnym wywołaniu
                import logging
                logging.getLogger(__name__).warning("BDL: %s", e)
            finally:
                _LINES_RUNNING.discard(area_id)
        threading.Thread(target=run, daemon=True, name=f"bdl-{area_id}").start()
    z["w_toku"] = area_id in _LINES_RUNNING
    return z


@router.get("/api/teren/obszary/{area_id}/strefy/{day}/{pojazd}.geojson")
def teren_zones(area_id: str, day: str, pojazd: str, min_ha: float = zones.MIN_HA):
    """Strefy NO-GO i CAUTION (oraz woda stała) jako wielokąty WGS84 dla dnia i pojazdu."""
    _area(area_id)
    if pojazd not in VEHICLES:
        raise HTTPException(status_code=422, detail=f"Nieznany pojazd: {pojazd}")
    try:
        date.fromisoformat(day)
    except ValueError:
        raise HTTPException(status_code=400, detail="Zła data")
    try:
        return zones.build(area_id, day, pojazd, max(0.1, min(float(min_ha), 50.0)))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Brak mapy na ten dzień")


@router.get("/api/teren/obszary/{area_id}/punkt")
def teren_point(area_id: str, lat: float, lon: float, dzien: str, pojazd: str = "terenowy", przejazdy: int = 1):
    """Dlaczego piksel ma taki status: gleba, nośność wobec wymaganej, mróz, śnieg, nachylenie."""
    m = _area(area_id)
    if m.get("status") != "done":
        raise HTTPException(status_code=409, detail="Obszar nie jest jeszcze policzony")
    if pojazd not in VEHICLES:
        raise HTTPException(status_code=422, detail=f"Nieznany pojazd: {pojazd}")
    try:
        return point.explain(area_id, dzien, pojazd, lat, lon, max(1, min(int(przejazdy), 50)))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Brak mapy na ten dzień")


# ------------------------------------------------------------------------------------------------ pomiary w terenie
@router.get("/api/teren/obszary/{area_id}/pomiary")
def teren_measurements(area_id: str):
    _area(area_id)
    return fieldwork.load(area_id)


@router.post("/api/teren/obszary/{area_id}/pomiary")
async def teren_measurement_add(area_id: str, dane: str = Form(..., description="JSON pomiaru"),
                                zdjecie: Optional[UploadFile] = File(None), _auth=Depends(require_operator_key)):
    _area(area_id)
    try:
        rec = json.loads(dane)
    except ValueError:
        raise HTTPException(status_code=422, detail="dane: niepoprawny JSON")
    photo, ext = None, None
    if zdjecie is not None and zdjecie.filename:
        photo = await zdjecie.read(fieldwork.PHOTO_MAX_B + 1)
        ext = os.path.splitext(zdjecie.filename)[1]
    try:
        return fieldwork.add(area_id, rec, photo, ext)
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.delete("/api/teren/obszary/{area_id}/pomiary/{pid}")
def teren_measurement_delete(area_id: str, pid: str, _auth=Depends(require_operator_key)):
    _area(area_id)
    if not fieldwork.delete(area_id, pid):
        raise HTTPException(status_code=404, detail="Nie ma takiego pomiaru")
    return {"ok": True}


@router.get("/api/teren/obszary/{area_id}/pomiary/{pid}/zdjecie")
def teren_measurement_photo(area_id: str, pid: str):
    _area(area_id)
    rec = next((r for r in fieldwork.load(area_id) if r["id"] == pid), None)
    if not rec or not rec.get("zdjecie"):
        raise HTTPException(status_code=404, detail="Brak zdjęcia")
    return FileResponse(os.path.join(area._dir(area_id), "pomiary_zdjecia", rec["zdjecie"]))


@router.get("/api/teren/obszary/{area_id}/pomiary.csv")
def teren_measurements_csv(area_id: str):
    _area(area_id)
    return PlainTextResponse(fieldwork.csv_rows(area_id), media_type="text/csv; charset=utf-8",
                             headers={"Content-Disposition": f'attachment; filename="pomiary_{area_id}.csv"'})


@router.get("/api/teren/obszary/{area_id}/kalibracja")
def teren_calibration(area_id: str):
    _area(area_id)
    return fieldwork.proposal(area_id)


class CalibrationRequest(BaseModel):
    mnoznik: Optional[float] = Field(None, ge=0.2, le=5.0, description="None = wyłącz kalibrację")


@router.post("/api/teren/obszary/{area_id}/kalibracja")
def teren_calibration_apply(area_id: str, req: CalibrationRequest, _auth=Depends(require_operator_key)):
    _area(area_id)
    try:
        return fieldwork.apply(area_id, req.mnoznik)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.post("/api/teren/obszary/{area_id}/pomiary/przelicz")
def teren_measurements_refresh(area_id: str, _auth=Depends(require_operator_key)):
    _area(area_id)
    return {"przeliczono": fieldwork.refresh_predictions(area_id)}


@router.post("/api/teren/obszary/{area_id}/aktualizuj")
def teren_update(area_id: str, _auth=Depends(require_operator_key)):
    """Nowe sceny + mapy na 10 dni + alerty, w tle (to samo co codzienne zadanie harmonogramu)."""
    m = _area(area_id)
    if m.get("status") != "done":
        raise HTTPException(status_code=409, detail="Obszar nie jest jeszcze policzony")
    if not update.start_one(area_id):
        raise HTTPException(status_code=409, detail="Obszar jest właśnie liczony")
    return {"ok": True}


@router.get("/api/teren/obszary/{area_id}/plan_pomiarow")
def teren_field_plan(area_id: str, n: int = 15, dzien: Optional[str] = None):
    """Gdzie mierzyć: punkty rozłożone od najsuchszych do najmokrzejszych miejsc mapy, przy drogach."""
    _area(area_id)
    try:
        return fieldplan.plan(area_id, max(5, min(int(n), 40)), dzien)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))


@router.get("/api/teren/obszary/{area_id}/plan_pomiarow.gpx")
def teren_field_plan_gpx(area_id: str, n: int = 15, dzien: Optional[str] = None):
    m = _area(area_id)
    try:
        p = fieldplan.plan(area_id, max(5, min(int(n), 40)), dzien)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return PlainTextResponse(fieldplan.gpx(p, m.get("name", area_id)), media_type="application/gpx+xml",
                             headers={"Content-Disposition": f'attachment; filename="plan_pomiarow_{area_id}.gpx"'})


SW_JS = Path(__file__).resolve().parent.parent / "static" / "teren-sw.js"


@router.get("/teren-sw.js")
def teren_service_worker():
    """Service worker strony Teren (działanie bez zasięgu); zakres "/" pozwala obsłużyć /teren i /api/teren."""
    return FileResponse(str(SW_JS), media_type="application/javascript",
                        headers={"Service-Worker-Allowed": "/", "Cache-Control": "no-cache"})
