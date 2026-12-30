# Poplon Monitor – mapa projektu

Aplikacja FastAPI + SQLite + jedna strona HTML. Weryfikuje poplony z satelity (Sentinel-2, Sentinel-1), a do tego ma moduł wodny, strefy plonu i moduł przejezdności terenu. Rozmowa, komentarze i interfejs po polsku.

Stan mapy: 30.12.2026. Po dodaniu lub usunięciu modułu popraw ten plik.

## Czego nie czytać

- `_kopia*` (ponad 30 katalogów i pliki `_kopia_*.py`, `static/_kopia_*.html`): stare kopie. Zawierają te same funkcje co aktualny kod, więc wykluczaj je z każdego wyszukiwania: `rg -g '!_kopia*' -g '!static/_kopia*' wzorzec`.
- `static/index.html` (9400 linii, ok. 650 KB) i `static/teren.html` (1450 linii): nigdy w całości. Najpierw `rg -n`, potem fragment.
- `teren_obszary/` (6,6 GB rastrów), `uploads/`, `monitoring.db*`, `.fuse_hidden*`, `__pycache__/`: dane, nie kod.
- `.env`: klucze. Nie wypisuj wartości.
- `static/teren_stary.html`: poprzednia wersja strony terenu.

## Uruchamianie i testy

Uruchamiaj z tego katalogu, bo ścieżki (`monitoring.db`, `static/`, `uploads/`) są względne.

```
uvicorn app:app --reload          # http://127.0.0.1:8000, teren: /teren
python uruchom_https.py           # HTTPS w sieci lokalnej (GPS w telefonie)
pip install -r requirements-dev.txt
pytest -n 4                       # całość
pytest tests/test_<moduł>.py      # tylko zmieniany moduł
pytest -n 4 tests/test_trafficability_*.py
```

Klucze w `.env`: `CDSE_CLIENT_ID`, `CDSE_CLIENT_SECRET` (Copernicus), `EARTHDATA_TOKEN`. Opcjonalne: `OPERATOR_API_KEY`, `ANTHROPIC_API_KEY`, `SMSAPI_TOKEN`, `SMTP_*`, `TWILIO_*`, `TERRAIN_DIR`.

## Moduły

### Wspólne

| Plik | Rola |
|---|---|
| `app.py` | start, routery, `/api/check`, `/api/check_multi`, wsad, monitoring, InSAR, PDF |
| `db.py` | cały dostęp do SQLite i schemat (`init_db`) |
| `core.py` | geometria działki z ULDK, token CDSE, seria NDVI, werdykt, `categorize_verdict` |
| `sh_utils.py` | Statistical API: cache, limity zapytań i PU |
| `weather.py` | Open-Meteo: pogoda, prognoza, GDD, przymrozki, cache |
| `auth.py` | `require_operator_key` (nagłówek `X-Operator-Key`); bez zmiennej w `.env` przepuszcza wszystko |
| `scheduler.py` | poplony i pola wodne co 48 h, teren 5:50, sugestie dla rolników 6:40 |
| `notifier.py` | e-mail do operatora, SMS |
| `raster_smooth.py` | wygładzanie map 10 m do podglądu i plików dla maszyn |

### Poplony

| Plik | Rola |
|---|---|
| `analytics.py` | wskaźniki S2, Confidence Score, biomasa, zdarzenia, fazy sezonu |
| `sentinel1.py` | VV/VH, RVI, wykrywanie orki, fuzja z NDVI |
| `insar.py` | koherencja, zlecana ręcznie; nie zmienia wyniku |
| `terrain.py` | nachylenie działki; tylko informacja (to nie moduł przejezdności) |
| `calibration.py`, `biomass_calibration.py` | progi NDVI i wagi; model biomasy z próbek |
| `photo_handler.py` | zdjęcia od rolników, analiza przez Claude API |
| `report_pdf.py` | PDF z gotowego wyniku `check_multi`, bez nowych zapytań |

### Moduł wodny (`/api/water`)

| Plik | Rola |
|---|---|
| `irrigation_log.py` | wszystkie endpointy modułu: pola, nawodnienia, plany, triage |
| `water_stress.py` | silnik anomalii |
| `water_balance.py` | bilans FAO-56 |
| `soil_water.py` | pojemność wodna i zasolenie gleby |
| `optram.py`, `thermal.py` | wilgotność z S2; temperatura łanu z Landsata |
| `water_overview.py` | „Pełny obraz pola”, łączy powyższe źródła |
| `water_replay.py` | uzupełnianie historii, powtórka sezonu |
| `water_geometry.py` | działki, import i obrysy pól, także spoza Polski |
| `irrigation_detect.py`, `salinity_scan.py` | czy widać nawodnienie; plamy zasolenia z wielolecia |
| `farmer_panel.py` + `static/farmer.html` | panel rolnika `/f/{token}` i SMS |

### Strefy plonu (`/api/yield`)

| Plik | Rola |
|---|---|
| `yield_mvi.py`, `yield_api.py` | mapa jednego roku |
| `yield_multi.py`, `yield_multi_api.py` | wielolecie, dawki, pas brzegowy, pliki dla maszyn |
| `yield_report.py` | PDF analizy wieloletniej |

### Przejezdność terenu (`trafficability/`, `/api/teren`, `static/teren.html`)

| Plik | Rola |
|---|---|
| `params.py` | wszystkie progi i współczynniki ze źródłem; bez logiki |
| `api.py`, `area.py`, `update.py` | endpointy; obszary i ich liczenie; codzienna aktualizacja |
| `s1_archive.py`, `orbits.py` | archiwum Sentinel-1, wilgotność; druga orbita |
| `bucket.py`, `groundwater.py`, `hydraulics.py` | bilans 0–30 cm; woda gruntowa; hydraulika gleby |
| `daily.py`, `point.py`, `zones.py`, `risk.py` | mapy dnia; opis piksela; strefy; niepewność |
| `mobility.py`, `status.py`, `compaction.py`, `assess.py` | pojazdy terenowe (RCI/VCI); maszyny rolnicze; naprężenia; ocena punktu |
| `flood.py`, `barriers.py`, `frost.py` | zalew z radaru i stanu rzeki; bariery wodne; mróz i śnieg |
| `roads.py`, `routing.py`, `access.py` | drogi, cieki, wały; trasy; dostępność z dróg |
| `dem.py`, `soilgrid.py`, `soilmap_pl.py`, `sources.py` | rzeźba i HAND; gleby; dane wejściowe |
| `vegetation.py`, `forest_lines.py` | drzewostan; linie oddziałowe BDL |
| `fieldwork.py`, `fieldplan.py`, `validation.py` | pomiary; plan pomiarów; walidacja |

Kolejność liczenia: `area` (archiwum, statyka) → `daily` (radar + bilans + woda gruntowa) → `mobility` → `flood` / `frost` / `vegetation` → `zones`, `routing`, `risk`.

## `static/index.html`: gdzie co jest

Numery linii się przesuwają, więc szukaj po znaczniku.

| Szukaj | Co tam jest |
|---|---|
| `viewSingle`, `viewBatch`, `viewMonitor`, `viewWater`, `viewYield` | HTML zakładek |
| `PANEL ANALIZY DZIAŁKI` | karta wyniku poplonu |
| `ZAKLADKA MODUL WODNY` (bez polskich znaków), `Pełny obraz pola` | JS modułu wodnego |
| `STREFY PLONU (MVI)`, `Strefy z wielolecia` | JS stref plonu |
| `SYSTEM TŁUMACZEŃ i18n` | słowniki `pl` i `en`; nowy tekst dodaj w obu |

## Zasady, których kod nie pokazuje wprost

- Progi oceny poplonu: tylko `analytics.SCORE_THRESHOLDS`. Progi przejezdności: tylko `trafficability/params.py`. Nie wpisuj tych liczb drugi raz.
- O statusie poplonu decyduje Confidence Score. Samo NDVI go nie nadpisuje, a rozbieżność trafia do operatora.
- Teren, warunki wzrostu i InSAR są informacyjne i nie zmieniają wyniku.
- Alert wodny idzie najpierw do doradcy. Rolnik dostaje dopiero potwierdzony.
- Zapytania do Copernicus kosztują PU (limit konta), więc korzystaj z `sh_utils` i cache.
- W analizach pól i strefach plonu zawsze wycinaj z obrysu budynki, drzewa i drogi.
- Zmiana w przejezdności wchodzi tylko przy zysku poza przedziałem ufności na obszarze nieużytym do strojenia. Wyniki, także odrzucone, są w `claude/dziennik-eksperymentow.md` w projekcie na claude.ai. Sprawdź go przed nowym pomysłem.