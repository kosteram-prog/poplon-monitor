"""Silnik przejezdności terenu (z FieldGo, EU Agri-Hackathon 2026), wspólny dla maszyn rolniczych i cięższych pojazdów.

Moduły:
  params      wszystkie progi i współczynniki (Param: wartość, jednostka, pochodzenie, źródło)
  hydraulics  Saxton & Rawls 2006: pojemność polowa (10 kPa), punkt więdnięcia, nasycenie
  bucket      dzienny bilans wodny warstwy 0-30 cm dla wielu punktów naraz (piksele, działki)
  status      GO / CAUTION / NO-GO z progów RWC_eff wg klasy nacisku na oś (L1-L5), deszcz, mróz, przejazdy
  compaction  naprężenie pod kołem albo gąsienicą vs wytrzymałość gleby (styl Terranimo)
  assess      ocena dzień po dniu dla pojazdu (maszyna, koła, gąsienice)
  sources     gleba z SoilGrids i pogoda z Open-Meteo przez moduły poplon-monitor (soil_water, weather)

Status wyników: niekalibrowane. Progi pochodzą z literatury i decyzji FieldGo; kalibracja w terenie
(penetrometr, TDR, próby przejazdu) jest w planie modułu.
"""
