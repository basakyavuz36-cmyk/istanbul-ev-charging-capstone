# Capacitated Facility Location for Renewable Energy Charging Stations with Sustainability Considerations

Capstone project (INE4992), Industrial Engineering, Bahçeşehir University, 2026.
Team: Başak Yavuz, İclal Tetik. Advisor: Assist. Prof. Zühal Özcan Yavuz.

The project selects locations for new public EV charging stations in Istanbul. It uses
deterministic covering models (SCP, MCLP, CMCLP), a two-stage stochastic CMCLP for 2028
demand, a discrete-event simulation of charging operations, and a CO2 / solar assessment.

## Repository structure

| Folder | Content |
|---|---|
| `1_deterministik/` | SCP, MCLP and CMCLP notebook and result table |
| `2_stokastik_optimizasyon/` | Stochastic model results, selected sites (`secilen_istasyonlar_v8_*.csv`), out-of-sample results |
| `3_simulasyon/` | Simulation results, sensitivity runs, figure, results notebook |
| `4_surdurulebilirlik/` | CO2 savings (`co2_v8.csv`) and solar share (`gunes_v8.csv`) |
| `5_harita/` | Static map and interactive map (`harita_v8.html`, open in a browser) |
| `6_parametreler/` | Parameter table with sources and the EPDK monthly reports used |
| `7_kod/` | Python code of all models and the simulation |
| `8_veri/` | Input data (station registry, sockets, candidate POIs, monthly traffic, EPDK profiles) |

File and variable names are in Turkish (e.g. *deterministik* = deterministic,
*stokastik* = stochastic, *simulasyon* = simulation, *harita* = map, *veri* = data,
*secilen istasyonlar* = selected stations).

## Requirements

Python 3.10 or later:

```
pip install -r requirements.txt
```

About 8 GB of memory is recommended. Run the stochastic models one at a time.

## Quick view of the results

Open `3_simulasyon/ev_sarj_istasyonu_v8_sonuclar.ipynb` and run all cells. It reproduces
the result tables of the report in a few seconds from the CSV files in this repository.

## Full reproduction (about 4-5 hours)

1. Put the files of `7_kod/` and `8_veri/` into one working folder.
2. Download the raw hourly traffic file for January 2025 (`traffic_density_202501.csv`, about
   140 MB) from the IBB Open Data Portal (https://data.ibb.gov.tr) into the same folder.
   It is not included here because of its size.
3. Deterministic models: run `1_deterministik/ev_sarj_istasyonu_v4_eta033.ipynb`
   (Restart & Run All, about 15 minutes).
4. Stochastic models (one after another, not in parallel):
   ```
   python v8_opt.py DC 200 DC200 0
   python v8_opt.py medyan 200 AC200 0
   python v8_opt.py medyan 50 AC50 0
   ```
   (`medyan` = median AC station, 88 kW; `DC` = 284 kW.)
5. Simulation:
   ```
   TAGS=DC200 SUF=_dc python run_v8_sim.py
   TAGS=AC200 SUF=_ac200 MEVCUT=0 python run_v8_sim.py
   TAGS=AC50 SUF=_ac50 MEVCUT=0 DUY=0 python run_v8_sim.py
   ```
   On Windows: `set TAGS=DC200 & set SUF=_dc & python run_v8_sim.py`
6. Summary tables, CO2 and solar results: `python ozet.py`
7. Map: `python harita.py`

Random seeds: 42 (scenario sample), 2024 (out-of-sample scenarios), 100-119 (simulation runs).

## Data sources

- IBB Open Data Portal: hourly traffic density, January 2025
- EPDK: charging station and socket registry; monthly charging statistics 2026
- OpenStreetMap (Overpass API): candidate sites (fuel stations, car parks, hospitals, malls, universities)

All data are public and aggregated; no personal data are used.
