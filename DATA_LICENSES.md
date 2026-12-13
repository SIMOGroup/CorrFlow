# Licenses and sources of data and weights

The code of this repository is licensed under the Apache License 2.0 (`LICENSE`). It installs NVIDIA Modulus 0.9.0
from PyPI unchanged; Modulus keeps its own license. The data used in the paper are not redistributed here, except
the small files listed below; each source keeps its own terms, and users obtain the data from the providers.

## What this repository contains

| Files | What they are | Terms |
|---|---|---|
| `results/`, `data/hours/`, `data/stats.json`, `runs/*/` | scores, evaluation hours, normalization and run configs computed by the authors | CC BY 4.0 |
| `data/basins_level5.csv` | HydroBASINS v1 basin IDs and areas of the 38 basins used | HydroSHEDS license; cite Lehner and Grill (2013) |
| `data/hii_stations.csv` | the codes of the HII stations used, with the share of valid hours in 2025 computed by the authors; no HII data or coordinates are redistributed | station codes as published by HII; the valid-hour shares CC BY 4.0 |
| Trained weights (GitHub release v2.0) | networks trained by the authors on ERA5 and ERA5-Land | Apache License 2.0, as the code |

## Sources

| Source | Product | Attribution and terms |
|---|---|---|
| ERA5, ERA5-Land | hourly total precipitation, Copernicus Climate Data Store | Generated using Copernicus Climate Change Service information; Copernicus license terms. Hersbach et al. (2020); Muñoz-Sabater et al. (2021) |
| IMERG | GPM IMERG V07 Final run (Earth Engine `NASA/GPM_L3/IMERG_V07`) | NASA GPM; cite Huffman et al. |
| GSMaP | GSMaP v8 operational, gauge-adjusted (Earth Engine `JAXA/GPM_L3/GSMaP/v8/operational`) | JAXA Global Rainfall Watch; JAXA's terms of use |
| CHIRPS | CHIRPS v2.0 daily (Earth Engine `UCSB-CHG/CHIRPS/DAILY`) | Climate Hazards Center, UC Santa Barbara; cite Funk et al. (2015) |
| HydroBASINS | version 1, level 5 (Earth Engine `WWF/HydroSHEDS/v1/Basins/hybas_5`) | HydroSHEDS license; cite Lehner and Grill (2013) |
| HII rain gauges | hourly rainfall, main and MOU networks, 2025 | Hydro-Informatics Institute (HII), Thailand, open government data (data.go.th/dataset/hii-rainfall); HII's terms of use |
| Map data | GSHHG 2.3.7, Natural Earth, ETOPO1 (figures only, not redistributed) | their own terms |

Source of the gauge data: Hydro-Informatics Institute (Public Organization), Thailand. The records and the station
metadata are not redistributed here; obtain them from HII under its terms (links in README, section 4).
