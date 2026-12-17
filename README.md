# CropIntel

### Cloud-Based Satellite Farm Monitoring Platform

**An AfriScan geospatial software project**

CropIntel turns satellite, weather and soil data into a simple dashboard for each farm. AfriScan Field is
the Android app that field officers use to map a farm and register it. Together they take a farm from a
GPS walk around its boundary to a dashboard the farmer can read on a phone.

**Developer** - Philip Atta Afriyie  
**Organisation** - AfriScan  
**Website** - https://afriscangeo.com  
**Status** - In active development

---

## How it works

1. **Map the farm.** A field officer walks the farm boundary with AfriScan Field. The app records the
   boundary with the phone's GPS, the crop, the planting date and the service the client chose.
2. **Register the farm.** The app sends the farm to the AfriScan Field service. The service checks the
   boundary and adds the farm to the registry once the contract is activated.
3. **Collect the data.** Apache Airflow runs CropIntel on a schedule. Each farm is processed every
   14 days from its contract start date. Satellite and climate data are extracted per farm in Google
   Earth Engine.
4. **Analyse.** CropIntel calculates crop condition, water, nutrition, rain, soil and pest indicators,
   and the EUDR deforestation check for tree crops.
5. **Deliver.** Each farm gets a map-based dashboard, sent by email and WhatsApp. A team page shows
   every farm in one place.

<p align="center">
  <img src="docs/field-app/new-farm.png" alt="AfriScan Field app, farm details screen" width="300">
</p>

---

## Services

| Service | What the client gets |
|---|---|
| Crop monitoring | A farm dashboard every 14 days from the contract start |
| EUDR check only | A monthly EUDR deforestation check for cocoa, coffee, rubber or oil palm plots |
| Crop monitoring and EUDR check | The farm dashboard with the monthly EUDR page added |

---

## The dashboard

The screenshots below are real CropIntel output for the Shashe Irrigation Scheme test pivot in
Matabeleland South, Zimbabwe, from 16 December 2026.

### Overview

One screen with the state of the farm and what to do next.

![CropIntel overview](docs/dashboard/overview.png)

### Crop monitoring

A crop health map with numbered places to check, the area in each class, crop health over time, the
radar check and, for maize, the fall armyworm stages that are possible now.

![CropIntel crop monitoring](docs/dashboard/crop-monitoring.png)

### Weather and rain

The 7-day rainfall forecast from two weather models, recent observed rainfall, heat stress and
planning advice.

![CropIntel weather and rain](docs/dashboard/weather-and-rain.png)

### Water and irrigation

Water in the leaves, rain, soil moisture and the last watering on record.

![CropIntel water and irrigation](docs/dashboard/water-and-irrigation.png)

The dashboard also has a **Soil** page with soil moisture compared with the 1991 to 2020 normal and
soil pH, a **Nutrition** page based on leaf colour, and, for tree crop plots, an **EUDR check** page.

---

## Features

- **Crop health** from Sentinel-2, with Sentinel-1 radar to follow the crop through cloud.
- **Rain** observed and forecast, with two forecast models compared.
- **Soil moisture** from ERA5-Land, compared with the 1991 to 2020 normal for the same time of year.
- **Soil pH and type** from iSDAsoil.
- **Fall armyworm timing** for maize, from daily temperatures and published development thresholds.
- **EUDR deforestation check** for cocoa, coffee, rubber and oil palm plots, with FAO Open Foris Whisp,
  a map of forest in 2020 and loss since, forest loss by year and files for buyers.
- **Field checks.** Every map points to places to visit, with directions from the phone.
- **Delivery** by email and WhatsApp, with a team page for the field team.

Satellite results are a guide for where to look. Field checks confirm them.

---

## Technology

| Component | Technology |
|---|---|
| Language | Python |
| Satellite data | Sentinel-1 SAR, Sentinel-2 MSI |
| Satellite processing | Google Earth Engine |
| Climate and soil | ERA5-Land, iSDAsoil |
| Rainfall | Satellite rainfall records, GFS and ECMWF forecasts |
| EUDR screening | FAO Open Foris Whisp, JRC Global Forest Cover 2020, Hansen Global Forest Change |
| Workflow | Apache Airflow |
| Deployment | Docker Compose and PostgreSQL on a cloud Linux server |
| Field service | FastAPI |
| Field app | Android |
| Dashboard | HTML and JavaScript with Leaflet maps |

---

## Selected source files

This repository contains selected scripts from CropIntel. They are not a complete application. The
full system depends on further modules, configuration, credentials and data that are kept private.

| File | Purpose |
|---|---|
| `src/extract_data.py` | Satellite data extraction per farm |
| `src/gap_fill_ndvi.py` | Crop health time series and missing observations |
| `src/gee_helpers.py` | Google Earth Engine helpers |
| `src/farm_loader.py` | Farm registry and boundary loading, services and the 14-day schedule |
| `src/transform_data.py` | Processing of extracted data and crop water profiles |
| `src/validate_outputs.py` | Checks of the processing outputs |
| `src/dashboard_maps.py` | Map rendering for the reports |
| `dags/cropintel_monitoring_dag.py` | Airflow monitoring pipeline |

---

## Repository structure

```text
CropIntel_Cloud-Based_Satellite_Farm_Monitoring_Platform/
├── README.md
├── LICENSE
├── dags/
│   └── cropintel_monitoring_dag.py
├── src/
│   ├── extract_data.py
│   ├── gap_fill_ndvi.py
│   ├── gee_helpers.py
│   ├── farm_loader.py
│   ├── transform_data.py
│   ├── validate_outputs.py
│   └── dashboard_maps.py
└── docs/
    ├── dashboard/
    │   ├── overview.png
    │   ├── crop-monitoring.png
    │   ├── weather-and-rain.png
    │   └── water-and-irrigation.png
    └── field-app/
        └── new-farm.png
```

---

## Limitations

- Optical imagery is not available under cloud. Radar fills part of the gap.
- Satellite indices cannot by themselves diagnose pests, disease or nutrient deficiency.
- Leaf water is not soil moisture. Soil moisture comes from ERA5-Land at about 10 km and describes the
  area around the farm.
- The fall armyworm panel shows timing only. It does not show whether armyworm is in the field.
- The EUDR check is risk screening. It is not proof of EUDR compliance.
- Results need field checks and local validation.

---

## Licence

See [LICENSE](LICENSE).

---

## Contact

**Philip Atta Afriyie** · AfriScan · https://afriscangeo.com · afriyie@afriscangeo.com

---

## Disclaimer

CropIntel provides satellite-derived monitoring information for field assessment. The dashboards are
screening tools and do not provide definitive diagnoses of crop diseases, nutrient deficiencies or
irrigation needs. Confirm management decisions with field observations.
