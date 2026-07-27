# Urban Heat Intelligence System

Predicting urban land surface temperature from satellite and weather data, visualized in an interactive Power BI dashboard.

<p align="center">
  <img src="assets/dashboard1_overview.png" alt="Urban Heat Overview Dashboard" width="90%">
</p>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?logo=scikitlearn&logoColor=white)
![Power BI](https://img.shields.io/badge/Power%20BI-F2C811?logo=powerbi&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Project Overview

Urban areas run significantly hotter than their surroundings due to concrete, asphalt, and dense infrastructure — a phenomenon known as the Urban Heat Island (UHI) effect. It drives up cooling costs, worsens air quality, and increases heat-related health risks as cities grow.

This project combines NASA MODIS satellite data with Open-Meteo weather data (2023–2025) to model land surface temperature, identify its key drivers, and present the findings through a three-page Power BI dashboard built for non-technical stakeholders.

## Tech Stack

| Layer | Tools |
|---|---|
| Data Sources | NASA MODIS, Open-Meteo API |
| Processing | Python, Pandas, NumPy |
| Modeling | Scikit-Learn (Linear Regression, Random Forest, Gradient Boosting) |
| Visualization | Power BI, Matplotlib |
| Version Control | Git, GitHub |

## Workflow

```mermaid
flowchart LR
    A[Data Collection] --> B[Cleaning]
    B --> C[EDA]
    C --> D[Feature Engineering]
    D --> E[Model Training]
    E --> F[Evaluation]
    F --> G[Dashboard]
```

## Dataset Summary

| Attribute | Details |
|---|---|
| Time Period | 2023 – 2025 |
| Observations | 127 |
| Target Variable | Land Surface Temperature (LST) |
| Average LST | 30.28°C (Max: 37.31°C) |
| Average NDVI | 0.39 |
| Key Features | Previous Mean Temperature, Cloud Cover, Rolling Mean, NDVI, Humidity, Wind Speed |

## Dashboard Preview

**Environmental Drivers** — air temperature, humidity, rainfall, wind, and cloud cover vs. land surface temperature.

<p align="center">
  <img src="assets/dashboard2_environmental.png" alt="Environmental Drivers Dashboard" width="90%">
</p>

**Machine Learning** — model performance, predicted vs. actual temperature, and feature importance.

<p align="center">
  <img src="assets/dashboard3_ml.png" alt="Machine Learning Dashboard" width="90%">
</p>

## Machine Learning Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **Linear Regression** ✅ | **1.87** | **2.80** | -1.36 |

- **MAE** — average absolute prediction error, in °C.
- **RMSE** — similar to MAE but penalizes larger errors more heavily.
- **R²** — variance explained relative to a mean baseline; negative means the model currently underperforms that baseline.

Linear Regression was selected for having the lowest error among the models tested. The negative R² is a known limitation, driven by a small sample size and a feature set that doesn't yet capture all LST variance — flagged below as the top priority for improvement.

## Key Insights

- Previous-day mean temperature is by far the strongest predictor of LST
- Cloud cover is the second most influential feature
- NDVI shows a moderate effect — greener areas run cooler
- Spring records the highest average LST (33.9°C); summer the lowest (27.7°C)

## Repository Structure

```
Urban-Heat-Intelligence-System/
├── data/               # raw and processed datasets
├── notebooks/          # data collection, cleaning, EDA, modeling
├── src/                # pipeline and training scripts
├── dashboard/           # Power BI file
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/Urban-Heat-Intelligence-System.git
cd Urban-Heat-Intelligence-System
pip install -r requirements.txt
jupyter notebook notebooks/01_data_collection.ipynb
```

Open `dashboard/UHIS_Dashboard.pbix` in Power BI Desktop to view the dashboards.

## Future Improvements

- Add land-use and elevation data to address the negative R²
- Benchmark Random Forest and Gradient Boosting with full metrics
- Expand the dataset beyond 127 observations for better generalization

## Author

**Tushar Patange**
[LinkedIn](https://linkedin.com/in/YOUR_LINKEDIN) · [GitHub](https://github.com/YOUR_GITHUB_USERNAME) · [Email](mailto:YOUR_EMAIL@example.com)

## License

MIT — see [LICENSE](LICENSE).
