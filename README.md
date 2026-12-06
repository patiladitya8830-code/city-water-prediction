# City Water Usage Prediction System 💧

A machine-learning application that estimates daily water demand for a city area using historical demand, population, weather and calendar information. It includes data generation, preprocessing, EDA, model comparison, saved model artifacts and a Streamlit dashboard.

> **Dataset disclosure:** The included dataset is synthetic, generated for software and ML demonstration. It is not official municipal data and must not be used for operational water allocation or public-policy decisions.

## 1. Problem statement

Water utilities need to anticipate demand to support treatment, storage and distribution planning. This project demonstrates a regression workflow that predicts area-level daily water consumption in **MLD (million litres per day)**.

## 2. Technology

- Python, Pandas, NumPy
- Scikit-learn pipelines
- Matplotlib, Seaborn, Plotly
- Streamlit
- Joblib

## 3. Project structure

```text
city-water-prediction/
├── dataset/
│   └── water_consumption.csv
├── models/
│   ├── best_water_model.joblib
│   └── model_metadata.json
├── notebooks/
│   └── README.md
├── reports/
│   ├── eda/
│   ├── model_comparison.csv
│   ├── evaluation_report.txt
│   ├── test_predictions.csv
│   └── actual_vs_predicted.png
├── app.py
├── data_preprocessing.py
├── eda.py
├── generate_data.py
├── train_model.py
└── requirements.txt
```

## 4. Setup

Python 3.10 or newer is recommended.

### Windows PowerShell

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Run the pipeline

Run commands from the project root:

```bash
python generate_data.py
python eda.py
python train_model.py
streamlit run app.py
```

The data generator creates `dataset/water_consumption.csv`. EDA charts are written to `reports/eda/`. Training saves the selected fitted pipeline to `models/` and metrics/predictions to `reports/`.

## 6. Dataset dictionary

| Column | Meaning |
|---|---|
| Date | Daily observation date |
| City_Area | Simulated city area |
| Population | Estimated area population |
| Temperature_C | Daily temperature in °C |
| Rainfall_mm | Daily rainfall in mm |
| Humidity_pct | Relative humidity (%) |
| Water_Consumption_MLD | Area-level daily consumption (target) |

Five simulated areas are included. The target is constructed from population-scaled per-capita demand with seasonal, weather, weekend and random variation. A small number of weather values are intentionally missing so the imputation workflow can be demonstrated.

## 7. ML workflow and design choices

1. Remove exact duplicate records and rows missing target/date/area.
2. Derive year, month, day, weekday, day-of-year, weekend and season from Date.
3. Use a chronological 80/20 date split. No future date is placed in the training set.
4. Fit imputers, scaling and one-hot encoding inside each Scikit-learn Pipeline. They are learned from training data only.
5. Compare Linear Regression, Decision Tree, Random Forest and Gradient Boosting.
6. Select the model with lowest test RMSE (MAE as tie-breaker).
7. Save the entire fitted pipeline with Joblib, ensuring prediction uses the same transformations.

Outlier handling: EDA detects potential numeric outliers with the IQR rule and writes `reports/eda/outlier_detection_iqr.csv`. Extreme target values are not automatically deleted because high-demand days may be genuine and operationally important. Real peaks may represent genuine demand events. The synthetic generator also bounds weather variables to plausible demonstration ranges.

## 8. Evaluation metrics

- **MAE:** Average absolute prediction error, in MLD.
- **MSE:** Average squared error, in MLD².
- **RMSE:** Square root of MSE, in MLD; penalizes larger errors more.
- **R²:** Relative goodness-of-fit measure; it can be negative on a test set.

Use `reports/model_comparison.csv` and `reports/evaluation_report.txt` for actual run-specific results. No performance value is promised in advance.

## 9. Streamlit pages

- **Dashboard:** dataset coverage and consumption summaries.
- **Prediction:** area, population, weather and date input form.
- **Analytics:** daily/monthly trends, seasonal patterns, weather relationship and held-out predictions.
- **Model Performance:** model metrics, selected model and actual-vs-predicted chart.

The dashboard is a decision-support prototype. Predictions should be reviewed against real meter data and domain expertise before any operational use.

## 10. Common issues

- `Model artifacts not found`: run `python train_model.py` after generating the dataset.
- `Dataset not found`: run `python generate_data.py`.
- Package/import errors: ensure the virtual environment is activated and dependencies are installed.
- If you regenerate the dataset, rerun EDA and training before opening the dashboard.

## 11. Deployment

### Streamlit Community Cloud
1. Push the project to a GitHub repository.
2. Ensure `app.py`, `requirements.txt`, `dataset/`, `models/` and `reports/` are committed.
3. Create a Streamlit Community Cloud app and select `app.py` as the entry point.
4. Deploy. The app loads the committed model and data artifacts.

For a production deployment, use a managed hosting platform, pin dependency versions, add monitoring, protect the prediction endpoint, and retrain with validated real utility data. Do not commit sensitive customer-level meter data.

## 12. Limitations and future improvements

- Synthetic data cannot establish real-world forecast accuracy.
- The current model is a tabular regression baseline, not a specialized multi-step time-series model.
- Add actual meter aggregates, holidays, tariffs, industrial demand, leakage/pressure indicators and reservoir levels where legally available.
- Evaluate with rolling-origin backtesting and compare against seasonal-naive baselines.
- Add prediction intervals, model drift monitoring, scheduled retraining and role-based access control.

## 13. Responsible use

The model is an educational prototype. Synthetic-data metrics measure only how well models recover patterns in the simulator. Before public deployment, validate data quality, fairness across areas, forecast uncertainty, and operational safety with water engineers and utility authorities.
