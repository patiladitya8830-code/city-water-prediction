"""Train, compare, evaluate and save regression pipelines using a chronological split."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from ml.data_preprocessing import TARGET, prepare_features, build_preprocessor

RANDOM_STATE = 42

def train_and_evaluate(data_path="dataset/water_consumption.csv",
                       model_dir="models", report_dir="reports"):
    model_path = Path(model_dir); report_path = Path(report_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    report_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, parse_dates=["Date"])
    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET, "Date", "City_Area"])
    df = df.sort_values("Date").reset_index(drop=True)
    if len(df) < 100:
        raise ValueError("Dataset is too small for a reliable chronological evaluation.")

    # Global date cutoff: all rows on earlier dates train; later dates test.
    unique_dates = np.sort(df["Date"].unique())
    cutoff_index = max(1, int(len(unique_dates) * 0.80))
    cutoff_date = pd.Timestamp(unique_dates[cutoff_index])
    train_df = df[df["Date"] < cutoff_date].copy()
    test_df = df[df["Date"] >= cutoff_date].copy()
    if train_df.empty or test_df.empty:
        raise ValueError("Could not create a valid time-based train/test split.")

    X_train = prepare_features(train_df)
    X_test = prepare_features(test_df)
    y_train, y_test = train_df[TARGET], test_df[TARGET]

    algorithms = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, min_samples_leaf=8,
                                                random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=220, min_samples_leaf=3,
                                               max_features=0.9, n_jobs=-1,
                                               random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=180,
                                                       learning_rate=0.05,
                                                       max_depth=2,
                                                       loss="huber",
                                                       random_state=RANDOM_STATE)
    }
    results, fitted = [], {}
    for name, estimator in algorithms.items():
        pipeline = Pipeline([("preprocessor", build_preprocessor()),
                             ("regressor", estimator)])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        mse = mean_squared_error(y_test, predictions)
        results.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, predictions),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R2": r2_score(y_test, predictions)
        })
        fitted[name] = pipeline

    metrics = pd.DataFrame(results).sort_values(["RMSE", "MAE"]).reset_index(drop=True)
    best_name = metrics.iloc[0]["Model"]
    best_model = fitted[best_name]
    metrics.to_csv(report_path/"model_comparison.csv", index=False)
    joblib.dump(best_model, model_path/"best_water_model.joblib")

    metadata = {
        "best_model": best_name,
        "target": TARGET,
        "scikit_learn_version": sklearn.__version__,
        "unit": "MLD (million litres per day)",
        "train_start": str(train_df["Date"].min().date()),
        "train_end": str(train_df["Date"].max().date()),
        "test_start": str(test_df["Date"].min().date()),
        "test_end": str(test_df["Date"].max().date()),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "feature_columns": list(X_train.columns),
        "synthetic_data": True
    }
    with open(model_path/"model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    best_predictions = best_model.predict(X_test)
    prediction_report = test_df[["Date", "City_Area", TARGET]].copy()
    prediction_report["Predicted_Consumption_MLD"] = best_predictions
    prediction_report.to_csv(report_path/"test_predictions.csv", index=False)

    plt.figure(figsize=(12, 5))
    plt.scatter(y_test, best_predictions, alpha=.35)
    lower = min(float(y_test.min()), float(best_predictions.min()))
    upper = max(float(y_test.max()), float(best_predictions.max()))
    plt.plot([lower, upper], [lower, upper], linestyle="--")
    plt.xlabel("Actual consumption (MLD)")
    plt.ylabel("Predicted consumption (MLD)")
    plt.title(f"Actual vs Predicted — {best_name}")
    plt.tight_layout()
    plt.savefig(report_path/"actual_vs_predicted.png", dpi=160)
    plt.close()

    with open(report_path/"evaluation_report.txt", "w", encoding="utf-8") as f:
        f.write("CITY WATER USAGE PREDICTION — MODEL EVALUATION\n")
        f.write("Dataset: synthetic demonstration data; not official municipal records.\n")
        f.write(f"Chronological cutoff: {cutoff_date.date()}\n")
        f.write(f"Training rows: {len(train_df):,}; testing rows: {len(test_df):,}\n\n")
        f.write(metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        f.write(f"\n\nSelected model: {best_name}\n")
        f.write("Selection rule: lowest chronological test RMSE; MAE is used as a secondary sort key.\n")
    print(metrics.to_string(index=False))
    print(f"\nBest model: {best_name}")
    print(f"Saved model and reports to {model_path} and {report_path}")
    return metrics, metadata

if __name__ == "__main__":
    train_and_evaluate()
