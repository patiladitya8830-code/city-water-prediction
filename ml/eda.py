"""Generate exploratory data analysis charts and summary statistics."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ml.data_preprocessing import add_date_features, TARGET

sns.set_theme(style="whitegrid", palette="deep")

def run_eda(data_path="dataset/water_consumption.csv", output_dir="reports/eda"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path, parse_dates=["Date"])
    df = add_date_features(df)

    daily = df.groupby("Date", as_index=False)[TARGET].sum()
    plt.figure(figsize=(13, 5))
    plt.plot(daily["Date"], daily[TARGET], linewidth=1)
    plt.title("Daily City-Wide Water Consumption")
    plt.xlabel("Date"); plt.ylabel("Consumption (MLD)")
    plt.tight_layout(); plt.savefig(out/"daily_consumption.png", dpi=160); plt.close()

    monthly = df.groupby("Month")[TARGET].mean().reindex(range(1, 13))
    plt.figure(figsize=(10, 5))
    monthly.plot(kind="bar")
    plt.title("Average Consumption by Month (Area-Level)")
    plt.xlabel("Month"); plt.ylabel("Average Consumption (MLD)")
    plt.tight_layout(); plt.savefig(out/"monthly_consumption.png", dpi=160); plt.close()

    seasonal = df.groupby("Season")[TARGET].mean().reindex(
        ["Winter", "Summer", "Monsoon", "Post-Monsoon"])
    plt.figure(figsize=(9, 5))
    seasonal.plot(kind="bar")
    plt.title("Average Consumption by Season")
    plt.ylabel("Average Consumption (MLD)")
    plt.tight_layout(); plt.savefig(out/"seasonal_consumption.png", dpi=160); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.scatterplot(data=df.sample(min(3000, len(df)), random_state=42),
                    x="Temperature_C", y=TARGET, alpha=.35, ax=axes[0])
    axes[0].set_title("Temperature vs Water Consumption")
    sns.scatterplot(data=df.sample(min(3000, len(df)), random_state=42),
                    x="Rainfall_mm", y=TARGET, alpha=.35, ax=axes[1])
    axes[1].set_title("Rainfall vs Water Consumption")
    plt.tight_layout(); plt.savefig(out/"weather_relationships.png", dpi=160); plt.close()

    numeric = df.select_dtypes(include="number")
    plt.figure(figsize=(10, 7))
    sns.heatmap(numeric.corr(), cmap="coolwarm", center=0, annot=True, fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout(); plt.savefig(out/"correlation_heatmap.png", dpi=160); plt.close()

    # Detect potential outliers with the IQR rule. Do not automatically delete
    # target peaks: genuine high-demand days can be operationally important.
    outlier_rows = []
    for col in ["Population", "Temperature_C", "Rainfall_mm", "Humidity_pct", TARGET]:
        series = df[col].dropna()
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((series < lower) | (series > upper)).sum())
        outlier_rows.append({
            "Feature": col, "Q1": q1, "Q3": q3, "IQR": iqr,
            "Lower_Bound": lower, "Upper_Bound": upper,
            "Potential_Outlier_Count": count
        })
    pd.DataFrame(outlier_rows).to_csv(out/"outlier_detection_iqr.csv", index=False)

    summary = df.groupby("Season")[TARGET].agg(["mean", "median", "min", "max"])
    summary.to_csv(out/"seasonal_summary.csv")
    print(f"EDA charts and summary saved in {out}")
    return df

if __name__ == "__main__":
    run_eda()
