"""Generate a realistic synthetic daily city-water dataset.

The dataset is simulated for demonstration and is NOT official municipal data.
Target: Water_Consumption_MLD (million litres per day).
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
AREAS = {
    "Central": {"population": 180_000, "base_per_capita": 145, "urban_factor": 1.08},
    "North": {"population": 125_000, "base_per_capita": 132, "urban_factor": 1.00},
    "South": {"population": 155_000, "base_per_capita": 138, "urban_factor": 1.03},
    "East": {"population": 105_000, "base_per_capita": 128, "urban_factor": 0.98},
    "West": {"population": 140_000, "base_per_capita": 135, "urban_factor": 1.01},
}

def generate_dataset(start="2021-01-01", end="2025-12-31", output="dataset/water_consumption.csv"):
    rng = np.random.default_rng(SEED)
    dates = pd.date_range(start, end, freq="D")
    rows = []
    for area, info in AREAS.items():
        area_shift = rng.normal(0, 1.5)
        for date in dates:
            doy = date.dayofyear
            # Warm pre-monsoon months, cooler winter and monsoon rainfall.
            temperature = 27 + 7*np.sin(2*np.pi*(doy-105)/365) + area_shift + rng.normal(0, 2.2)
            temperature = float(np.clip(temperature, 13, 44))
            monsoon_strength = max(0, np.sin(2*np.pi*(doy-165)/365))
            rainfall = max(0, rng.gamma(1.3, 5.0) * (1 + 2.5*monsoon_strength) - 2.0)
            if rng.random() < 0.53:
                rainfall = 0.0
            humidity = float(np.clip(48 + 2.0*rainfall + 8*monsoon_strength + rng.normal(0, 8), 22, 99))
            population = info["population"] * (1 + 0.018*((date.year-2021) / 4))
            population = int(round(population))
            weekend_factor = 1.025 if date.dayofweek >= 5 else 1.0
            seasonal_factor = 1 + 0.035*np.cos(2*np.pi*(doy-20)/365)
            heat_effect = max(0, temperature-25) * 0.006
            rain_effect = min(rainfall, 35) * 0.0018
            per_capita_lpd = info["base_per_capita"] * (
                1 + heat_effect - rain_effect
            ) * weekend_factor * seasonal_factor
            # Population x litres/person/day -> million litres/day.
            consumption = population * per_capita_lpd / 1_000_000
            consumption *= info["urban_factor"]
            consumption += rng.normal(0, 1.8)
            # Occasional demand surges (events/maintenance recovery), kept plausible.
            if rng.random() < 0.008:
                consumption *= rng.uniform(1.06, 1.13)
            rows.append([date, area, population, round(temperature, 2),
                         round(rainfall, 2), round(humidity, 2),
                         round(max(consumption, 1), 3)])
    df = pd.DataFrame(rows, columns=[
        "Date", "City_Area", "Population", "Temperature_C",
        "Rainfall_mm", "Humidity_pct", "Water_Consumption_MLD"
    ])
    # Introduce a small number of missing predictor values to exercise imputation.
    for col, rate in [("Temperature_C", 0.003), ("Rainfall_mm", 0.003),
                      ("Humidity_pct", 0.003)]:
        mask = rng.random(len(df)) < rate
        df.loc[mask, col] = np.nan
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} rows to {out}")
    print("Synthetic demonstration data only; not official municipal records.")
    return df

if __name__ == "__main__":
    generate_dataset()
