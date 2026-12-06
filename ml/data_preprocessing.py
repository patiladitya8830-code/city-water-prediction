"""Shared feature engineering and preprocessing utilities."""
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Water_Consumption_MLD"
RAW_NUMERIC = ["Population", "Temperature_C", "Rainfall_mm", "Humidity_pct"]
CATEGORICAL = ["City_Area"]
ENGINEERED_NUMERIC = [
    "Population", "Temperature_C", "Rainfall_mm", "Humidity_pct",
    "Year", "Month", "Day", "DayOfWeek", "DayOfYear", "IsWeekend"
]
MODEL_CATEGORICAL = ["City_Area", "Season"]
FEATURE_COLUMNS = ENGINEERED_NUMERIC + MODEL_CATEGORICAL

def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with consistent calendar features derived from Date."""
    result = df.copy()
    if "Date" not in result.columns:
        raise ValueError("Input data must contain a Date column.")
    dates = pd.to_datetime(result["Date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Date contains missing or invalid values.")
    result["Year"] = dates.dt.year
    result["Month"] = dates.dt.month
    result["Day"] = dates.dt.day
    result["DayOfWeek"] = dates.dt.dayofweek
    result["DayOfYear"] = dates.dt.dayofyear
    result["IsWeekend"] = (dates.dt.dayofweek >= 5).astype(int)
    result["Season"] = np.select(
        [dates.dt.month.isin([12, 1, 2]),
         dates.dt.month.isin([3, 4, 5]),
         dates.dt.month.isin([6, 7, 8, 9])],
        ["Winter", "Summer", "Monsoon"],
        default="Post-Monsoon"
    )
    return result

def build_preprocessor():
    """Build preprocessing fitted only on training data inside each model pipeline."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, ENGINEERED_NUMERIC),
        ("categorical", categorical_pipe, MODEL_CATEGORICAL)
    ])

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer and select exactly the features expected by the model."""
    engineered = add_date_features(df)
    missing = [c for c in RAW_NUMERIC + CATEGORICAL if c not in engineered.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    return engineered[FEATURE_COLUMNS].copy()

def validate_prediction_input(data: dict) -> pd.DataFrame:
    """Validate one user prediction request and return a one-row raw feature frame."""
    required = ["Date", "City_Area", *RAW_NUMERIC]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Missing fields: {', '.join(missing)}")
    row = pd.DataFrame([{key: data[key] for key in required}])
    row["Date"] = pd.to_datetime(row["Date"], errors="coerce")
    if pd.isna(row.loc[0, "Date"]):
        raise ValueError("Please provide a valid date.")
    if not str(row.loc[0, "City_Area"]).strip():
        raise ValueError("City / Area cannot be empty.")
    for col in RAW_NUMERIC:
        row[col] = pd.to_numeric(row[col], errors="coerce")
        if pd.isna(row.loc[0, col]):
            raise ValueError(f"{col} must be a valid number.")
    if row.loc[0, "Population"] <= 0:
        raise ValueError("Population must be greater than zero.")
    if not 0 <= row.loc[0, "Humidity_pct"] <= 100:
        raise ValueError("Humidity must be between 0 and 100%.")
    if row.loc[0, "Rainfall_mm"] < 0:
        raise ValueError("Rainfall cannot be negative.")
    if not -10 <= row.loc[0, "Temperature_C"] <= 60:
        raise ValueError("Temperature must be between -10 and 60 °C.")
    return row
