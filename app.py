"""Streamlit dashboard for city water consumption exploration and prediction."""
from pathlib import Path
import json
import joblib
import pandas as pd
import plotly.express as px
import sklearn
import streamlit as st
from data_preprocessing import TARGET, prepare_features, validate_prediction_input

st.set_page_config(page_title="City Water Intelligence", page_icon="💧",
                   layout="wide", initial_sidebar_state="expanded")

DATA_PATH = Path("dataset/water_consumption.csv")
MODEL_PATH = Path("models/best_water_model.joblib")
META_PATH = Path("models/model_metadata.json")
METRICS_PATH = Path("reports/model_comparison.csv")
PRED_PATH = Path("reports/test_predictions.csv")

st.markdown("""
<style>
.main {background-color:#f5f8fc;}
.block-container {padding-top:1.5rem; padding-bottom:2rem;}
[data-testid="stMetric"] {background:#ffffff; padding:16px; border-radius:12px;
border:1px solid #e5edf5;}
h1,h2,h3 {color:#12304a;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset not found. Run: python generate_data.py")
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    return df.drop_duplicates()

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError("Model artifacts not found. Run: python train_model.py")
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    trained_with = metadata.get("scikit_learn_version", "unknown")
    if trained_with != sklearn.__version__:
        raise RuntimeError(
            f"Model was trained with scikit-learn {trained_with}, "
            f"but the app is running {sklearn.__version__}. "
            "Rebuild the deployment using the pinned requirements.txt."
        )
    return joblib.load(MODEL_PATH), metadata

try:
    df = load_data()
    model, metadata = load_model()
except Exception as exc:
    st.error(str(exc))
    st.info("From the project folder, run `pip install -r requirements.txt`, "
            "`python generate_data.py`, then `python train_model.py`.")
    st.stop()

df["Date"] = pd.to_datetime(df["Date"])
st.sidebar.title("💧 City Water Intelligence")
page = st.sidebar.radio("Navigate", ["Dashboard", "Prediction", "Analytics", "Model Performance"])
st.sidebar.caption("Synthetic demonstration dataset • Consumption in MLD")

if page == "Dashboard":
    st.title("City Water Usage Dashboard")
    st.write("Monitor historical demand patterns across city areas.")
    total = df[TARGET].sum()
    daily = df.groupby("Date", as_index=False)[TARGET].sum()
    avg = daily[TARGET].mean()
    highest = daily[TARGET].max()
    lowest = daily[TARGET].min()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total historical consumption", f"{total:,.1f} ML")
    c2.metric("Average daily city demand", f"{avg:.2f} MLD")
    c3.metric("Highest daily demand", f"{highest:.2f} MLD")
    c4.metric("Lowest daily demand", f"{lowest:.2f} MLD")
    fig = px.line(daily, x="Date", y=TARGET, title="Daily city-wide consumption",
                  labels={TARGET: "Total consumption (MLD)"})
    st.plotly_chart(fig, use_container_width=True)
    area = df.groupby("City_Area", as_index=False)[TARGET].mean().sort_values(TARGET, ascending=False)
    st.plotly_chart(px.bar(area, x="City_Area", y=TARGET,
                           title="Average consumption by area"), use_container_width=True)

elif page == "Prediction":
    st.title("Water Demand Prediction")
    st.write("Enter conditions for one city area and date. The saved model predicts area-level daily demand.")
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        areas = sorted(df["City_Area"].dropna().unique().tolist())
        with col1:
            area = st.selectbox("City / Area", areas)
            population = st.number_input("Population", min_value=1, value=150000, step=1000)
            temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0,
                                          value=30.0, step=0.5)
        with col2:
            date_value = st.date_input("Prediction date")
            rainfall = st.number_input("Rainfall (mm)", min_value=0.0, value=2.0, step=0.5)
            humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0,
                                       value=60.0, step=1.0)
        submitted = st.form_submit_button("Predict water consumption", type="primary")
    if submitted:
        try:
            payload = {"Date": date_value, "City_Area": area, "Population": population,
                       "Temperature_C": temperature, "Rainfall_mm": rainfall,
                       "Humidity_pct": humidity}
            raw = validate_prediction_input(payload)
            prediction = float(model.predict(prepare_features(raw))[0])
            if prediction < 0:
                st.warning("The model returned a negative estimate; displayed value is floored at zero.")
                prediction = 0.0
            st.success(f"Predicted daily water consumption: **{prediction:.2f} MLD**")
            st.caption("This is a model estimate for planning support, not an operational allocation.")
        except Exception as exc:
            st.error(f"Could not generate prediction: {exc}")

elif page == "Analytics":
    st.title("Consumption Analytics")
    col1, col2 = st.columns(2)
    with col1:
        selected_area = st.selectbox("Filter area", ["All areas"] + sorted(df["City_Area"].unique()))
    with col2:
        granularity = st.selectbox("Trend granularity", ["Daily", "Monthly"])
    view = df if selected_area == "All areas" else df[df["City_Area"] == selected_area]
    if granularity == "Daily":
        trend = view.groupby("Date", as_index=False)[TARGET].sum()
    else:
        trend = view.set_index("Date").resample("MS")[TARGET].sum().reset_index()
    st.plotly_chart(px.line(trend, x="Date", y=TARGET, title=f"{granularity} consumption trend"),
                    use_container_width=True)
    seasonal = view.copy()
    seasonal["Month"] = seasonal["Date"].dt.month
    seasonal["Season"] = seasonal["Month"].map(
        lambda m: "Winter" if m in [12,1,2] else "Summer" if m in [3,4,5]
        else "Monsoon" if m in [6,7,8,9] else "Post-Monsoon")
    season_order = ["Winter", "Summer", "Monsoon", "Post-Monsoon"]
    season_avg = seasonal.groupby("Season", as_index=False)[TARGET].mean()
    season_avg["Season"] = pd.Categorical(season_avg["Season"], categories=season_order, ordered=True)
    st.plotly_chart(px.bar(season_avg.sort_values("Season"), x="Season", y=TARGET,
                           title="Average area-level consumption by season"),
                    use_container_width=True)
    weather = view.dropna(subset=["Temperature_C", "Rainfall_mm"])
    st.plotly_chart(px.scatter(weather.sample(min(2500, len(weather)), random_state=42),
                               x="Temperature_C", y=TARGET, color="City_Area",
                               title="Temperature and water consumption"),
                    use_container_width=True)
    if PRED_PATH.exists():
        pred = pd.read_csv(PRED_PATH, parse_dates=["Date"])
        st.plotly_chart(px.scatter(pred, x=TARGET, y="Predicted_Consumption_MLD",
                                   color="City_Area", title="Held-out test data: actual vs predicted"),
                        use_container_width=True)
    st.info("Insights should be interpreted as patterns in synthetic demonstration data, not as verified city behaviour.")

else:
    st.title("Model Performance")
    st.subheader(f"Selected model: {metadata['best_model']}")
    st.write(f"Training period: {metadata['train_start']} to {metadata['train_end']}")
    st.write(f"Testing period: {metadata['test_start']} to {metadata['test_end']}")
    if METRICS_PATH.exists():
        metrics = pd.read_csv(METRICS_PATH)
        st.dataframe(metrics.style.format({"MAE":"{:.3f}", "MSE":"{:.3f}",
                                           "RMSE":"{:.3f}", "R2":"{:.4f}"}),
                     use_container_width=True, hide_index=True)
        st.caption("Lower MAE/RMSE is better; R² closer to 1 generally indicates better fit.")
        st.plotly_chart(px.bar(metrics, x="Model", y="RMSE",
                               title="Chronological test RMSE comparison"),
                        use_container_width=True)
    if Path("reports/actual_vs_predicted.png").exists():
        st.image("reports/actual_vs_predicted.png", caption="Best model on held-out chronological test data")
    st.caption("Metrics are calculated from the generated dataset when train_model.py is executed.")
