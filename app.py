import streamlit as st
import pandas as pd
import numpy as np
import requests
import gspread
from google.oauth2.service_account import Credentials
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import shap
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    make_scorer,
    mean_pinball_loss,
)
from scipy.stats import randint, uniform, loguniform

# ==============================================================================
# 1. PAGE CONFIG, CUSTOM CARD STYLING & HEADER
# ==============================================================================
st.set_page_config(page_title="Home Energy Meter Dashboard", layout="wide")

st.markdown(
    "<style>"
    ".kpi-card {"
    "  background: linear-gradient(180deg, #f3f6fa 0%, #e8eff7 100%);"
    "  border: 1px solid #d5e0ec;"
    "  border-radius: 14px;"
    "  padding: 1.15rem 1.3rem;"
    "  box-shadow: 0 4px 14px rgba(15, 23, 42, 0.07);"
    "  margin-bottom: 0.85rem;"
    "}"
    ".kpi-label {"
    "  color: #475569;"
    "  font-size: 0.9rem;"
    "  font-weight: 600;"
    "  margin-bottom: 0.35rem;"
    "}"
    ".kpi-value {"
    "  color: #0f172a;"
    "  font-size: 1.8rem;"
    "  font-weight: 700;"
    "  line-height: 1.2;"
    "}"
    "</style>",
    unsafe_allow_html=True,
)

# Edit the <p> text below whenever you want to update your dashboard intro
st.markdown(
    '<h1 style="font-style: italic; font-weight: 700; margin-bottom: 0.25rem;">'
    "Home Energy Meter Dashboard"
    "</h1>"
    '<p style="color: #475569; font-size: 1.05rem; margin-top: 0; margin-bottom: 1.5rem;text-align: justify;">'
    "This dashboard extracts data from the Google Sheet at back end. The first tab performs some analysis and "
    "shows the historical consumption patterns. On the second Tab, we run a ML model (XGBoost) to predict future consumption. "
    "</p>",
    unsafe_allow_html=True,
)


def render_kpi_card(label: str, value: str) -> None:
    """Renders an elevated, rounded soft blue-gray metric card ()."""
    html = (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


# Global plot styling
plot_params = {
    "figure.figsize": (14, 5),
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.labelweight": "bold",
    "grid.alpha": 0.50,
    "figure.dpi": 200,
}
sns.set_theme(style="whitegrid", rc=plot_params)


# ==============================================================================
# 2. TOP-LEVEL HELPER & CACHED PIPELINE FUNCTIONS
# ==============================================================================
@st.cache_data(ttl=3600)
def load_meter_data():
    """Loads and sanitizes meter readings from Google Sheets."""
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets.readonly",
        "https://www.googleapis.com/auth/drive.readonly",
    ]
    creds = Credentials.from_service_account_info(
        st.secrets["gcp_service_account"], scopes=scopes
    )
    gc = gspread.authorize(creds)
    worksheet = gc.open("meter_readings").sheet1
    df = pd.DataFrame(worksheet.get_all_records())

    if df.empty or "Date" not in df.columns or "Reading" not in df.columns:
        raise ValueError(
            "Sheet 'meter_readings' must contain 'Date' and 'Reading' columns."
        )

    df = df[df["Date"].astype(str).str.strip() != ""].copy()
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y", errors="coerce")
    df["Reading"] = (
        df["Reading"].astype(str).str.replace(",", ".", regex=False).str.strip()
    )
    df["Reading"] = pd.to_numeric(df["Reading"], errors="coerce")

    df.dropna(subset=["Date", "Reading"], inplace=True)
    df.sort_values(by="Date", inplace=True)
    df.drop_duplicates(subset=["Date"], keep="last", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def get_gaarden_weather(start_date, end_date):
    """
    Fetches historical daily mean temperature for Gaarden-Ost, Kiel.
    Bridges the 5-day Open-Meteo archive delay using the recent forecast endpoint.
    """
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    archive_cutoff = pd.Timestamp.now(tz="Europe/Berlin").tz_localize(
        None
    ).normalize() - pd.Timedelta(days=5)

    frames = []

    # 1. Historical Archive API (up to 5 days ago)
    archive_end = min(end_dt, archive_cutoff)
    if start_dt <= archive_end:
        archive_url = "https://archive-api.open-meteo.com/v1/archive"
        archive_params = {
            "latitude": 54.313,
            "longitude": 10.147,
            "start_date": start_dt.strftime("%Y-%m-%d"),
            "end_date": archive_end.strftime("%Y-%m-%d"),
            "daily": "temperature_2m_mean",
            "timezone": "Europe/Berlin",
        }
        resp = requests.get(archive_url, params=archive_params, timeout=30)
        resp.raise_for_status()
        arch_df = pd.DataFrame(resp.json()["daily"])
        arch_df["Date"] = pd.to_datetime(arch_df["time"])
        arch_df.rename(columns={"temperature_2m_mean": "Avg_Temp"}, inplace=True)
        frames.append(arch_df[["Date", "Avg_Temp"]])

    # 2. Recent days via Forecast API (covers the last 10 days without archive lag)
    if end_dt > archive_cutoff:
        recent_url = "https://api.open-meteo.com/v1/forecast"
        recent_params = {
            "latitude": 54.313,
            "longitude": 10.147,
            "past_days": 10,
            "forecast_days": 1,
            "daily": "temperature_2m_mean",
            "timezone": "Europe/Berlin",
        }
        resp_recent = requests.get(recent_url, params=recent_params, timeout=30)
        resp_recent.raise_for_status()
        rec_df = pd.DataFrame(resp_recent.json()["daily"])
        rec_df["Date"] = pd.to_datetime(rec_df["time"])
        rec_df.rename(columns={"temperature_2m_mean": "Avg_Temp"}, inplace=True)
        rec_df = rec_df[(rec_df["Date"] >= start_dt) & (rec_df["Date"] <= end_dt)]
        frames.append(rec_df[["Date", "Avg_Temp"]])

    weather_df = pd.concat(frames, ignore_index=True)
    weather_df.drop_duplicates(subset=["Date"], keep="last", inplace=True)
    weather_df.sort_values(by="Date", inplace=True)

    full_range = pd.DataFrame(
        {"Date": pd.date_range(start=start_dt, end=end_dt, freq="D")}
    )
    weather_df = pd.merge(full_range, weather_df, on="Date", how="left")
    weather_df["Avg_Temp"] = weather_df["Avg_Temp"].ffill().bfill()
    return weather_df


def build_future_features(
    future_df, historical_temp_by_day, feature_columns, away_periods=None
):
    """Builds the feature matrix for future dates using historical temp proxies."""
    future_work = future_df.copy()

    future_work["Day_of_Year"] = future_work["Date"].dt.dayofyear
    future_work["Month_Num"] = future_work["Date"].dt.month

    future_work["day_of_year_sin"] = np.sin(
        2 * np.pi * future_work["Day_of_Year"] / 365
    )
    future_work["day_of_year_cos"] = np.cos(
        2 * np.pi * future_work["Day_of_Year"] / 365
    )
    future_work["month_sin"] = np.sin(2 * np.pi * future_work["Month_Num"] / 12)
    future_work["month_cos"] = np.cos(2 * np.pi * future_work["Month_Num"] / 12)

    future_work["is_weekend"] = (future_work["Date"].dt.dayofweek >= 5).astype(int)
    future_work["is_renovation_period"] = 0
    future_work["is_away_period"] = 0

    if away_periods:
        for start_date, end_date in away_periods:
            away_mask = (future_work["Date"] >= pd.Timestamp(start_date)) & (
                future_work["Date"] <= pd.Timestamp(end_date)
            )
            future_work.loc[away_mask, "is_away_period"] = 1

    future_work = pd.merge(
        future_work, historical_temp_by_day, on="Day_of_Year", how="left"
    )
    future_work.rename(columns={"Proxy_Avg_Temp": "Avg_Temp"}, inplace=True)
    future_work["Avg_Temp"] = future_work["Avg_Temp"].ffill().bfill()
    future_work["log_Avg_Temp"] = np.log1p(future_work["Avg_Temp"].clip(lower=0))

    return future_work[feature_columns], int(future_work["is_away_period"].sum())


def tune_quantile_model(X_train, y_train, alpha, param_distributions, tscv, n_iter=35):
    """Tunes an XGBoost quantile regressor with TimeSeriesSplit."""
    quantile_model = xgb.XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=alpha,
        random_state=42,
        n_jobs=1,
    )
    quantile_scorer = make_scorer(
        mean_pinball_loss, greater_is_better=False, alpha=alpha
    )
    random_search = RandomizedSearchCV(
        estimator=quantile_model,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=tscv,
        scoring=quantile_scorer,
        n_jobs=1,
        random_state=42,
    )
    random_search.fit(X_train, y_train)
    return random_search.best_estimator_


@st.cache_data(ttl=3600)
def train_forecast_models(df_input, n_iter_search=35):
    """Fetches weather, engineers historical features, and trains all 3 XGBoost models."""
    df = df_input.copy()
    df["interval_consumption"] = df["Reading"].diff()

    # 1. Calendar & Historical Event Flags
    daily_dates = pd.date_range(start=df["Date"].min(), end=df["Date"].max(), freq="D")
    calendar = pd.DataFrame({"Date": daily_dates})
    calendar["Month_Num"] = calendar["Date"].dt.month.astype("int8")
    calendar["Day_of_Week"] = calendar["Date"].dt.dayofweek.astype("int8")
    calendar["Day_of_Year"] = calendar["Date"].dt.dayofyear
    calendar["is_weekend"] = (calendar["Day_of_Week"] >= 5).astype(int)

    rev_start, rev_end = "2024-08-19", "2024-09-04"
    calendar["is_renovation_period"] = (
        (calendar["Date"] >= rev_start) & (calendar["Date"] <= rev_end)
    ).astype(int)

    away_dates = [
        ("2024-06-08", "2024-06-17"),
        ("2025-03-13", "2025-05-01"),
    ]
    calendar["is_away_period"] = 0
    for start_date, end_date in away_dates:
        away_mask = (calendar["Date"] >= start_date) & (calendar["Date"] <= end_date)
        calendar.loc[away_mask, "is_away_period"] = 1

    calendar["month_sin"] = np.sin(2 * np.pi * calendar["Month_Num"] / 12)
    calendar["month_cos"] = np.cos(2 * np.pi * calendar["Month_Num"] / 12)
    calendar["day_of_year_sin"] = np.sin(2 * np.pi * calendar["Day_of_Year"] / 365)
    calendar["day_of_year_cos"] = np.cos(2 * np.pi * calendar["Day_of_Year"] / 365)

    # 2. Weather & HDD Exogenous Weighting
    min_date = calendar["Date"].min().strftime("%Y-%m-%d")
    max_date = calendar["Date"].max().strftime("%Y-%m-%d")
    weather_df = get_gaarden_weather(start_date=min_date, end_date=max_date)

    weather_df["log_Avg_Temp"] = np.log1p(weather_df["Avg_Temp"].clip(lower=0))
    base_temp = 15.0
    weather_df["HDD"] = (base_temp - weather_df["Avg_Temp"]).clip(lower=0)
    weather_df["daily_weight"] = weather_df["HDD"] + 1.0

    # 3. Merge & Disaggregate Interval Consumption
    req_cal_cols = [
        "Date",
        "day_of_year_sin",
        "day_of_year_cos",
        "month_sin",
        "month_cos",
        "is_weekend",
        "is_renovation_period",
        "is_away_period",
    ]
    req_weather_cols = ["Date", "Avg_Temp", "log_Avg_Temp", "daily_weight"]

    model_df = pd.merge(calendar[req_cal_cols], df, on="Date", how="left")
    model_df = pd.merge(model_df, weather_df[req_weather_cols], on="Date", how="left")

    model_df["next_reading_date"] = model_df["Date"].where(model_df["Reading"].notna())
    model_df["next_reading_date"] = model_df["next_reading_date"].bfill()
    model_df["interval_consumption"] = model_df["interval_consumption"].bfill()

    interval_weights = (
        model_df.groupby("next_reading_date")["daily_weight"].sum().reset_index()
    )
    interval_weights.rename(
        columns={"daily_weight": "total_interval_weight"}, inplace=True
    )

    model_df = pd.merge(model_df, interval_weights, on="next_reading_date", how="left")
    model_df["Daily_Consumption_Weighted"] = model_df["interval_consumption"] * (
        model_df["daily_weight"] / model_df["total_interval_weight"]
    )
    model_df = model_df.iloc[1:].drop(
        columns=[
            "interval_consumption",
            "next_reading_date",
            "total_interval_weight",
        ]
    )
    model_df.dropna(subset=["Daily_Consumption_Weighted"], inplace=True)
    model_df.reset_index(drop=True, inplace=True)

    # 4. Train / Test Split
    features = [
        "day_of_year_sin",
        "day_of_year_cos",
        "month_sin",
        "month_cos",
        "is_weekend",
        "is_renovation_period",
        "is_away_period",
        "Avg_Temp",
        "log_Avg_Temp",
    ]
    target = "Daily_Consumption_Weighted"

    X = model_df[features]
    y = model_df[target]

    split_index = int(len(model_df) * 0.8)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    # 5. Hyperparameter Tuning (Main Model)
    tscv = TimeSeriesSplit(n_splits=3)
    param_distributions = {
        "max_depth": randint(2, 5),
        "learning_rate": loguniform(0.01, 0.1),
        "n_estimators": randint(100, 501),
        "min_child_weight": randint(1, 6),
        "subsample": uniform(0.8, 0.2),
        "colsample_bytree": uniform(0.8, 0.2),
        "gamma": loguniform(1e-3, 1.0),
        "reg_alpha": loguniform(1e-3, 10.0),
        "reg_lambda": loguniform(1e-3, 10.0),
    }

    base_model = xgb.XGBRegressor(
        objective="reg:squarederror", random_state=42, n_jobs=1
    )
    random_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_distributions,
        n_iter=n_iter_search,
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=1,
    )
    random_search.fit(X_train, y_train)
    final_model = random_search.best_estimator_

    y_pred = final_model.predict(X_test)
    metrics_dict = {
        "rmse": float(root_mean_squared_error(y_test, y_pred)),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_test, y_pred)),
    }

    # 6. Quantile Models (90% Confidence Interval)
    model_lower = tune_quantile_model(
        X_train, y_train, 0.05, param_distributions, tscv, n_iter=n_iter_search
    )
    model_upper = tune_quantile_model(
        X_train, y_train, 0.95, param_distributions, tscv, n_iter=n_iter_search
    )
    metrics_dict["coverage"] = float(
        (
            (y_test >= model_lower.predict(X_test))
            & (y_test <= model_upper.predict(X_test))
        ).mean()
    )

    # 7. Permutation Importance & SHAP Arrays
    perm_result = permutation_importance(
        final_model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        scoring="neg_root_mean_squared_error",
    )
    importance_df = pd.DataFrame(
        {
            "Feature": X_test.columns,
            "Importance": perm_result.importances_mean,
            "Std": perm_result.importances_std,
        }
    ).sort_values("Importance", ascending=False)

    X_test_proc = X_test.copy()
    for col in X_test_proc.columns:
        if str(X_test_proc[col].dtype) in ["object", "category"]:
            X_test_proc[col] = X_test_proc[col].astype("category").cat.codes
        X_test_proc[col] = pd.to_numeric(X_test_proc[col], errors="coerce").astype(
            "float64"
        )

    explainer = shap.TreeExplainer(final_model)
    shap_exp = explainer(X_test_proc)
    shap_payload = {
        "values": shap_exp.values,
        "base_values": shap_exp.base_values,
        "X_test_proc": X_test_proc,
    }

    return (
        final_model,
        model_lower,
        model_upper,
        model_df,
        weather_df,
        features,
        metrics_dict,
        importance_df,
        shap_payload,
    )


def generate_60day_forecast(
    final_model,
    model_lower,
    model_upper,
    model_df,
    weather_df,
    features,
    away_periods,
):
    """Runs fast inference for the 60-day window using interactive away periods."""
    last_date = model_df["Date"].max()
    current_month_period = last_date.to_period("M")
    forecast_start_date = last_date + pd.Timedelta(days=1)

    if last_date.is_month_end:
        forecast_end_date = last_date + pd.offsets.MonthEnd(1)
    else:
        forecast_end_date = last_date + pd.offsets.MonthEnd(2)

    future_dates = pd.date_range(
        start=forecast_start_date, end=forecast_end_date, freq="D"
    )
    future_df = pd.DataFrame({"Date": future_dates})
    future_df["year_month"] = future_df["Date"].dt.to_period("M")

    weather_work = weather_df.copy()
    weather_work["Day_of_Year"] = weather_work["Date"].dt.dayofyear
    historical_temp_by_day = (
        weather_work.groupby("Day_of_Year")["Avg_Temp"].mean().reset_index()
    )
    historical_temp_by_day.rename(columns={"Avg_Temp": "Proxy_Avg_Temp"}, inplace=True)

    future_X, away_days_count = build_future_features(
        future_df=future_df,
        historical_temp_by_day=historical_temp_by_day,
        feature_columns=features,
        away_periods=away_periods,
    )

    future_df["Predicted_Consumption"] = final_model.predict(future_X)
    future_df["Lower_Bound_Consumption"] = model_lower.predict(future_X)
    future_df["Upper_Bound_Consumption"] = model_upper.predict(future_X)

    monthly_forecast = (
        future_df.groupby("year_month")[
            [
                "Predicted_Consumption",
                "Lower_Bound_Consumption",
                "Upper_Bound_Consumption",
            ]
        ]
        .sum()
        .reset_index()
    )

    known_current_consumption = model_df[
        model_df["Date"].dt.to_period("M") == current_month_period
    ]["Daily_Consumption_Weighted"].sum()

    if not last_date.is_month_end:
        idx = monthly_forecast["year_month"] == current_month_period
        monthly_forecast.loc[idx, "Predicted_Consumption"] += known_current_consumption
        monthly_forecast.loc[idx, "Lower_Bound_Consumption"] += (
            known_current_consumption
        )
        monthly_forecast.loc[idx, "Upper_Bound_Consumption"] += (
            known_current_consumption
        )
    else:
        current_month_row = pd.DataFrame(
            {
                "year_month": [current_month_period],
                "Predicted_Consumption": [known_current_consumption],
                "Lower_Bound_Consumption": [known_current_consumption],
                "Upper_Bound_Consumption": [known_current_consumption],
            }
        )
        monthly_forecast = pd.concat(
            [current_month_row, monthly_forecast], ignore_index=True
        )

    monthly_forecast["Lower_Bound_Consumption"] = np.minimum(
        monthly_forecast["Lower_Bound_Consumption"],
        monthly_forecast["Predicted_Consumption"],
    )
    monthly_forecast["Upper_Bound_Consumption"] = np.maximum(
        monthly_forecast["Upper_Bound_Consumption"],
        monthly_forecast["Predicted_Consumption"],
    )

    monthly_forecast["ci_lower_error"] = (
        monthly_forecast["Predicted_Consumption"]
        - monthly_forecast["Lower_Bound_Consumption"]
    )
    monthly_forecast["ci_upper_error"] = (
        monthly_forecast["Upper_Bound_Consumption"]
        - monthly_forecast["Predicted_Consumption"]
    )
    monthly_forecast["year_month"] = monthly_forecast["year_month"].astype(str)

    return monthly_forecast, away_days_count


# ==============================================================================
# 3. LOAD DATA WITH CLEAN ERROR HANDLING
# ==============================================================================
try:
    raw_df = load_meter_data()
except Exception as e:
    st.error(f"Could not load Google Sheet 'meter_readings': {e}")
    st.stop()


# ==============================================================================
# 4. SIDEBAR CONTROLS & UPCOMING AWAY PERIODS
# ==============================================================================
with st.sidebar:
    st.header("Controls")
    st.caption(
        f"Latest Reading :\n"
        f" **{raw_df['Reading'].max():.0f} kWh**"
        f" on {raw_df['Date'].max().strftime('%d/%m/%Y')}  \n (total {len(raw_df)} entries)"
    )
    if st.button("Refresh Sheet Data & Retrain"):
        st.cache_data.clear()
        st.rerun()

    st.markdown("---")
    st.subheader("Planned Away Periods")
    st.caption(
        "Flag upcoming trips so the model lowers expected baseline consumption during those dates."
    )

    num_trips = st.number_input(
        "Number of upcoming away periods",
        min_value=0,
        max_value=5,
        value=0,
        step=1,
    )

    next_away_periods = []
    default_start = raw_df["Date"].max().date() + pd.Timedelta(days=1)

    for i in range(int(num_trips)):
        st.markdown(f"**Trip {i + 1}**")
        col_start, col_end = st.columns(2)
        with col_start:
            start_dt = st.date_input(
                "Start",
                value=default_start,
                key=f"away_start_{i}",
            )
        with col_end:
            end_dt = st.date_input(
                "End",
                value=default_start + pd.Timedelta(days=3),
                key=f"away_end_{i}",
            )

        if end_dt < start_dt:
            st.warning(f"Trip {i + 1}: End date must be on or after start date.")
        else:
            next_away_periods.append(
                (start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d"))
            )


# ==============================================================================
# 5. MAIN DASHBOARD TABS
# ==============================================================================
tab_explore, tab_forecast = st.tabs(
    ["Data Exploration", "Forecast & ML Model Interpretation"]
)

# ------------------------------------------------------------------------------
# TAB 1: DATA EXPLORATION
# ------------------------------------------------------------------------------
with tab_explore:
    st.subheader("Historical Consumption Patterns")

    # write a note about the data
    st.markdown(
        '<p style="color: #475569; font-size: 0.95rem; margin-top: 0; margin-bottom: 1.0rem; text-align: justify;">'
        "Although the meter readings are taken at irregular intervals, we linearly interpolate the daily readings for visualization purposes. "
        "Based on the interpolated daily readings, we have made the following plots: "
        "</p>",
        unsafe_allow_html=True,
    )

    # add a list of items
    st.markdown(
        '<ul style="color: #475569; font-size: 0.95rem; margin-top: 0; margin-bottom: 1.5rem;">'
        "<li>Daily Energy Consumption (Interpolated). </li>"
        "<li>Monthly Energy Consumption (kWh) - calculated by summing daily consumption within each month.</li>"
        "<li>Energy Consumption (kWh) in last 6 months. </li>"
        "<li>Energy Consumption (kWh) during the same Period 1 Year Ago. </li>"
        "</ul>",
        unsafe_allow_html=True,
    )

    daily_dates = pd.date_range(
        start=raw_df["Date"].min(), end=raw_df["Date"].max(), freq="D"
    )
    calendar = pd.DataFrame({"Date": daily_dates})
    calendar["year_month"] = calendar["Date"].dt.to_period("M")

    consumption_df = pd.merge(calendar, raw_df, how="left", on="Date")
    consumption_df["Reading"] = consumption_df["Reading"].interpolate(method="linear")
    consumption_df["Daily_Consumption"] = consumption_df["Reading"].diff()
    min_date = consumption_df["Date"].min().strftime("%d-%m-%Y")
    max_date = consumption_df["Date"].max().strftime("%d-%m-%Y")

    # Plot 1: Daily Interpolated Consumption
    fig1, ax1 = plt.subplots()
    ax1.plot(
        consumption_df["Date"], consumption_df["Daily_Consumption"], color="steelblue"
    )
    plt.suptitle(f"From {min_date} to {max_date}", fontstyle="italic")
    ax1.set_title("Daily Energy Consumption (Interpolated)")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Daily Consumption (kWh)")
    plt.tight_layout()
    st.pyplot(fig1)
    plt.close(fig1)

    # Plot 2: Monthly Consumption
    monthly_df = (
        consumption_df.groupby("year_month")["Daily_Consumption"].sum().reset_index()
    )
    monthly_df.rename(
        columns={"Daily_Consumption": "Monthly_Consumption"}, inplace=True
    )
    monthly_df["lag_12"] = monthly_df["Monthly_Consumption"].shift(12)
    monthly_df["lag_12_labels"] = monthly_df["year_month"].shift(12)

    fig2, ax2 = plt.subplots()
    sns.barplot(
        data=monthly_df,
        x=monthly_df["year_month"].astype(str),
        y="Monthly_Consumption",
        palette="Blues_d",
        hue="Monthly_Consumption",
        legend=False,
        ax=ax2,
    )
    # Annotation 1: vertical line only when the year changes
    for i in range(1, len(monthly_df)):
        if (
            monthly_df["year_month"].iloc[i].year
            != monthly_df["year_month"].iloc[i - 1].year
        ):
            plt.axvline(x=i - 0.5, color="red", linestyle="--", linewidth=1)
    # Annotation 2: annotated the maximum and minimum consumption months
    max_month = monthly_df.loc[monthly_df["Monthly_Consumption"].idxmax()]
    min_month = monthly_df.loc[monthly_df["Monthly_Consumption"].idxmin()]
    max_label = (
        f"Max: {max_month['Monthly_Consumption']:.2f} kWh\n({max_month['year_month']})"
    )
    min_label = (
        f"Min: {min_month['Monthly_Consumption']:.2f} kWh\n({min_month['year_month']})"
    )
    plt.annotate(
        max_label,
        xy=(
            monthly_df["year_month"].tolist().index(max_month["year_month"]),
            max_month["Monthly_Consumption"],
        ),
        xytext=(
            monthly_df["year_month"].tolist().index(max_month["year_month"]),
            max_month["Monthly_Consumption"] + 4,
        ),
        arrowprops=dict(facecolor="black", arrowstyle="->"),
        fontsize=10,
        ha="center",
    )
    plt.annotate(
        min_label,
        xy=(
            monthly_df["year_month"].tolist().index(min_month["year_month"]),
            min_month["Monthly_Consumption"],
        ),
        xytext=(
            monthly_df["year_month"].tolist().index(min_month["year_month"]),
            min_month["Monthly_Consumption"] + 56,
        ),
        arrowprops=dict(facecolor="black", arrowstyle="->"),
        fontsize=10,
        ha="center",
    )

    ax2.tick_params(axis="x", rotation=45)
    plt.suptitle(
        "For the entire reading period, based on interpolated data", fontstyle="italic"
    )
    ax2.set_title("Monthly Energy Consumption")
    ax2.set_xlabel("Year-Month")
    ax2.set_ylabel("Consumption (kWh)")
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    # Plot 3: Last 6 Months vs. Same Period 1 Year Ago
    fig3, (ax3_left, ax3_right) = plt.subplots(1, 2, figsize=(15, 5))
    recent_6 = monthly_df.tail(6)

    sns.barplot(
        x=recent_6["year_month"].astype(str),
        y=recent_6["Monthly_Consumption"],
        palette="Reds_d",
        hue=recent_6["year_month"].astype(str),
        legend=False,
        ax=ax3_left,
    )
    # annotate bars with values
    for container in ax3_left.containers:
        ax3_left.bar_label(
            container,
            fmt="%.2f",
            label_type="center",
            padding=24,
            rotation=20,
            color="white",
            fontsize=12,
            fontweight="bold",
        )
    ax3_left.set_title("Energy Consumption - Last 6 Months")
    ax3_left.set_ylabel("Monthly Consumption (kWh)")
    ax3_left.set_xlabel("Year-Month")

    valid_lag = recent_6.dropna(subset=["lag_12"])
    if not valid_lag.empty:
        sns.barplot(
            x=valid_lag["lag_12_labels"].astype(str),
            y=valid_lag["lag_12"],
            palette="Blues_d",
            hue=valid_lag["lag_12_labels"].astype(str),
            legend=False,
            ax=ax3_right,
        )
    else:
        ax3_right.text(
            0.5,
            0.5,
            "At least 13 months of readings needed for year-over-year comparison",
            ha="center",
            va="center",
            transform=ax3_right.transAxes,
        )
    # annotate bars with values
    for container in ax3_right.containers:
        ax3_right.bar_label(
            container,
            fmt="%.2f",
            label_type="center",
            padding=24,
            rotation=20,
            color="white",
            fontsize=12,
            fontweight="bold",
        )
    ax3_right.set_title("Energy Consumption - Same Period 1 Year Ago")
    ax3_right.set_ylabel("Monthly Consumption (kWh)")
    ax3_right.set_xlabel("Year-Month")
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)


# ------------------------------------------------------------------------------
# TAB 2: FORECASTING & ML MODEL INTERPRETATION
# ------------------------------------------------------------------------------
with tab_forecast:
    st.subheader("60-Days Forecast & Feature Impact")
    # write a note about the data
    st.markdown(
        '<p style="color: #475569; font-size: 0.95rem; margin-top: 0; margin-bottom: 1.0rem; text-align: justify;">'
        " The XGBoost model makes an energy consumption forecast for the running month and the next month, with 90% confidence interval. "
        "So the maximum forecast horizon is 60 days. We also provide Feature Importance plot and SHAP summary plot "
        "to understand the feature importance behind the predictions."
        "</p>",
        unsafe_allow_html=True,
    )

    with st.spinner("Fetching Open-Meteo weather data and training XGBoost models..."):
        (
            final_model,
            model_lower,
            model_upper,
            model_df,
            weather_df,
            features,
            metrics_dict,
            importance_df,
            shap_payload,
        ) = train_forecast_models(raw_df, n_iter_search=35)

    monthly_forecast, away_days_count = generate_60day_forecast(
        final_model=final_model,
        model_lower=model_lower,
        model_upper=model_upper,
        model_df=model_df,
        weather_df=weather_df,
        features=features,
        away_periods=next_away_periods,
    )

    if away_days_count > 0:
        st.info(
            f"Forecast adjusted for **{away_days_count}** planned away day(s) inside the forecast window."
        )

    # A. Test Set Performance KPI Cards (Styling, No Icons)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card("Test RMSE", f"{metrics_dict['rmse']:.3f} kWh")
    with col2:
        render_kpi_card("Test MAE", f"{metrics_dict['mae']:.3f} kWh")
    with col3:
        render_kpi_card("Test MAPE", f"{metrics_dict['mape']:.2%}")
    with col4:
        render_kpi_card("90% PI Coverage", f"{metrics_dict['coverage']:.1%}")

    # B. Monthly Forecast Plot with 90% Confidence Intervals
    # st.markdown("---")
    # st.subheader("Blabla")
    fig_fc, ax_fc = plt.subplots(figsize=(12, 5))
    sns.barplot(
        data=monthly_forecast,
        x="year_month",
        y="Predicted_Consumption",
        color="steelblue",
        ax=ax_fc,
    )

    for container in ax_fc.containers:
        ax_fc.bar_label(
            container,
            fmt="%.2f",
            label_type="center",
            padding=-36,
            rotation=20,
            color="white",
            fontsize=12,
            fontweight="bold",
        )

    error_bars = np.array(
        [monthly_forecast["ci_lower_error"], monthly_forecast["ci_upper_error"]]
    )
    ax_fc.errorbar(
        x=np.arange(len(monthly_forecast)),
        y=monthly_forecast["Predicted_Consumption"],
        yerr=error_bars,
        fmt="none",
        ecolor="black",
        elinewidth=1.6,
        capsize=4,
    )

    for i, row in monthly_forecast.iterrows():
        ax_fc.annotate(
            f"{row['Lower_Bound_Consumption']:.2f}",
            xy=(i, row["Lower_Bound_Consumption"]),
            xytext=(0, -15),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            color="black",
        )
        ax_fc.annotate(
            f"{row['Upper_Bound_Consumption']:.2f}",
            xy=(i, row["Upper_Bound_Consumption"]),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            color="black",
        )

    ax_fc.set_title("Electricity Consumption Forecast")
    ax_fc.set_xlabel("Month")
    ax_fc.set_ylabel("Predicted Consumption (kWh)")
    plt.suptitle(
        "for the running and the upcoming month, with 90% confidence interval",
        fontstyle="italic",
    )
    plt.tight_layout()
    st.pyplot(fig_fc)
    plt.close(fig_fc)

    # C. Model Interpretation: Permutation Importance & SHAP
    st.markdown("---")
    st.subheader("Model Interpretation")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**Permutation Importance (Test Set)**")
        fig_perm, ax_perm = plt.subplots(figsize=(8, 5))
        sns.barplot(
            data=importance_df,
            x="Importance",
            y="Feature",
            hue="Feature",
            legend=False,
            palette="Blues_d",
            linewidth=0.5,
            ax=ax_perm,
        )
        for container in ax_perm.containers:
            ax_perm.bar_label(
                container, fmt="%.4f", fontsize=9, weight="bold", padding=4
            )
        ax_perm.set_title("Permutation Importance")
        ax_perm.set_xlabel("Mean Decrease in RMSE")
        ax_perm.set_ylabel("Features")
        plt.tight_layout()
        st.pyplot(fig_perm)
        plt.close(fig_perm)

    with col_right:
        st.markdown("**SHAP Summary (Beeswarm)**")
        X_test_proc = shap_payload["X_test_proc"]
        explanation = shap.Explanation(
            values=shap_payload["values"],
            base_values=shap_payload["base_values"],
            data=X_test_proc.values,
            feature_names=list(X_test_proc.columns),
        )
        plt.close("all")
        plt.figure(figsize=(8, 5))
        shap.summary_plot(explanation, X_test_proc, show=False)
        fig_shap_sum = plt.gcf()
        st.pyplot(fig_shap_sum, bbox_inches="tight")
        plt.close(fig_shap_sum)

    # Single-observation Waterfall & Force plots
    st.markdown("**Single Test Observation Breakdown**")
    obs_idx = st.slider(
        "Select test set day index to inspect:",
        min_value=0,
        max_value=len(X_test_proc) - 1,
        value=0,
    )

    plt.close("all")
    plt.figure(figsize=(10, 4))
    shap.plots.waterfall(explanation[obs_idx], show=False)
    fig_wf = plt.gcf()
    st.pyplot(fig_wf, bbox_inches="tight")
    plt.close(fig_wf)

    base_val = explanation[obs_idx].base_values
    if isinstance(base_val, (np.ndarray, list, pd.Series)):
        base_val = float(np.ravel(base_val)[0])

    plt.close("all")
    shap.force_plot(
        base_value=base_val,
        shap_values=explanation[obs_idx].values,
        features=X_test_proc.iloc[obs_idx],
        matplotlib=True,
        show=False,
    )
    fig_force = plt.gcf()
    st.pyplot(fig_force, bbox_inches="tight")
    plt.close(fig_force)
