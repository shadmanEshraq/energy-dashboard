![Home Energy Meter Dashboard](cover_image.png)
# Home Energy Meter Dashboard

A Streamlit app which turns irregular manual electricity meter readings into a daily consumption history and a 60-day forecast with a 90% prediction interval (using a XGBoost model with SHAP-based interpretation). Readings are taken from a Google Sheet, weather data comes from Open-Meteo.

## The Layout

The webapp has two tabs.

| Tab | Purpose |
| --- | --- |
| **Data Exploration** | Daily consumption (linearly interpolated), monthly totals, last 6 months, and a year-over-year comparison once at least 13 months of readings exist. |
| **Forecast & ML Model Interpretation** | Forecast through the end of next month (max 60 days), test-set metrics, permutation importance, SHAP beeswarm, and a per-day waterfall and force plot. |

The sidebar shows the latest reading on the meter and reading date, a **Refresh & Retrain** button, and up to five **planned away periods**. Away periods set the `is_away_period` flag for future dates, so the forecast lowers baseline consumption for the time users would be away.

## Workflow Diagrams

The app works like this on a high level - 

```mermaid
flowchart LR
    subgraph SRC["Data sources"]
        GS[("Google Sheet<br/>meter_readings")]
        OM["Open-Meteo<br/>archive + forecast APIs"]
    end

    subgraph APP["Streamlit app (app.py)"]
        direction TB
        LOAD["load_meter_data<br/>clean, dedupe, sort<br/>cache 1 h"]
        WX["get_gaarden_weather<br/>daily mean temp, Kiel"]
        TRAIN["train_forecast_models<br/>features, tuning, metrics, SHAP<br/>cache 1 h"]
        FC["generate_60day_forecast<br/>fast inference, no retrain"]
        UI["Two tabs + sidebar"]
        LOAD --> TRAIN
        WX --> TRAIN
        TRAIN --> FC
        LOAD --> UI
        TRAIN --> UI
        FC --> UI
    end

    GS -->|"gspread + service account"| LOAD
    OM -->|"requests"| WX
    USER(["User"]) -->|"away periods, refresh"| UI
    UI -->|"charts, KPI cards"| USER
```

### Training pipeline

The meter readings are taken on irregular intervals. To come up with a better estimate than linear interpolation (which is used in Tab 1), we make an weighted version of the daily consumption. It is based on the heating demand (by analysing the weather data). And this becomes our **Target Variable**.

```mermaid
flowchart TD
    A["Raw readings<br/>Date, Reading"] --> B["Interval consumption<br/>diff of Reading"]
    W["Daily mean temperature"] --> H["HDD = max(15 - T, 0)<br/>weight = HDD + 1"]
    B --> D["Disaggregate each interval to days<br/>share = day weight / interval weight sum"]
    H --> D
    D --> T["Target:<br/>Daily_Consumption_Weighted"]

    C["Calendar features<br/>sin/cos of month and day of year<br/>is_weekend"] --> X
    E["Event flags<br/>is_renovation_period<br/>is_away_period"] --> X
    W --> X["Feature matrix<br/>Avg_Temp, log_Avg_Temp + above"]

    T --> S["Chronological split<br/>first 80% train, last 20% test"]
    X --> S
    S --> M1["XGBoost mean<br/>RandomizedSearchCV<br/>TimeSeriesSplit, 3 folds"]
    S --> M2["XGBoost quantile 0.05<br/>pinball loss"]
    S --> M3["XGBoost quantile 0.95<br/>pinball loss"]
    M1 --> R["Test RMSE, MAE, MAPE"]
    M2 --> V["90% interval coverage on test set"]
    M3 --> V
    M1 --> I["Permutation importance<br/>SHAP TreeExplainer"]
```

### Forecast logic

Now we move into forecast. The logic is explained below.

```mermaid
flowchart LR
    L["Last reading date"] --> R["Forecast window:<br/>next day to end of next month<br/>(or end of this month if already a month end)"]
    R --> F["Build future features"]
    P["Planned away periods<br/>from sidebar"] --> F
    HT["Historical mean temp<br/>by day of year<br/>(proxy for future weather)"] --> F
    F --> Q["Predict mean, lower, upper<br/>per day"]
    Q --> MS["Sum to monthly totals"]
    K["Known consumption<br/>earlier in current month"] --> MS
    MS --> CL["Clip so lower <= predicted <= upper"]
    CL --> OUT["Bar chart with error bars"]
```

## Data requirements

**Google Sheet** named `meter_readings`, first worksheet, with two columns:

| Column | Format |
| --- | --- |
| `Date` | `dd/mm/yyyy` |
| `Reading` | Cumulative meter value in kWh, decimal comma or point both accepted |

Rows with unparseable dates or readings are dropped. If a date appears twice, the last entry is accepted.

**Streamlit secrets** (`.streamlit/secrets.toml`) need a Google service account with read-only Sheets and Drive access. The sheet must be shared with that account's email.

```toml
[gcp_service_account]
type = "service_account"
project_id = "..."
private_key_id = "..."
private_key = "-----BEGIN PRIVATE KEY-----\n...\n-----END PRIVATE KEY-----\n"
client_email = "...@....iam.gserviceaccount.com"
client_id = "..."
token_uri = "https://oauth2.googleapis.com/token"
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install streamlit pandas numpy requests gspread google-auth \
            matplotlib seaborn xgboost shap scikit-learn scipy
streamlit run app.py
```

Version floors implied by the code: `scikit-learn >= 1.4` (for `root_mean_squared_error`) and `xgboost >= 2.0` (for `reg:quantileerror`).

## Hardcoded Configuration

These live in `app.py` and to be customized according to the user's needs.

| Item | Location | Current value |
| --- | --- | --- |
| Weather coordinates | `get_gaarden_weather` | 54.313, 10.147 (Gaarden-Ost, Kiel) |
| HDD base temperature | `train_forecast_models` | 15 °C |
| Renovation period | `train_forecast_models` | 2024-08-19 to 2024-09-04 |
| Past away periods | `train_forecast_models` | 2024-06-08 to 2024-06-17 and 2025-03-13 to 2025-05-01 |
| Train/test split | `train_forecast_models` | 80/20, chronological |
| Search budget | `train_forecast_models` | 35 random-search iterations per model |
| Cache lifetime | both `@st.cache_data` | 3600 s |

## Known limitations

These affect how far the numbers generated by the model can be trusted.

1. **The target is partly synthetic.** Interval consumption is split across days using temperature-based weights, and temperature is also a model feature. The model can therefore learn the weighting scheme itself. Test metrics measure agreement with the disaggregated series, not with true daily usage, which was never observed.
2. **Future weather is a climatological proxy.** Forecast days use the historical mean temperature for that day of year. Weather uncertainty is not in the interval, so real coverage in an unusually warm or cold month can be lower than the nominal 90%.
3. **Small, single-household data.** Meter readings are sparse and the test set is the final 20% of days. Metrics and the coverage number carry wide uncertainty and cover one season mix at most.
4. **Away and renovation flags are hand-labeled.** The model can only learn the effect of an away period from the two past examples. `is_renovation_period` is always 0 in the future. This is by design, as the *renovation* is a much rarer event than the pre-planned away periods.  
5. **Quantile models are independent.** The lower and upper models are tuned separately, so crossing is possible per day. The monthly aggregation clips bounds around the point forecast to keep the chart coherent.
6. **Retraining happens inside the web request** on first load and after each refresh or cache expiry. However, this is fine for one user and slow for many.

## Possible next steps

- Replace the climatological temperature proxy with a weather forecast for the near term, and widen intervals beyond that.
- Calibrate the intervals with conformal prediction, which would give coverage guarantees that do not depend on the quantile models being well specified.
- Compare the weighted-disaggregation target against fitting directly on interval totals, to quantify the circularity in limitation 1.
- Move training out of the app into a scheduled job and load the saved model.

## Project structure

```
.
├── app.py                     # Entire application
├── README.md
└── .streamlit/
    └── secrets.toml           # Not committed
```