
"""
Streamlit Dashboard: End-to-End Sales Forecasting & Demand Intelligence System

How to run locally:
    streamlit run app.py

Expected files in the same folder:
    train.csv
    artifacts/model_comparison.csv
    artifacts/forecast_outputs.csv
    artifacts/segment_forecasts.csv
    artifacts/anomalies.csv
    artifacts/demand_segments.csv

Run analysis.ipynb first to generate the artifacts used by this dashboard.
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    from sklearn.ensemble import RandomForestRegressor
    XGBOOST_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

st.set_page_config(
    page_title="Sales Forecasting & Demand Intelligence",
    page_icon="📊",
    layout="wide"
)

st.title("End-to-End Sales Forecasting & Demand Intelligence System")
st.caption("Retail demand forecasting, anomaly detection, and product demand segmentation dashboard")


def season_from_month(month: int) -> str:
    if month in [12, 1, 2]:
        return "Winter"
    if month in [3, 4, 5]:
        return "Spring"
    if month in [6, 7, 8]:
        return "Summer"
    return "Autumn"


@st.cache_data(show_spinner=False)
def load_train_data() -> pd.DataFrame:
    train_path = BASE_DIR / "train.csv"
    if not train_path.exists():
        st.error("Missing train.csv. Add the Kaggle Superstore train.csv file to this project folder, then rerun the app.")
        st.stop()
    df = pd.read_csv(train_path, encoding="latin1")
    df.columns = df.columns.str.strip()
    for col in ["Order Date", "Ship Date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", dayfirst=False)
    df = df.dropna(subset=["Order Date", "Sales"])
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["Month_Name"] = df["Order Date"].dt.month_name()
    df["Week_Number"] = df["Order Date"].dt.isocalendar().week.astype(int)
    df["Day_of_Week"] = df["Order Date"].dt.day_name()
    df["Quarter"] = df["Order Date"].dt.quarter
    df["Season"] = df["Month"].apply(season_from_month)
    return df


@st.cache_data(show_spinner=False)
def monthly_sales(df: pd.DataFrame, filter_col=None, filter_value=None) -> pd.DataFrame:
    temp = df.copy()
    if filter_col and filter_value and filter_value != "All":
        temp = temp[temp[filter_col] == filter_value]
    out = temp.set_index("Order Date").resample("MS")["Sales"].sum().reset_index()
    out.columns = ["Date", "Sales"]
    return out


def make_lag_features(monthly_df: pd.DataFrame) -> pd.DataFrame:
    data = monthly_df.copy().sort_values("Date")
    data["Lag_1"] = data["Sales"].shift(1)
    data["Lag_2"] = data["Sales"].shift(2)
    data["Lag_3"] = data["Sales"].shift(3)
    data["Rolling_Mean_3"] = data["Sales"].shift(1).rolling(3).mean()
    data["Month"] = data["Date"].dt.month
    data["Quarter"] = data["Date"].dt.quarter
    data["Season_Code"] = data["Month"].apply(lambda m: {"Winter":0,"Spring":1,"Summer":2,"Autumn":3}[season_from_month(m)])
    return data.dropna()

def fit_predict_xgb(monthly_df: pd.DataFrame, horizon: int = 3):
    data = make_lag_features(monthly_df)
    if len(data) < 8:
        return pd.DataFrame(), {"MAE": np.nan, "RMSE": np.nan}
    features = ["Lag_1", "Lag_2", "Lag_3", "Rolling_Mean_3", "Month", "Quarter", "Season_Code"]
    test_n = min(3, max(1, len(data)//5))
    train, test = data.iloc[:-test_n], data.iloc[-test_n:]
    if XGBOOST_AVAILABLE:
        model = XGBRegressor(n_estimators=250, learning_rate=0.05, max_depth=3, random_state=42, objective="reg:squarederror")
    else:
        model = RandomForestRegressor(n_estimators=250, random_state=42)
    model.fit(train[features], train["Sales"])
    test_pred = model.predict(test[features])
    mae = mean_absolute_error(test["Sales"], test_pred)
    rmse = mean_squared_error(test["Sales"], test_pred, squared=False)
    # Refit on all available data, then recursive forecast.
    model.fit(data[features], data["Sales"])
    history = monthly_df.copy().sort_values("Date")
    forecasts = []
    for _ in range(horizon):
        next_date = history["Date"].max() + pd.offsets.MonthBegin(1)
        last_sales = history["Sales"].tolist()
        row = pd.DataFrame([{
            "Lag_1": last_sales[-1],
            "Lag_2": last_sales[-2],
            "Lag_3": last_sales[-3],
            "Rolling_Mean_3": np.mean(last_sales[-3:]),
            "Month": next_date.month,
            "Quarter": next_date.quarter,
            "Season_Code": {"Winter":0,"Spring":1,"Summer":2,"Autumn":3}[season_from_month(next_date.month)]
        }])
        yhat = float(model.predict(row[features])[0])
        forecasts.append({"Date": next_date, "Forecast": max(yhat, 0)})
        history = pd.concat([history, pd.DataFrame({"Date": [next_date], "Sales": [yhat]})], ignore_index=True)
    return pd.DataFrame(forecasts), {"MAE": mae, "RMSE": rmse}


@st.cache_data(show_spinner=False)
def get_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    path = ARTIFACT_DIR / "anomalies.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["Week"])
    weekly = df.set_index("Order Date").resample("W-MON")["Sales"].sum().reset_index()
    weekly.columns = ["Week", "Sales"]
    weekly["Rolling_Mean_4"] = weekly["Sales"].rolling(4, min_periods=1).mean()
    weekly["Rolling_Std_4"] = weekly["Sales"].rolling(4, min_periods=1).std().fillna(0)
    weekly["Month"] = weekly["Week"].dt.month
    weekly["Week_Number"] = weekly["Week"].dt.isocalendar().week.astype(int)
    features = weekly[["Sales", "Rolling_Mean_4", "Rolling_Std_4", "Month", "Week_Number"]]
    iso = IsolationForest(contamination=0.08, random_state=42)
    weekly["IsolationForest_Anomaly"] = iso.fit_predict(features) == -1
    z = (weekly["Sales"] - weekly["Rolling_Mean_4"]) / weekly["Rolling_Std_4"].replace(0, np.nan)
    weekly["ZScore"] = z.fillna(0)
    weekly["ZScore_Anomaly"] = weekly["ZScore"].abs() > 2
    return weekly


@st.cache_data(show_spinner=False)
def get_segments(df: pd.DataFrame) -> pd.DataFrame:
    path = ARTIFACT_DIR / "demand_segments.csv"
    if path.exists():
        return pd.read_csv(path)
    sub = df.copy()
    sub["Order Count"] = 1
    if "Quantity" not in sub.columns:
        sub["Quantity"] = 1
    monthly = sub.groupby(["Sub-Category", "Year", "Month"], as_index=False).agg(Sales=("Sales", "sum"), Quantity=("Quantity", "sum"))
    annual = sub.groupby(["Sub-Category", "Year"], as_index=False)["Sales"].sum()
    growth = []
    for sc, g in annual.groupby("Sub-Category"):
        g = g.sort_values("Year")
        first, last = g["Sales"].iloc[0], g["Sales"].iloc[-1]
        growth.append((sc, (last - first) / first if first else 0))
    growth = pd.DataFrame(growth, columns=["Sub-Category", "YoY_Growth_Rate"])
    features = sub.groupby("Sub-Category", as_index=False).agg(
        Total_Sales=("Sales", "sum"),
        Total_Quantity=("Quantity", "sum"),
        Average_Order_Value=("Sales", "mean")
    ).merge(monthly.groupby("Sub-Category", as_index=False).agg(Sales_Volatility=("Sales", "std")), on="Sub-Category", how="left")\
     .merge(growth, on="Sub-Category", how="left").fillna(0)
    cols = ["Total_Sales", "Total_Quantity", "Average_Order_Value", "Sales_Volatility", "YoY_Growth_Rate"]
    scaler = StandardScaler()
    X = scaler.fit_transform(features[cols])
    k = min(4, max(2, len(features)-1))
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    features["Cluster"] = km.fit_predict(X)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    features["PCA1"] = coords[:, 0]
    features["PCA2"] = coords[:, 1]
    # Assign readable labels by cluster profile.
    labels = {}
    med_sales = features["Total_Sales"].median()
    med_vol = features["Sales_Volatility"].median()
    for c, g in features.groupby("Cluster"):
        sales = g["Total_Sales"].mean()
        growth = g["YoY_Growth_Rate"].mean()
        vol = g["Sales_Volatility"].mean()
        if sales >= med_sales and vol <= med_vol:
            label = "High Volume, Stable Demand"
        elif growth > 0.15:
            label = "Growing Demand"
        elif growth < -0.10:
            label = "Declining Demand"
        else:
            label = "Low Volume, High Volatility"
        labels[c] = label
    features["Demand_Cluster_Label"] = features["Cluster"].map(labels)
    return features


df = load_train_data()
page = st.sidebar.radio(
    "Select page",
    ["Sales Overview Dashboard", "Forecast Explorer", "Anomaly Report", "Product Demand Segments"]
)

if page == "Sales Overview Dashboard":
    st.header("Page 1 — Sales Overview Dashboard")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Sales", f"${df['Sales'].sum():,.0f}")
    c2.metric("Orders", f"{len(df):,}")
    c3.metric("Date Range", f"{df['Order Date'].min().date()} to {df['Order Date'].max().date()}")

    yearly = df.groupby("Year", as_index=False)["Sales"].sum()
    st.plotly_chart(px.bar(yearly, x="Year", y="Sales", title="Total Sales by Year", text_auto='.2s'), use_container_width=True)

    monthly = monthly_sales(df)
    st.plotly_chart(px.line(monthly, x="Date", y="Sales", markers=True, title="Monthly Sales Trend"), use_container_width=True)

    col1, col2 = st.columns(2)
    region_filter = col1.multiselect("Region filter", sorted(df["Region"].dropna().unique()), default=sorted(df["Region"].dropna().unique()))
    category_filter = col2.multiselect("Category filter", sorted(df["Category"].dropna().unique()), default=sorted(df["Category"].dropna().unique()))
    filtered = df[df["Region"].isin(region_filter) & df["Category"].isin(category_filter)]
    st.plotly_chart(px.sunburst(filtered, path=["Region", "Category"], values="Sales", title="Sales by Region and Category"), use_container_width=True)

elif page == "Forecast Explorer":
    st.header("Page 2 — Forecast Explorer")
    mode = st.selectbox("Select segment type", ["All", "Category", "Region"])
    if mode == "Category":
        value = st.selectbox("Category", sorted(df["Category"].dropna().unique()))
        mdf = monthly_sales(df, "Category", value)
        title = f"Forecast for category: {value}"
    elif mode == "Region":
        value = st.selectbox("Region", sorted(df["Region"].dropna().unique()))
        mdf = monthly_sales(df, "Region", value)
        title = f"Forecast for region: {value}"
    else:
        value = "All"
        mdf = monthly_sales(df)
        title = "Forecast for all sales"
    horizon = st.slider("Forecast horizon in months", 1, 3, 3)
    forecast, metrics = fit_predict_xgb(mdf, horizon=horizon)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=mdf["Date"], y=mdf["Sales"], mode="lines+markers", name="Actual Sales"))
    if not forecast.empty:
        fig.add_trace(go.Scatter(x=forecast["Date"], y=forecast["Forecast"], mode="lines+markers", name="Forecast"))
    fig.update_layout(title=title, xaxis_title="Month", yaxis_title="Sales")
    st.plotly_chart(fig, use_container_width=True)
    c1, c2 = st.columns(2)
    c1.metric("MAE", "Not enough data" if pd.isna(metrics["MAE"]) else f"${metrics['MAE']:,.0f}")
    c2.metric("RMSE", "Not enough data" if pd.isna(metrics["RMSE"]) else f"${metrics['RMSE']:,.0f}")
    st.dataframe(forecast, use_container_width=True)

elif page == "Anomaly Report":
    st.header("Page 3 — Anomaly Report")
    anomalies = get_anomalies(df)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=anomalies["Week"], y=anomalies["Sales"], mode="lines", name="Weekly Sales"))
    iso_points = anomalies[anomalies["IsolationForest_Anomaly"]]
    z_points = anomalies[anomalies["ZScore_Anomaly"]]
    fig.add_trace(go.Scatter(x=iso_points["Week"], y=iso_points["Sales"], mode="markers", marker=dict(size=10, color="red"), name="Isolation Forest"))
    fig.add_trace(go.Scatter(x=z_points["Week"], y=z_points["Sales"], mode="markers", marker=dict(size=9, color="orange", symbol="x"), name="Z-Score"))
    fig.update_layout(title="Detected Weekly Sales Anomalies", xaxis_title="Week", yaxis_title="Sales")
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Detected anomaly dates")
    st.dataframe(anomalies[anomalies["IsolationForest_Anomaly"] | anomalies["ZScore_Anomaly"]][["Week", "Sales", "IsolationForest_Anomaly", "ZScore_Anomaly", "ZScore"]], use_container_width=True)

elif page == "Product Demand Segments":
    st.header("Page 4 — Product Demand Segments")
    segments = get_segments(df)
    st.plotly_chart(px.scatter(
        segments, x="PCA1", y="PCA2", color="Demand_Cluster_Label", hover_name="Sub-Category",
        size="Total_Sales", title="Product Demand Segments using K-Means and PCA"
    ), use_container_width=True)
    st.dataframe(segments.sort_values(["Demand_Cluster_Label", "Total_Sales"], ascending=[True, False]), use_container_width=True)
