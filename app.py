import streamlit as st
import pandas as pd
import numpy as np
import folium
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go

# ------------------------------------------------------------
# Page Setup
# ------------------------------------------------------------
st.set_page_config(page_title="US Real Estate Dashboard", layout="wide")
st.title("🏠 US Real Estate Asset Dashboard")

# ------------------------------------------------------------
# Cache Data Loading for Faster Startup
# ------------------------------------------------------------
@st.cache_data
def load_excel(file_name: str) -> pd.DataFrame:
    return pd.read_excel(file_name)

@st.cache_data
def load_csv(file_name: str) -> pd.DataFrame:
    return pd.read_csv(file_name)

def to_num(df: pd.DataFrame, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def fmt_money(x):
    try:
        v = float(x)
        if np.isnan(v):
            return "N/A"
        return f"${v:,.0f}"
    except Exception:
        return "N/A"

# ------------------------------------------------------------
# Load Data
# ------------------------------------------------------------
file_name = "assets_with_model_predictions.xlsx"
pred_file = "predictions.csv"

try:
    df = load_excel(file_name)
except Exception as e:
    st.error(f"❌ Error reading {file_name}: {e}")
    st.stop()

try:
    pred_df = load_csv(pred_file)
except Exception as e:
    st.error(f"❌ Error reading {pred_file}: {e}")
    st.stop()

# ------------------------------------------------------------
# Validate Required Columns (main df)
# ------------------------------------------------------------
required_columns = [
    "real property asset name", "zip code", "price_latest",
    "City", "State", "latitude", "longitude",
    "building status", "real property asset type", "predicted_price_model"
]
missing_cols = [col for col in required_columns if col not in df.columns]
if missing_cols:
    st.error(f"❌ Missing columns in dataset: {missing_cols}")
    st.write("✅ Columns found in file:", list(df.columns))
    st.stop()

# Validate predictions file
pred_req = {"latitude", "longitude", "Estimated_Price"}
if not pred_req.issubset(set(pred_df.columns)):
    st.error("❌ Predictions CSV must include 'latitude', 'longitude', and 'Estimated_Price' columns.")
    st.write("✅ Columns found in predictions:", list(pred_df.columns))
    st.stop()

# ------------------------------------------------------------
# Type Coercions & Cleaning
# ------------------------------------------------------------
df = to_num(df, ["predicted_price_model", "price_latest", "building rentable square feet", "latitude", "longitude"])
pred_df = to_num(pred_df, ["Estimated_Price", "latitude", "longitude"])

# Drop rows with invalid coordinates for mapping only (keep full df for charts)
df_map = df.dropna(subset=["latitude", "longitude"]).copy()
pred_df_map = pred_df.dropna(subset=["latitude", "longitude"]).copy()

# ------------------------------------------------------------
# Create Price Bins (robust to ties)
# ------------------------------------------------------------
try:
    df["Price Bin"] = pd.qcut(
        df["predicted_price_model"],
        q=3,
        labels=["Low", "Medium", "High"],
        duplicates="drop"
    )
except Exception:
    # Fallback to equal-width bins if qcut fails (e.g., too few unique values)
    df["Price Bin"] = pd.cut(
        df["predicted_price_model"],
        bins=3,
        labels=["Low", "Medium", "High"]
    )

# ------------------------------------------------------------
# Sidebar Filters
# ------------------------------------------------------------
st.sidebar.header("🔎 Dashboard Filters")
building_values = df["building status"].dropna().unique().tolist()
asset_type_values = df["real property asset type"].dropna().unique().tolist()
price_bin_values = df["Price Bin"].dropna().unique().tolist()

building_options = st.sidebar.multiselect("Building Status", options=building_values, default=building_values)
asset_type_options = st.sidebar.multiselect("Asset Type", options=asset_type_values, default=asset_type_values)
price_bin_options = st.sidebar.multiselect("Predicted Price Category", options=price_bin_values, default=price_bin_values)

# ------------------------------------------------------------
# Filtered Data
# ------------------------------------------------------------
filtered_df = df[
    (df["building status"].isin(building_options)) &
    (df["real property asset type"].isin(asset_type_options)) &
    (df["Price Bin"].isin(price_bin_options))
].copy()

if filtered_df.empty:
    st.warning("⚠️ No records match the selected filters.")
    st.stop()

# ------------------------------------------------------------
# Dashboard KPIs
# ------------------------------------------------------------
st.subheader("📊 Dashboard Summary (Based on Filters)")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Assets", int(len(filtered_df)))

with col2:
    avg_price = pd.to_numeric(filtered_df["predicted_price_model"], errors="coerce").mean()
    st.metric("Avg Predicted Price", fmt_money(avg_price))

with col3:
    if "building rentable square feet" not in filtered_df.columns:
        filtered_df["building rentable square feet"] = 0
    total_sqft = pd.to_numeric(filtered_df["building rentable square feet"], errors="coerce").fillna(0).sum()
    st.metric("Total Rentable SqFt", f"{total_sqft:,.0f}")

# ------------------------------------------------------------
# Visual Insights
# ------------------------------------------------------------
st.subheader("📈 Visual Insights")
colA, colB, colC = st.columns(3)

# Pie Chart - Asset Type Distribution
with colA:
    if filtered_df["real property asset type"].notna().any():
        fig_pie = px.pie(
            filtered_df,
            names="real property asset type",
            title="Asset Type Distribution",
            hole=0.4
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.info("No asset type data for pie chart.")

# Heatmap - Avg Predicted Price by GSA Region (guard for missing column)
with colB:
    if "gsa region" in filtered_df.columns:
        heatmap_data = (
            filtered_df.groupby("gsa region")["predicted_price_model"]
            .mean()
            .reset_index()
            .sort_values("gsa region")
        )
        if not heatmap_data.empty:
            fig_heat = go.Figure(data=go.Heatmap(
                z=heatmap_data["predicted_price_model"],
                x=heatmap_data["gsa region"],
                y=["Avg Predicted Price"] * len(heatmap_data),
                colorscale="Viridis"
            ))
            fig_heat.update_layout(title="Avg Predicted Price by GSA Region", xaxis_title="GSA Region")
            st.plotly_chart(fig_heat, use_container_width=True)
        else:
            st.info("No data available for heatmap.")
    else:
        st.info("Column 'gsa region' not found — skipping heatmap.")

# Scatter Plot - Predicted vs Latest Price (Bubble = SqFt)
with colC:
    if "building rentable square feet" not in filtered_df.columns:
        filtered_df["building rentable square feet"] = 0
    filtered_df["building rentable square feet"] = pd.to_numeric(
        filtered_df["building rentable square feet"], errors="coerce"
    ).fillna(0)
    fig_scatter = px.scatter(
        filtered_df,
        x="price_latest",
        y="predicted_price_model",
        size="building rentable square feet",
        color="Price Bin",
        hover_name="real property asset name",
        title="Predicted vs Latest Price (Bubble = SqFt)"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

# ------------------------------------------------------------
# Extra Graph Row
# ------------------------------------------------------------
colX, colY, colZ = st.columns(3)

# Bar Chart - Top Cities by Asset Count
with colX:
    if "City" in filtered_df.columns:
        city_count = filtered_df["City"].dropna().value_counts().nlargest(10).reset_index()
        city_count.columns = ["City", "Count"]
        if not city_count.empty:
            fig_bar = px.bar(
                city_count,
                x="City",
                y="Count",
                title="Top 10 Cities by Asset Count",
                color="Count",
                color_continuous_scale="OrRd"
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("No city data to show.")
    else:
        st.info("Column 'City' not found — skipping bar chart.")

# Histogram - Distribution of Predicted Prices
with colY:
    if filtered_df["predicted_price_model"].notna().any():
        fig_hist = px.histogram(
            filtered_df,
            x="predicted_price_model",
            nbins=20,
            title="Distribution of Predicted Prices"
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.info("No predicted prices to plot.")

# Box Plot - Predicted Price by Asset Type
with colZ:
    if filtered_df["real property asset type"].notna().any() and filtered_df["predicted_price_model"].notna().any():
        fig_box = px.box(
            filtered_df,
            x="real property asset type",
            y="predicted_price_model",
            title="Price Distribution by Asset Type",
            color="real property asset type",
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        st.plotly_chart(fig_box, use_container_width=True)
    else:
        st.info("Insufficient data for box plot.")

# ------------------------------------------------------------
# Folium Map with Marker Clustering (All Data Points)
# ------------------------------------------------------------
st.subheader("🗺️ US Real Estate Asset Map (Clustered)")

if df_map.empty:
    st.info("No valid latitude/longitude rows to map.")
else:
    m = folium.Map(location=[df_map["latitude"].mean(), df_map["longitude"].mean()], zoom_start=4)
    marker_cluster = MarkerCluster().add_to(m)

    for _, row in df_map.iterrows():
        popup_text = f"""
        <b>Asset:</b> {row.get('real property asset name', 'N/A')}<br>
        <b>Status:</b> {row.get('building status', 'N/A')}<br>
        <b>Type:</b> {row.get('real property asset type', 'N/A')}<br>
        <b>Predicted Price:</b> {fmt_money(row.get('predicted_price_model'))}<br>
        <b>Zip:</b> {row.get('zip code', 'N/A')}<br>
        <b>Location:</b> {row.get('City', 'N/A')}, {row.get('State', 'N/A')}
        """
        lat, lon = row["latitude"], row["longitude"]
        if pd.notna(lat) and pd.notna(lon):
            folium.Marker(
                location=[lat, lon],
                popup=folium.Popup(popup_text, max_width=300)
            ).add_to(marker_cluster)

    st_folium(m, width=1200, height=700)

# ------------------------------------------------------------
# Predictions Map with Marker Clustering
# ------------------------------------------------------------
st.subheader("🗺️ Estimated Price Map (From Model Predictions)")

if pred_df_map.empty:
    st.info("No valid prediction latitude/longitude rows to map.")
else:
    map_pred = folium.Map(location=[pred_df_map["latitude"].mean(), pred_df_map["longitude"].mean()], zoom_start=4)
    marker_cluster_pred = MarkerCluster().add_to(map_pred)

    for _, row in pred_df_map.iterrows():
        popup_text = f"""
        <b>Asset:</b> {row.get('real property asset name', 'N/A')}<br>
        <b>Estimated Price:</b> {fmt_money(row.get('Estimated_Price'))}<br>
        <b>Latitude:</b> {row.get('latitude', 'N/A')}<br>
        <b>Longitude:</b> {row.get('longitude', 'N/A')}
        """
        lat, lon = row["latitude"], row["longitude"]
        if pd.notna(lat) and pd.notna(lon):
            folium.Marker(
                location=[lat, lon],
                popup=folium.Popup(popup_text, max_width=300)
            ).add_to(marker_cluster_pred)

    st_folium(map_pred, width=1200, height=700)
