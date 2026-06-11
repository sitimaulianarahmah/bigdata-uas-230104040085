import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

from pyspark.sql import SparkSession

st.set_page_config(
    page_title="Smart Energy Analytics",
    layout="wide"
)

spark = SparkSession.builder \
    .appName("Dashboard") \
    .getOrCreate()

df = spark.read.parquet(
    "data/energy_sensor.parquet"
)

pdf = df.toPandas()

# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("Filter Sektor")

selected_sector = st.sidebar.selectbox(
    "Pilih Sektor",
    pdf["sector"].unique()
)

filtered_df = pdf[
    pdf["sector"] == selected_sector
]

# ==================================================
# JUDUL
# ==================================================

st.title("⚡ Smart Energy Consumption Analytics")

st.markdown("---")

# ==================================================
# KPI
# ==================================================

col1, col2, col3 = st.columns(3)

total_energy = filtered_df["power_usage"].sum()
avg_energy = filtered_df["power_usage"].mean()
max_energy = filtered_df["power_usage"].max()

col1.metric(
    "Total Konsumsi",
    f"{total_energy:,.0f} kWh"
)

col2.metric(
    "Rata-rata",
    f"{avg_energy:,.0f} kWh"
)

col3.metric(
    "Maksimum",
    f"{max_energy:,.0f} kWh"
)

# ==================================================
# GRAFIK LINE
# ==================================================

st.subheader("Grafik Konsumsi Energi")

fig_line = px.line(
    filtered_df,
    x="timestamp",
    y="power_usage",
    title="Trend Konsumsi Energi"
)

st.plotly_chart(
    fig_line,
    use_container_width=True
)

# ==================================================
# BAR CHART
# ==================================================

st.subheader("Total Konsumsi per Sektor")

sector_total = pdf.groupby(
    "sector"
)["power_usage"].sum().reset_index()

fig_bar = px.bar(
    sector_total,
    x="sector",
    y="power_usage"
)

st.plotly_chart(
    fig_bar,
    use_container_width=True
)

# ==================================================
# MACHINE LEARNING
# ==================================================

model = joblib.load(
    "energy_model.pkl"
)

st.subheader("Prediksi Konsumsi Energi")

jam = st.slider(
    "Pilih Jam",
    0,
    23,
    12
)

prediksi = model.predict([[jam]])[0]

st.success(
    f"Prediksi konsumsi energi pada jam {jam}: {prediksi:.2f} kWh"
)