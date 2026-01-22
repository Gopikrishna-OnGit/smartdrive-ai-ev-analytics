import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from model import train_models
from ai_engine import ai_reasoning_engine

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="SmartDrive AI",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ SmartDrive AI – EV Analytics Dashboard")
st.caption("Dynamic Powertrain Intelligence System")

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    return pd.read_csv(
        "Electric Vehicle Trip Energy Consumption Data.csv"
    )

df_raw = load_data()
model, kmeans, feature_cols, df = train_models(df_raw)

driver_map = {0: "Eco", 1: "Normal", 2: "Aggressive"}
df["Driver_Type"] = df["Driver_Label"].map(driver_map)

# ---------------- SIDEBAR INPUT ----------------
st.sidebar.header("🚗 Trip Simulation")

distance = st.sidebar.slider("Trip Distance (km)", 1, 300, 20)
speed = st.sidebar.slider("Speed (km/h)", 10, 150, 50)
current = st.sidebar.slider("Current (A)", 5, 200, 40)
voltage = st.sidebar.slider("Voltage (V)", 200, 450, 350)
time_min = st.sidebar.slider("Trip Time (minutes)", 5, 240, 30)
temp_max = st.sidebar.slider("Max Battery Temp (°C)", 20, 60, 35)
temp_min = st.sidebar.slider("Min Battery Temp (°C)", 10, 50, 30)

time_hr = time_min / 60

# ---------------- REAL-TIME CALCULATION ----------------
electrical_energy = current * voltage * time_hr
mechanical_output = distance * speed

raw_eff = mechanical_output / electrical_energy if electrical_energy != 0 else 0
eff_score = (raw_eff * 100)
eff_score = max(10, min(eff_score, 95))

driver_cluster = kmeans.predict(
    [[distance, speed, current, eff_score]]
)[0]
driver_type = driver_map[driver_cluster]

input_df = pd.DataFrame([[
    distance, speed, current, voltage,
    time_hr, temp_max, temp_min, eff_score
]], columns=feature_cols)

pred_energy = model.predict(input_df)[0]

ai_exp, ai_rec = ai_reasoning_engine(
    eff_score, speed, current, temp_max, driver_type
)

# ---------------- KPI CARDS ----------------
c1, c2, c3, c4 = st.columns(4)

c1.metric("⚡ Efficiency Score", f"{eff_score:.1f} / 100")
c2.metric("🚗 Driver Type", driver_type)
c3.metric("🔋 Predicted Energy", f"{pred_energy:.2f}")
c4.metric("📈 Speed (km/h)", speed)

# ---------------- GAUGE ----------------
fig_gauge = go.Figure(go.Indicator(
    mode="gauge+number",
    value=eff_score,
    title={"text": "Powertrain Efficiency"},
    gauge={
        "axis": {"range": [0, 100]},
        "steps": [
            {"range": [0, 40], "color": "#ef4444"},
            {"range": [40, 70], "color": "#facc15"},
            {"range": [70, 100], "color": "#22c55e"}
        ]
    }
))

st.plotly_chart(
    fig_gauge,
    use_container_width=True,
    key="efficiency_gauge"
)

# ---------------- AI PANEL ----------------
st.subheader("🧠 AI Analysis")
st.info(ai_exp)

st.subheader("🤖 AI Recommendation")
st.success(ai_rec)

# ---------------- ANALYTICS DASHBOARD ----------------
st.markdown("---")
st.header("📊 Analytics Dashboard")

# Bar chart
driver_count = df["Driver_Type"].value_counts().reset_index()
driver_count.columns = ["Driver_Type", "Count"]

fig_bar = px.bar(
    driver_count,
    x="Driver_Type",
    y="Count",
    color="Driver_Type",
    title="Driver Behaviour Distribution"
)

st.plotly_chart(
    fig_bar,
    use_container_width=True,
    key="driver_bar"
)

# Box plot
fig_box = px.box(
    df,
    x="Driver_Type",
    y="Efficiency_Score",
    title="Efficiency vs Driver Behaviour"
)

st.plotly_chart(
    fig_box,
    use_container_width=True,
    key="efficiency_box"
)

# Line plot
fig_line = px.line(
    df.sort_values("Trip Distance"),
    x="Trip Distance",
    y="Trip Energy Consumption",
    title="Trip Distance vs Energy Consumption"
)

st.plotly_chart(
    fig_line,
    use_container_width=True,
    key="distance_energy_line"
)

# Scatter plot
fig_scatter = px.scatter(
    df,
    x="Speed",
    y="Efficiency_Score",
    color="Driver_Type",
    title="Speed vs Powertrain Efficiency"
)

st.plotly_chart(
    fig_scatter,
    use_container_width=True,
    key="speed_efficiency_scatter"
)

st.markdown("---")
st.caption("SmartDrive AI – Making EVs Smarter, Greener & More Efficient ⚡")
