import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

def train_models(df):

    df = df.copy()

    # Convert trip time from minutes to hours
    df["Trip Time Hours"] = df["Trip Time Length"] / 60

    # Electrical energy input
    df["Electrical_Energy"] = (
        df["Current"] * df["Total Voltage"] * df["Trip Time Hours"]
    )

    # Mechanical output proxy
    df["Mechanical_Output"] = df["Trip Distance"] * df["Speed"]

    # Raw efficiency
    df["Raw_Efficiency"] = df["Mechanical_Output"] / df["Electrical_Energy"]

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df["Raw_Efficiency"].fillna(df["Raw_Efficiency"].median(), inplace=True)

    # Convert to percentage & clamp
    df["Efficiency_Score"] = (df["Raw_Efficiency"] * 100).clip(10, 95)

    # ---------------- Driver behaviour clustering ----------------
    cluster_features = df[
        ["Trip Distance", "Speed", "Current", "Efficiency_Score"]
    ]

    cluster_scaled = StandardScaler().fit_transform(cluster_features)

    kmeans = KMeans(n_clusters=3, random_state=42)
    df["Driver_Label"] = kmeans.fit_predict(cluster_scaled)

    # ---------------- ML Energy Prediction ----------------
    feature_cols = [
        "Trip Distance",
        "Speed",
        "Current",
        "Total Voltage",
        "Trip Time Hours",
        "Maximum Cell Temperature of Battery",
        "Minimum Cell Temperature of Battery",
        "Efficiency_Score"
    ]

    X = df[feature_cols]
    y = df["Trip Energy Consumption"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = GradientBoostingRegressor(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=4,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model, kmeans, feature_cols, df
