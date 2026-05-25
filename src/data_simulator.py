import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_sensor_data(n_samples=200, seed=42):
    np.random.seed(seed)
    timestamps = [datetime.now() - timedelta(minutes=i) for i in range(n_samples)][::-1]
    return pd.DataFrame({
        "timestamp": timestamps,
        "temperature": np.random.normal(35, 2, n_samples),
        "vibration": np.random.normal(5, 1, n_samples),
        "pressure": np.random.normal(100, 5, n_samples),
        "humidity": np.random.normal(45, 3, n_samples),
    })


def inject_anomalies(df, anomaly_rate=0.05, seed=42):
    np.random.seed(seed)
    df = df.copy()
    n = max(1, int(len(df) * anomaly_rate))
    idx = np.random.choice(df.index, n, replace=False)
    df.loc[idx, "temperature"] += np.random.uniform(10, 20, size=n)
    df.loc[idx, "vibration"] += np.random.uniform(5, 10, size=n)
    df.loc[idx, "pressure"] += np.random.uniform(15, 30, size=n)
    return df, idx


def simulate_iot_data(n_samples=200, anomaly_rate=0.05, seed=42):
    df = generate_sensor_data(n_samples=n_samples, seed=seed)
    return inject_anomalies(df, anomaly_rate=anomaly_rate, seed=seed)