import pandas as pd
from sklearn.preprocessing import StandardScaler


def create_scaled_csv(input_path, output_path):
    df = pd.read_csv(input_path)
    cleaned = df.dropna().copy()
    scaler = StandardScaler()
    num_cols = [c for c in cleaned.columns if c != "timestamp"]
    cleaned[num_cols] = scaler.fit_transform(cleaned[num_cols])
    cleaned.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    create_scaled_csv("data/iot_sensor_simulation.csv", "data/iot_sensor_simulation_scaled.csv")