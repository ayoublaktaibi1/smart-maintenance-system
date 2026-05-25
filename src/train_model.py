import time
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def train_and_measure(csv_path, model_path):
    df = pd.read_csv(csv_path)
    X = df[["temperature", "vibration", "pressure", "humidity"]]
    y = (
        (df["temperature"] > df["temperature"].mean() + 2 * df["temperature"].std()) |
        (df["vibration"] > df["vibration"].mean() + 2 * df["vibration"].std()) |
        (df["pressure"] > df["pressure"].mean() + 2 * df["pressure"].std())
    ).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    joblib.dump(model, model_path)
    return elapsed


if __name__ == "__main__":
    t = train_and_measure("data/iot_sensor_simulation.csv", "models/anomaly_model.pkl")
    print(f"Temps d'apprentissage: {t:.4f} secondes")