from src.data_simulator import simulate_iot_data
from src.scale_data import create_scaled_csv
from src.train_model import train_and_measure
from src.config import setup_logging


def main():
    logger = setup_logging()
    df, anomalies = simulate_iot_data(n_samples=100, anomaly_rate=0.08, seed=42)
    df.to_csv("data/iot_sensor_simulation.csv", index=False)
    logger.info(f"CSV généré: {len(df)} lignes")
    logger.info(f"Anomalies: {list(map(int, anomalies))}")

    create_scaled_csv("data/iot_sensor_simulation.csv", "data/iot_sensor_simulation_scaled.csv")
    logger.info("CSV normalisé généré")

    elapsed = train_and_measure("data/iot_sensor_simulation.csv", "models/anomaly_model.pkl")
    logger.info(f"Temps d'apprentissage: {elapsed:.4f} secondes")


if __name__ == "__main__":
    main()