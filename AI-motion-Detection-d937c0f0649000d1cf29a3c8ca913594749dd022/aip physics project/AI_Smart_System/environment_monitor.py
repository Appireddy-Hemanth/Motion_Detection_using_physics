"""Environmental monitoring and anomaly detection"""

import os

# Force a non-interactive backend for headless/test environments unless the
# user explicitly configured one via MPLBACKEND.
os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest


def load_environment_data(path="datasets/environment.csv"):

    # allow callers to pass a file-like object (e.g. Streamlit UploadedFile)
    if hasattr(path, "read"):
        df = pd.read_csv(path)
    else:
        if not os.path.isabs(path):
            base = os.path.dirname(__file__)
            path = os.path.join(base, path)

        if not os.path.exists(path):
            raise FileNotFoundError(f"Environment data file not found: {path}")

        df = pd.read_csv(path)

    if df.empty or len(df.columns) == 0:
        raise ValueError("Environment file is empty or could not be parsed")

    # clean column names
    df.columns = df.columns.str.strip()

    # detect timestamp column
    date_col = None
    for col in df.columns:
        if col.lower() in ("timestamp", "date", "time"):
            date_col = col
            break

    if date_col is not None:

        df[date_col] = pd.to_datetime(
            df[date_col],
            format="mixed",
            errors="coerce",
            dayfirst=False,
        )

        if df[date_col].isna().any():
            bad = df[df[date_col].isna()]
            print("Warning: dropped rows with unparseable timestamps:")
            print(bad.head())
            df = df.dropna(subset=[date_col])

        if date_col != "timestamp":
            df = df.rename(columns={date_col: "timestamp"})

    else:
        raise ValueError("No date/timestamp column found in environment data")

    # ---- Air Quality Column Handling ----

    # rename common variants
    if "air_quality_index" in df.columns and "air_quality" not in df.columns:
        df = df.rename(columns={"air_quality_index": "air_quality"})

    if "air_quality" not in df.columns:
        lowered = {c.lower().strip(): c for c in df.columns}

        for variant in ("aqi", "air quality", "airquality"):
            if variant in lowered:
                df = df.rename(columns={lowered[variant]: "air_quality"})
                break

    # if still missing but CO2 exists → use CO2 as proxy
    if "air_quality" not in df.columns and "CO2" in df.columns:
        df["air_quality"] = df["CO2"]
        print("Using CO2 column as air_quality proxy")

    # if still missing, compute from pollutant values
    if "air_quality" not in df.columns:
        pollutants = [
            c for c in df.columns
            if c.lower().strip() in ("pm2_5", "pm10", "co", "no2")
        ]

        if pollutants:
            df["air_quality"] = df[pollutants].mean(axis=1)
            print(f"Computed 'air_quality' as mean of {pollutants}")

    return df


def preprocess(df):

    df = df.dropna()
    return df


def _render_plot():

    backend = plt.get_backend().lower()

    if "agg" in backend or backend.startswith("module://"):
        plt.close()
    else:
        plt.show()


def visualize(df):

    required = ["timestamp", "temperature", "humidity", "air_quality"]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"Cannot visualize data, missing columns: {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    plt.figure(figsize=(10, 6))

    plt.plot(df["timestamp"], df["temperature"], label="Temperature")
    plt.plot(df["timestamp"], df["humidity"], label="Humidity")
    plt.plot(df["timestamp"], df["air_quality"], label="Air Quality")

    plt.legend()

    plt.title("Environmental Trends")
    plt.xlabel("Time")
    plt.ylabel("Value")

    plt.tight_layout()

    _render_plot()


def detect_anomalies(df):

    required = ["temperature", "humidity", "air_quality"]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"Cannot detect anomalies, missing columns: {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    # ensure numeric values
    features = df[required].astype(float)

    model = IsolationForest(contamination=0.1, random_state=42)

    df["anomaly"] = model.fit_predict(features)

    anomalous = df[df["anomaly"] == -1]

    return anomalous


def run_monitor(path_or_df="datasets/environment.csv"):

    if isinstance(path_or_df, pd.DataFrame):
        df = path_or_df.copy()
    else:
        df = load_environment_data(path_or_df)

    df = preprocess(df)

    if isinstance(path_or_df, str):
        print(f"Loaded environment data from: {path_or_df}")

    print("Data loaded:")
    print(df.head())

    print("Columns:", list(df.columns))

    for col in ["temperature", "humidity", "air_quality"]:
        if col not in df.columns:
            raise ValueError(
                f"Required column '{col}' not found in data."
                " Please check your input file."
            )

    visualize(df)

    anomalies = detect_anomalies(df)

    print("Detected anomalies:")
    print(anomalies)

    total = len(df)

    acc = (total - len(anomalies)) / total if total else 0

    print(f"Data accuracy (non-anomalies): {acc:.2%}")

    return {
        "total": total,
        "anomalies": len(anomalies),
        "accuracy": acc,
    }


if __name__ == "__main__":
    run_monitor()
