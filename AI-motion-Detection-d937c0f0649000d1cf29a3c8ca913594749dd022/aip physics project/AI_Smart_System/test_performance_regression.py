import os
import time
from pathlib import Path

from energy_prediction import load_energy_data, run_prediction
from environment_monitor import load_environment_data, run_monitor
from predictive_maintenance import load_sensor_data, run_maintenance

BASE_DIR = Path(__file__).resolve().parent
DATASETS = BASE_DIR / "datasets"


def _runtime_seconds(func, *args):
    start = time.perf_counter()
    func(*args)
    return time.perf_counter() - start


def _threshold(env_name, default):
    return float(os.getenv(env_name, default))


def test_module_runtime_thresholds():
    monitor_df = load_environment_data(str(DATASETS / "environment_data.csv"))
    energy_df = load_energy_data(str(DATASETS / "energy.csv"))
    maintenance_df = load_sensor_data(str(DATASETS / "machine_sensor.csv"))

    # Warm up model imports and caches before timing.
    run_monitor(monitor_df)
    run_prediction(energy_df)
    run_maintenance(maintenance_df)

    monitor_s = _runtime_seconds(run_monitor, monitor_df)
    energy_s = _runtime_seconds(run_prediction, energy_df)
    maintenance_s = _runtime_seconds(run_maintenance, maintenance_df)

    assert monitor_s <= _threshold("PERF_MAX_MONITOR_SECONDS", "2.0")
    assert energy_s <= _threshold("PERF_MAX_ENERGY_SECONDS", "2.0")
    assert maintenance_s <= _threshold("PERF_MAX_MAINTENANCE_SECONDS", "2.0")
