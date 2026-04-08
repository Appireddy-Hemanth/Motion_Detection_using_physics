import io

from environment_monitor import load_environment_data, run_monitor
from energy_prediction import load_energy_data, run_prediction
from predictive_maintenance import load_sensor_data, run_maintenance


def test_environment_monitor_returns_metrics_dict():
	csv = "timestamp,temperature,humidity,air_quality\n2026-01-01 00:00,20,30,50"
	df = load_environment_data(io.StringIO(csv))
	result = run_monitor(df)
	assert set(result.keys()) == {"total", "anomalies", "accuracy"}
	assert result["total"] == 1


def test_energy_prediction_returns_score():
	csv = "timestamp,energy_usage\n2026-01-01 00:00,100"
	df = load_energy_data(io.StringIO(csv))
	result = run_prediction(df)
	assert "score" in result
	assert isinstance(result["score"], float)


def test_maintenance_returns_accuracy():
	csv = (
		"timestamp,vibration,temperature,failure\n"
		"2026-01-01 00:00,0.1,35,0\n"
		"2026-01-01 01:00,0.2,40,1"
	)
	df = load_sensor_data(io.StringIO(csv))
	result = run_maintenance(df)
	assert "accuracy" in result
	assert isinstance(result["accuracy"], float)
