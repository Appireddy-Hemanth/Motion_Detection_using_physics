import environment_monitor as em


def test_load_environment_default_file():
	df = em.load_environment_data("datasets/environment_data.csv")
	assert not df.empty
	assert "timestamp" in df.columns
