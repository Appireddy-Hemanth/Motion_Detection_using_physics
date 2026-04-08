import io

import pandas as pd

import ai_assistant


def _sample_df():
	csv = "a,b,c\n1,2,3\n4,5,6\n7,8,9"
	return pd.read_csv(io.StringIO(csv))


def test_dataset_insights_basic_fields():
	df = _sample_df()
	insights = ai_assistant.dataset_insights(df)
	assert insights["rows"] == 3
	assert insights["columns"] == 3
	assert isinstance(insights["missing"], dict)
	assert isinstance(insights["correlation"], dict)


def test_analyze_query_columns_and_mean():
	df = _sample_df()
	columns_result = ai_assistant.analyze_query(df, "columns")
	mean_result = ai_assistant.analyze_query(df, "mean")
	assert "Columns:" in columns_result
	assert "a" in columns_result and "b" in columns_result and "c" in columns_result
	assert list(mean_result.index) == ["a", "b", "c"]


def test_analyze_query_plot_returns_tuple():
	df = _sample_df()
	res = ai_assistant.analyze_query(df, "plot a")
	assert isinstance(res, tuple)
	assert res[0] == "plot"
