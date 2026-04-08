from pathlib import Path

import pytest


def test_yolo_model_loads():
	ultralytics = pytest.importorskip("ultralytics")
	model_path = Path(__file__).with_name("yolov8n.pt")
	assert model_path.exists(), "yolov8n.pt model file is missing"
	model = ultralytics.YOLO(str(model_path))
	assert model is not None