import os
from pathlib import Path

import cv2
from ultralytics import YOLO

MODEL_PATH = Path(__file__).resolve().parent / "yolov8n.pt"
_MODEL = None
PERSON_CLASS_ID = 0
PERSON_CONF_THRESHOLD = float(os.getenv("YOLO_PERSON_CONF_THRESHOLD", "0.6"))


def _get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = YOLO(str(MODEL_PATH))
    return _MODEL


def process_frame(frame):
    model = _get_model()
    # CCTV module focuses on intrusion/person tracking, so we filter to person class
    # to avoid noisy object labels such as random tools being misclassified.
    results = model(
        frame,
        verbose=False,
        classes=[PERSON_CLASS_ID],
        conf=PERSON_CONF_THRESHOLD,
    )
    result = results[0]
    annotated = frame.copy()

    labels = []
    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0]) if box.conf is not None else 0.0
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            if isinstance(model.names, dict):
                label = model.names.get(cls_id, str(cls_id))
            else:
                label = model.names[cls_id] if 0 <= cls_id < len(model.names) else str(cls_id)
            labels.append(label)
            detections.append(
                {
                    "class_id": cls_id,
                    "label": label,
                    "confidence": conf,
                    "bbox": (x1, y1, x2, y2),
                }
            )

    # Draw only filtered person detections for CCTV mode to avoid noisy labels.
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        conf = det["confidence"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (24, 150, 255), 2)
        cv2.putText(
            annotated,
            f"Person {conf:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (24, 150, 255),
            2,
        )

    return annotated, labels, detections