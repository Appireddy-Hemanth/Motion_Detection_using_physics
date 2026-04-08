from ultralytics import YOLO
import datetime

# Load model
model = YOLO("yolov8n.pt")

def detect_objects(image):
    results = model(image)

    annotated_frame = results[0].plot()

    # Get labels
    labels = []
    if results[0].boxes is not None:
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            labels.append(label)

    return annotated_frame, labels