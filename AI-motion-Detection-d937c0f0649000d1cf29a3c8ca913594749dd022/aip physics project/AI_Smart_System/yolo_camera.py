"""
YOLOv8 Real-Time Object Detection (Webcam)

- Detects person, car, animals, etc.
- Displays bounding boxes
- Logs detection timestamps
- Saves stats for Streamlit
"""

import cv2
from ultralytics import YOLO
from datetime import datetime


def run_yolo_camera(output_log="motion_times.txt"):

    # Load YOLOv8 model (lightweight)
    model = YOLO("yolov8n.pt")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam")
        return None

    frames = 0
    events = 0
    detection_log = []

    print("\nYOLO Detection Started")
    print("Press 'q' or 's' to stop\n")

    while True:

        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)[0]

        detected = False

        # Draw detections
        for box in results.boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = model.names[cls]

            if conf > 0.5:
                detected = True

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"{label} {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

        # Status text
        status = "Object Detected" if detected else "No Object"

        cv2.putText(
            frame,
            status,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )

        frames += 1

        if detected:
            events += 1
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            detection_log.append(timestamp)
            print(f"Detected at {timestamp}")

        cv2.imshow("YOLOv8 Smart Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == ord("s"):
            print("Stopping camera")
            break

    cap.release()
    cv2.destroyAllWindows()

    # Save timestamps
    with open(output_log, "w") as f:
        for t in detection_log:
            f.write(t + "\n")

    # Accuracy
    accuracy = events / frames if frames else 0

    print("\n========== YOLO Detection Summary ==========")
    print(f"Frames processed      : {frames}")
    print(f"Detection events      : {events}")
    print(f"Detection accuracy    : {accuracy:.2%}")
    print("Model Used            : YOLOv8")
    print("==========================================\n")

    return {
        "frames": frames,
        "events": events,
        "accuracy": accuracy,
    }


if __name__ == "__main__":
    run_yolo_camera()