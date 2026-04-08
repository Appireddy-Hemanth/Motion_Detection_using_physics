import cv2
import os

# Load trained model
recognizer = cv2.face.LBPHFaceRecognizer_create()

MODEL_PATH = "face_model.yml"
LABELS_PATH = "labels.txt"

labels = {}

if os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH):
    recognizer.read(MODEL_PATH)

    with open(LABELS_PATH, "r") as f:
        for line in f:
            id_, name = line.strip().split(",")
            labels[int(id_)] = name

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def recognize_faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    results = []

    for (x, y, w, h) in faces:
        face = gray[y : y + h, x : x + w]

        label = "Unknown"
        confidence = 100

        if len(labels) > 0:
            id_, conf = recognizer.predict(face)
            confidence = conf

            if conf < 70:
                label = labels.get(id_, "Unknown")

        results.append((x, y, w, h, label, confidence))

    return results