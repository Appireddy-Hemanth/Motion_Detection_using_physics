import cv2
import os
import numpy as np

data_path = "faces_dataset"

faces = []
labels = []
label_map = {}
current_id = 0

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

for person in os.listdir(data_path):
    person_path = os.path.join(data_path, person)

    if not os.path.isdir(person_path):
        continue

    label_map[current_id] = person

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        img = cv2.imread(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces_rect = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces_rect:
            faces.append(gray[y : y + h, x : x + w])
            labels.append(current_id)

    current_id += 1

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(labels))
recognizer.save("face_model.yml")

with open("labels.txt", "w") as f:
    for id_, name in label_map.items():
        f.write(f"{id_},{name}\n")

print("Training complete")