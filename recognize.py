"""
Face Recognition System - Improved Recognition Module
Uses face_recognition library with MediaPipe detection for better accuracy.
"""
import cv2
import mediapipe as mp
import face_recognition
import numpy as np
import os
import time

print("Starting Hybrid Face Recognition (Cool Mode)")

# ---------- LOAD DATASET ----------
known_encodings = []
known_names = []

DATASET_PATH = "dataset"

for person in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person)
    if not os.path.isdir(person_path):
        continue

    encodings = []

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        image = face_recognition.load_image_file(img_path)
        locations = face_recognition.face_locations(image, model="hog")

        if len(locations) != 1:
            continue

        encoding = face_recognition.face_encodings(image, locations)[0]
        encodings.append(encoding)

    if encodings:
        known_encodings.append(np.mean(encodings, axis=0))
        known_names.append(person)
        print(f"Loaded {len(encodings)} images for {person}")

print("Known identities:", known_names)

# ---------- MEDIAPIPE DETECTOR ----------
mp_face = mp.solutions.face_detection
detector = mp_face.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.5
)

# ---------- CAMERA ----------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Camera not opened")
    exit()

last_name = "SCANNING"
last_color = (180, 180, 180)
last_distance = None
last_seen_time = time.time()

frame_count = 0
RECOGNIZE_EVERY = 5

print("Camera started. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = detector.process(rgb)

    frame_count += 1

    if results.detections:
        det = max(
            results.detections,
            key=lambda d: d.location_data.relative_bounding_box.width *
                          d.location_data.relative_bounding_box.height
        )

        box = det.location_data.relative_bounding_box
        x = int(box.xmin * w)
        y = int(box.ymin * h)
        bw = int(box.width * w)
        bh = int(box.height * h)

        face = frame[y:y+bh, x:x+bw]

        # ---------- RUN DEEP MODEL OCCASIONALLY ----------
        if face.size != 0 and frame_count % RECOGNIZE_EVERY == 0:
            small_face = cv2.resize(face, (0, 0), fx=0.5, fy=0.5)
            rgb_face = cv2.cvtColor(small_face, cv2.COLOR_BGR2RGB)

            encs = face_recognition.face_encodings(rgb_face)

            if encs:
                distances = face_recognition.face_distance(
                    known_encodings, encs[0]
                )
                best = np.argmin(distances)
                dist = distances[best]
                last_distance = dist

                if dist < 0.45:
                    last_name = known_names[best]
                    last_color = (0, 255, 0)
                else:
                    last_name = "UNKNOWN"
                    last_color = (0, 0, 255)

                last_seen_time = time.time()

        # ---------- FADE TO SCANNING IF LOST ----------
        if time.time() - last_seen_time > 1.0:
            last_name = "SCANNING"
            last_color = (180, 180, 180)
            last_distance = None

        # ---------- DRAW FACE BOX ----------
        cv2.rectangle(frame, (x, y), (x+bw, y+bh), last_color, 2)

        # ---------- LABEL ----------
        label = last_name
        if last_distance is not None:
            label += f"  ({last_distance:.2f})"

        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            last_color,
            2
        )

        # ---------- CONFIDENCE BAR ----------
        if last_distance is not None:
            # Convert distance → bar (lower distance = longer bar)
            bar_len = int(max(0, (0.6 - last_distance)) * 300)
            bar_len = min(bar_len, bw)

            cv2.rectangle(
                frame,
                (x, y + bh + 8),
                (x + bar_len, y + bh + 18),
                last_color,
                -1
            )

    cv2.imshow("Hybrid Face Recognition — Cool Mode", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
