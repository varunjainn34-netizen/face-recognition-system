import cv2
import mediapipe as mp
from collections import deque

print("Starting face recognition...")

mp_face = mp.solutions.face_detection
detector = mp_face.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.3
)

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("model.yml")

confidence_buffer = deque(maxlen=7)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Camera not opened")
    exit()

print("✅ Camera opened")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = detector.process(rgb)

    if results.detections:
        # Use the largest detected face only
        det = max(
            results.detections,
            key=lambda d: d.location_data.relative_bounding_box.width *
                          d.location_data.relative_bounding_box.height
        )

        box = det.location_data.relative_bounding_box
        h, w, _ = frame.shape

        x = int(box.xmin * w)
        y = int(box.ymin * h)
        bw = int(box.width * w)
        bh = int(box.height * h)

        face = frame[y:y+bh, x:x+bw]
        if face.size != 0:
            face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            face_gray = cv2.resize(face_gray, (200, 200))
            face_gray = cv2.equalizeHist(face_gray)

            label, confidence = recognizer.predict(face_gray)
            confidence_buffer.append(confidence)

            avg_confidence = sum(confidence_buffer) / len(confidence_buffer)
            name = "Varun" if avg_confidence < 80 else "Unknown"

            cv2.rectangle(frame, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{name} ({int(avg_confidence)})",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

    cv2.imshow("Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
