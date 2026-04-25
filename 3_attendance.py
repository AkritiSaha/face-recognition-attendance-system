import cv2
import numpy as np
import pandas as pd
import json
import os
from datetime import datetime

print("=" * 50)
print("   FACE ATTENDANCE SYSTEM - Step 3")
print("   Real-Time Attendance Marking")
print("=" * 50)

# Check if model exists
if not os.path.exists("trainer/trainer.yml"):
    print("\n[ERROR] Trained model not found!")
    print("        Please run '2_train_model.py' first.")
    exit()

if not os.path.exists("trainer/labels.json"):
    print("\n[ERROR] labels.json not found!")
    print("        Please run '2_train_model.py' first.")
    exit()

# Load model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/trainer.yml")

with open("trainer/labels.json", "r") as f:
    label_map = json.load(f)
    label_map = {int(k): v for k, v in label_map.items()}

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Setup attendance CSV
today = datetime.now().strftime("%Y-%m-%d")
csv_path = f"attendance/attendance_{today}.csv"
os.makedirs("attendance", exist_ok=True)

if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    print(f"\n[INFO] Loaded existing attendance for today: {today}")
else:
    df = pd.DataFrame(columns=["Name", "Date", "Time", "Status"])
    print(f"\n[INFO] New attendance sheet created for: {today}")

marked_today = set(df["Name"].tolist())
print(f"[INFO] Already marked today: {list(marked_today) if marked_today else 'None'}")
print("\n[INFO] Camera starting... Look at the camera to mark attendance.")
print("[INFO] Press Q to quit.\n")

cam = cv2.VideoCapture(0)

if not cam.isOpened():
    print("[ERROR] Cannot open webcam!")
    exit()

# Notification display timer
notifications = []

while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces_detected = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces_detected:
        face_roi = gray[y:y+h, x:x+w]
        id_, confidence = recognizer.predict(face_roi)

        if confidence < 70:
            name = label_map.get(id_, "Unknown")
            color = (0, 255, 0)
            accuracy = round(100 - confidence)
            label = f"{name} ({accuracy}%)"

            if name not in marked_today:
                now = datetime.now()
                new_row = {
                    "Name": name,
                    "Date": now.strftime("%Y-%m-%d"),
                    "Time": now.strftime("%H:%M:%S"),
                    "Status": "Present"
                }
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
                df.to_csv(csv_path, index=False)
                marked_today.add(name)
                msg = f"✓ {name} marked PRESENT at {now.strftime('%H:%M:%S')}"
                print(f"[MARKED] {msg}")
                notifications.append((msg, 90))  # show for 90 frames
        else:
            name = "Unknown"
            color = (0, 0, 255)
            label = "Unknown"

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

    # Status bar
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), (30, 30, 30), -1)
    cv2.putText(frame, f"Date: {today}  |  Present: {len(marked_today)}  |  Press Q to quit",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(frame, f"Registered: {list(label_map.values())}",
                (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    # Notifications
    y_offset = 90
    new_notifications = []
    for (msg, frames_left) in notifications:
        if frames_left > 0:
            cv2.putText(frame, msg, (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 100), 2)
            y_offset += 30
            new_notifications.append((msg, frames_left - 1))
    notifications = new_notifications

    cv2.imshow("Attendance System - Step 3", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()

print(f"\n{'='*50}")
print(f"  ATTENDANCE SUMMARY - {today}")
print(f"{'='*50}")
if len(df) > 0:
    print(df.to_string(index=False))
else:
    print("  No attendance marked today.")
print(f"\n[SAVED] Attendance saved to: {csv_path}")
