import cv2
import numpy as np
from PIL import Image
import os
import json

print("=" * 50)
print("   FACE ATTENDANCE SYSTEM - Step 2")
print("   Training Face Recognition Model")
print("=" * 50)

dataset_path = "dataset"

if not os.path.exists(dataset_path) or len(os.listdir(dataset_path)) == 0:
    print("\n[ERROR] No faces found in 'dataset/' folder!")
    print("        Please run '1_collect_faces.py' first.")
    exit()

recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

faces = []
ids = []
label_map = {}
current_id = 0

print("\n[INFO] Reading face images from dataset...\n")

for person_name in os.listdir(dataset_path):
    person_folder = os.path.join(dataset_path, person_name)
    if not os.path.isdir(person_folder):
        continue

    label_map[current_id] = person_name
    img_count = 0

    for img_file in os.listdir(person_folder):
        img_path = os.path.join(person_folder, img_file)
        try:
            img = Image.open(img_path).convert('L')
            img_array = np.array(img, 'uint8')
            faces.append(img_array)
            ids.append(current_id)
            img_count += 1
        except Exception as e:
            print(f"  [SKIP] Could not read {img_file}: {e}")

    print(f"  ✓ {person_name}: {img_count} images loaded (ID={current_id})")
    current_id += 1

if len(faces) == 0:
    print("\n[ERROR] No valid images found. Please re-run '1_collect_faces.py'")
    exit()

print(f"\n[INFO] Training model on {len(faces)} images for {len(label_map)} person(s)...")
recognizer.train(faces, np.array(ids))

os.makedirs("trainer", exist_ok=True)
recognizer.save("trainer/trainer.yml")

with open("trainer/labels.json", "w") as f:
    json.dump(label_map, f, indent=2)

print("\n[DONE] Model trained successfully!")
print("[SAVED] trainer/trainer.yml")
print("[SAVED] trainer/labels.json")
print(f"\nPersons registered: {list(label_map.values())}")
print("\nNow run '3_attendance.py' to start marking attendance!")
