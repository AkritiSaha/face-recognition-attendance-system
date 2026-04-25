import cv2
import os

print("=" * 50)
print("   FACE ATTENDANCE SYSTEM - Step 1")
print("   Face Data Collection")
print("=" * 50)

name = input("\nEnter the person's name: ").strip()
if not name:
    print("[ERROR] Name cannot be empty!")
    exit()

save_path = f"dataset/{name}"
os.makedirs(save_path, exist_ok=True)

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

if face_cascade.empty():
    print("[ERROR] haarcascade_frontalface_default.xml not found!")
    print("        Please run setup.bat first or download it manually.")
    exit()

cam = cv2.VideoCapture(0)

if not cam.isOpened():
    print("[ERROR] Cannot open webcam. Check your camera connection.")
    exit()

count = 0
print(f"\n[INFO] Camera opened. Collecting 50 face images for '{name}'.")
print("[INFO] Look at the camera. Press Q to quit early.\n")

while True:
    ret, frame = cam.read()
    if not ret:
        print("[ERROR] Failed to grab frame from camera.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        count += 1
        face_img = gray[y:y+h, x:x+w]
        cv2.imwrite(f"{save_path}/img{count}.jpg", face_img)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"{name} - {count}/50", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(frame, f"Collecting for: {name} | Captured: {count}/50", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
    cv2.putText(frame, "Press Q to quit", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    cv2.imshow("Face Collection - Step 1", frame)

    if cv2.waitKey(1) & 0xFF == ord('q') or count >= 50:
        break

cam.release()
cv2.destroyAllWindows()

print(f"\n[DONE] Collected {count} images for '{name}'")
print(f"[SAVED] Images saved to: {save_path}/")
print("\nRun this script again for another person, or")
print("run '2_train_model.py' when all persons are added.")
