# 🎓 Face Recognition Attendance System

An AI-powered attendance system that uses facial recognition to automatically detect and mark attendance in real time — no manual roll calls needed!

---

## 💡 Why I Built This

Taking attendance manually in classrooms or offices is time-consuming and error-prone. I built this project during my internship to explore how **computer vision and AI** can automate everyday tasks. This system can recognize faces from a webcam feed and instantly log attendance into a CSV file.

---

## 🎯 What It Does

- 📷 Opens webcam and detects faces in real time
- 🧠 Recognizes who the person is using a trained AI model
- ✅ Automatically marks them **Present** with date and time
- 📊 Saves attendance to a **CSV file** — one file per day
- 🔁 Skips duplicate entries — a person is marked only once per day

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core programming language |
| OpenCV | Face detection and video processing |
| LBPH Face Recognizer | Face recognition algorithm |
| Haar Cascade Classifier | Detecting face boundaries in frame |
| Pandas | Saving and managing attendance CSV |
| NumPy | Image array processing |
| Pillow | Reading and converting images |

---

## 📁 Project Structure

```
face-recognition-attendance-system/
│
├── 1_collect_faces.py      # Capture face images for each person
├── 2_train_model.py        # Train the face recognition model
├── 3_attendance.py         # Run real-time attendance system
├── requirements.txt        # All dependencies
└── README.md               # Project documentation
```

---

## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Collect Face Data
```bash
python 1_collect_faces.py
```
- Enter the person's name when prompted
- Look at the webcam — 50 photos will be captured automatically
- Repeat for every person you want to register

### 3. Train the Model
```bash
python 2_train_model.py
```
- Reads all collected face images
- Trains the LBPH recognizer
- Saves the model locally

### 4. Start Attendance (Run Daily)
```bash
python 3_attendance.py
```
- Webcam opens automatically
- Face the camera — attendance is marked instantly
- Press **Q** to quit
- CSV is saved in the `attendance/` folder

---

## 📊 Sample Output

Attendance is saved as `attendance/attendance_YYYY-MM-DD.csv`:

| Name | Date | Time | Status |
|------|------|------|--------|
| Akrita | 2026-04-25 | 09:03:21 | Present |
| Rahul | 2026-04-25 | 09:05:44 | Present |

---

## ⚠️ Note on Dataset

For **testing and development purposes**, sample face images were used as the dataset during this project. In a **real-world deployment**, actual student or employee faces would be enrolled using the `1_collect_faces.py` script. The system is fully functional and ready for real use.

---

## 🌍 Real-World Applications

This project can be used in many real scenarios:

- 🏫 **Schools & Colleges** — Auto attendance for students
- 🏢 **Offices** — Employee check-in/check-out system
- 🏋️ **Gyms** — Member entry tracking
- 🏥 **Hospitals** — Staff attendance management
- 🎪 **Events** — Participant check-in automation

---

## 🧠 Concepts & Skills Learned

- Computer Vision with OpenCV
- Face Detection using Haar Cascade Classifier
- Face Recognition using LBPH (Local Binary Pattern Histogram)
- Real-time video processing
- Data logging with Pandas
- End-to-end AI pipeline: Data Collection → Training → Inference

---

## 👩‍💻 About

Built as part of my AI/ML internship project to apply computer vision concepts to a real-world automation problem.
