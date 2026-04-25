# 🎓 Face Recognition Attendance System

An AI-powered attendance system using facial recognition and OpenCV.

---

## 📁 Project Structure

```
attendance_system/
├── dataset/                  ← Face images collected per person
├── trainer/                  ← Trained model saved here
├── attendance/               ← CSV attendance logs saved here
├── 1_collect_faces.py        ← Collect face images
├── 2_train_model.py          ← Train the recognizer
├── 3_attendance.py           ← Real-time attendance
├── setup.bat                 ← Auto setup (run this first!)
├── run_step1_collect.bat     ← Easy launcher for step 1
├── run_step2_train.bat       ← Easy launcher for step 2
├── run_step3_attendance.bat  ← Easy launcher for step 3
├── requirements.txt          ← Python dependencies
└── haarcascade_frontalface_default.xml  ← Face detector
```

---

## 🚀 How to Run

### First Time Setup
1. Double-click `setup.bat` — installs everything automatically

### Register a Person
2. Double-click `run_step1_collect.bat`
3. Type the person's name and press Enter
4. Look at the camera — 50 photos will be taken
5. Repeat for each person

### Train the Model
6. Double-click `run_step2_train.bat`
7. Wait for training to complete

### Mark Attendance (Run Daily)
8. Double-click `run_step3_attendance.bat`
9. Face the camera → attendance is marked automatically
10. Press Q to quit — CSV is saved in `attendance/` folder

---

## 📊 Output

CSV file saved in `attendance/attendance_YYYY-MM-DD.csv`:

| Name  | Date       | Time     | Status  |
|-------|------------|----------|---------|
| John  | 2026-04-25 | 09:03:21 | Present |
| Alice | 2026-04-25 | 09:05:44 | Present |

---

## 🔧 Requirements

- Python 3.7+
- Webcam
- Windows OS

Libraries: opencv-contrib-python, numpy, pandas, pillow
