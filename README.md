# Face Attendance

Webcam face-recognition attendance with a browser UI.
OpenCV YuNet (face detection) + SFace (face embeddings) + KNN, running entirely on your computer.

## Quick start

**Windows:** double-click `run_windows.bat`
**macOS / Linux:** `./run_mac_linux.sh`

The first run creates a virtual environment and installs the requirements. The app then opens
**http://127.0.0.1:5000** in your browser. Press `Ctrl+C` in the terminal to quit.

Manual start:
```
pip install -r requirements.txt
python app.py
```
Needs Python 3.9+ and OpenCV 4.8+. Run it on the computer that has the webcam.

## Using the app

| Button | What it does |
|---|---|
| **＋ Add New Student** | Enter Student ID, name, course (batch and email optional). The camera opens and captures face images with a live progress bar. **Finish Now** keeps what was captured (minimum 20 images); **Cancel** discards it. The model retrains automatically. |
| **▶ Start Attendance** | Choose a course (or all courses) and an optional auto-stop time. The camera streams live; a student is marked **Present** after being recognised for 15 consecutive frames. The present list updates live and `attendance/attendance_<date>.xlsx` is rewritten as each student is marked. |
| **■ Stop Attendance** | Ends the session. Every enrolled student in that course who was not recognised is recorded as **Absent**, and the day's Excel file is saved. |
| **⬇ Download Excel** | Opens the Reports tab: pick a date (or click a date chip) to preview the records, then download that date's workbook, or all dates in one file. |

The **Students** tab lists registered students. You can search, delete a student (their face images are
removed and the model retrains; past attendance records are kept) or force a **Retrain**.

### Excel workbook
- **Attendance**: Date, Session #, Session Course, Session Start/End, Student ID, Name, Course, Batch,
  Email, Status (Present/Absent), Time Marked, Match Score. Real date/time cells with filters and a frozen header.
- **Summary**: one row per session with enrolled, present, absent and attendance %.
- **Notes**: how Present/Absent and Match Score are defined.

## Where data is stored
| Path | Contents |
|---|---|
| `dataset/<StudentID>/` | captured face images and cached embeddings |
| `data/attendance.db` | SQLite database: students, sessions, attendance records |
| `models/face_knn_model.npz` | trained recogniser |
| `attendance/attendance_<date>.xlsx` | daily Excel files written automatically |

Data from the older CLI version (`data/people.json` + `dataset/<name>/`) is imported automatically on first start.

## Tuning (`config.py`)
- `CONFIDENCE_THRESHOLD` (0.70): minimum match score to recognise someone. Raise it if the wrong person is
  recognised; lower it (e.g. 0.60) if registered students often show as *Unknown* under different lighting.
- `RECOGNITION_CONFIRMATION_FRAMES` (15): consecutive frames needed before marking present.
- `IMAGES_PER_PERSON` (200, UI default), `MIN_IMAGES_PER_PERSON` (20), `CAPTURE_GAP_SECONDS` (0.1).
- `CAMERA_INDEX`: `0` is the built-in webcam; try `1` for a USB camera. It can also be set with the
  `FACE_CAMERA` environment variable, which accepts a video file path for demos and testing.
- `PORT` / `HOST`: also settable with `FACE_PORT` / `FACE_HOST`.

`python train.py` retrains from the command line.

## Tips for good recognition
- Register each student in the same room and lighting you will take attendance in.
- During capture, ask the student to turn their head slowly and change expression.
- If a warning says a new face "looks like" an existing student, check you are not registering the same person twice.

## Privacy
Face images, the model and attendance data stay on this computer. Get consent before registering anyone.
Deleting a student removes their face images; delete `dataset/`, `data/` and `models/face_knn_model.npz`
to remove everything.
