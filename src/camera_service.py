"""One background worker that owns the camera.

Only one job runs at a time: registering a student, training, or an attendance
session. The web app starts/stops jobs and reads frames and status from here.
"""
import re
import shutil
import threading
import time
from datetime import datetime

import cv2

import config
from src import db
from src.excel_report import save_daily_file
from src.face_engine import (detect_faces, draw_face_label, draw_message,
                             get_embedding, open_camera, recognizer)
from src.knn_model import KNNFaceModel, predict_face
from src.trainer import train_model

ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
GREEN, RED, ORANGE, BLUE = (0, 170, 0), (0, 0, 230), (0, 140, 255), (200, 120, 0)


class BusyError(RuntimeError):
    pass


class CameraService:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame_ready = threading.Condition()
        self.mode = "idle"            # idle | register | training | attendance
        self.message = "Ready"
        self.progress = None          # {"done": n, "total": m}
        self.jpeg = None
        self.frame_id = 0
        self.events = []              # [{"id", "level", "text", "time"}]
        self.event_seq = 0
        self.session = None           # live attendance session details
        self.stop_flag = threading.Event()
        self.cancel_flag = threading.Event()
        self.thread = None

    # ------------------------------------------------------------ helpers
    def _event(self, text, level="info"):
        with self.lock:
            self.event_seq += 1
            self.events.append({"id": self.event_seq, "level": level, "text": text,
                                "time": datetime.now().strftime("%H:%M:%S")})
            self.events = self.events[-50:]

    def _set(self, **fields):
        with self.lock:
            for key, value in fields.items():
                setattr(self, key, value)

    def _publish(self, frame):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.STREAM_JPEG_QUALITY])
        if ok:
            with self.frame_ready:
                self.jpeg = buf.tobytes()
                self.frame_id += 1
                self.frame_ready.notify_all()

    def _ensure_idle(self):
        if self.mode != "idle":
            raise BusyError(f"Busy: {self.mode} is running. Stop it first.")

    def _start_job(self, mode, target, *args):
        with self.lock:
            if self.mode != "idle":
                raise BusyError(f"Busy: {self.mode} is running. Stop it first.")
            self.mode = mode
            self.progress = None
            self.jpeg = None
            self.stop_flag.clear()
            self.cancel_flag.clear()
        self.thread = threading.Thread(target=self._run, args=(target, *args), daemon=True)
        self.thread.start()

    def _run(self, target, *args):
        try:
            target(*args)
        except Exception as exc:          # report any failure to the UI instead of dying silently
            self._event(str(exc), "error")
        finally:
            with self.lock:
                self.mode = "idle"
                self.session = None
                self.progress = None
                self.message = "Ready"
            with self.frame_ready:
                self.frame_ready.notify_all()

    def _frames(self, camera):
        """Yield frames; loops video files; raises if the camera stops responding."""
        is_file = isinstance(config.CAMERA_INDEX, str)
        failures = 0
        while True:
            ok, frame = camera.read()
            if not ok:
                if is_file:
                    camera.set(cv2.CAP_PROP_POS_FRAMES, 0)
                failures += 1
                if failures >= config.MAX_FAILED_READS:
                    raise RuntimeError("The camera stopped sending frames.")
                time.sleep(0.02)
                continue
            failures = 0
            if is_file:
                time.sleep(1 / 30)
            yield frame

    # ------------------------------------------------------------ public API
    def status(self):
        with self.lock:
            return {
                "mode": self.mode,
                "message": self.message,
                "progress": self.progress,
                "session": self.session and {
                    k: v for k, v in self.session.items() if not k.startswith("_")},
                "events": list(self.events),
                "model_ready": config.KNN_MODEL_PATH.exists(),
            }

    def stream(self):
        """MJPEG generator for the browser; ends when the job finishes."""
        last = -1
        while True:
            with self.frame_ready:
                self.frame_ready.wait_for(
                    lambda: (self.jpeg is not None and self.frame_id != last) or self.mode == "idle",
                    timeout=2)
                if self.mode == "idle":
                    return
                if self.jpeg is None or self.frame_id == last:
                    continue
                last, jpeg = self.frame_id, self.jpeg
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")

    def stop(self, cancel=False):
        if cancel:
            self.cancel_flag.set()
        self.stop_flag.set()

    # ------------------------------------------------------------ registration
    def start_registration(self, student_id, name, course, batch="", email="", images=None):
        self._ensure_idle()
        student_id, name, course = student_id.strip(), " ".join(name.split()), course.strip()
        if not ID_PATTERN.match(student_id):
            raise ValueError("Student ID: 1-32 letters, numbers, '-' or '_' (no spaces).")
        if student_id.lower() == "unknown":
            raise ValueError("'Unknown' is reserved - choose another Student ID.")
        if not name or len(name) > 80:
            raise ValueError("Enter the student's name (max 80 characters).")
        if not course or len(course) > 60:
            raise ValueError("Enter a course (max 60 characters).")
        if db.student_exists(student_id):
            raise ValueError(f"Student ID {student_id} already exists. Delete it first to re-register.")
        images = int(images or config.IMAGES_PER_PERSON)
        if not config.MIN_IMAGES_PER_PERSON <= images <= 1000:
            raise ValueError(f"Images must be between {config.MIN_IMAGES_PER_PERSON} and 1000.")
        student = {"student_id": student_id, "name": name, "course": course,
                   "batch": batch.strip()[:40], "email": email.strip()[:120]}
        self._start_job("register", self._register, student, images)

    def _register(self, student, target):
        sid = student["student_id"]
        temp_dir = config.DATASET_DIR / f".{sid}.capturing"
        shutil.rmtree(temp_dir, ignore_errors=True)
        temp_dir.mkdir(parents=True)
        self._set(message=f"Opening camera for {student['name']}...",
                  progress={"done": 0, "total": target})

        existing_model = (KNNFaceModel.load(config.KNN_MODEL_PATH)
                          if config.KNN_MODEL_PATH.exists() else None)
        duplicate_checked = False
        saved = 0
        camera = open_camera()
        try:
            warm_until = started = last_saved = time.time()
            warm_until += config.WARMUP_SECONDS
            for frame in self._frames(camera):
                if self.stop_flag.is_set() or saved >= target:
                    break
                if time.time() - started > config.CAPTURE_TIMEOUT_SECONDS + config.WARMUP_SECONDS:
                    self._event("Capture time limit reached.", "warning")
                    break
                if time.time() < warm_until:
                    draw_message(frame, "Get ready... look at the camera.")
                    self._publish(frame)
                    continue

                faces = detect_faces(frame)
                if not faces:
                    msg = "No face detected - face the camera, move closer, improve lighting."
                elif len(faces) > 1:
                    msg = "More than one face - only ONE person should be in view."
                    for face in faces:
                        draw_face_label(frame, face, "", RED)
                else:
                    if time.time() - last_saved >= config.CAPTURE_GAP_SECONDS:
                        aligned = recognizer.alignCrop(frame, faces[0])
                        saved += 1
                        cv2.imwrite(str(temp_dir / f"{sid}_{saved:04d}.jpg"), aligned)
                        last_saved = time.time()
                        if existing_model is not None and not duplicate_checked and saved >= 10:
                            duplicate_checked = True
                            match, score = predict_face(existing_model, get_embedding(aligned),
                                                        existing_model.people)
                            if match != "Unknown":
                                other = db.get_student(match)
                                who = f"{other['name']} ({match})" if other else match
                                self._event(f"Warning: this face looks like already-registered "
                                            f"{who} ({score:.0%}).", "warning")
                    draw_face_label(frame, faces[0], f"{student['name']}: {saved}/{target}", GREEN)
                    msg = f"Saved {saved}/{target} - slowly turn your head and change expression."
                draw_message(frame, msg)
                self._publish(frame)
                self._set(message=msg, progress={"done": saved, "total": target})
        finally:
            camera.release()

        if self.cancel_flag.is_set():
            shutil.rmtree(temp_dir, ignore_errors=True)
            self._event(f"Registration of {student['name']} cancelled - nothing saved.", "warning")
            return
        if saved < config.MIN_IMAGES_PER_PERSON:
            shutil.rmtree(temp_dir, ignore_errors=True)
            self._event(f"Only {saved} images captured for {student['name']} (minimum "
                        f"{config.MIN_IMAGES_PER_PERSON}). Student NOT saved - try again.", "error")
            return

        final_dir = config.DATASET_DIR / sid
        shutil.rmtree(final_dir, ignore_errors=True)
        temp_dir.rename(final_dir)
        db.add_student(**student, image_count=saved)
        self._event(f"Registered {student['name']} ({sid}) with {saved} images.", "success")
        self._train()

    # ------------------------------------------------------------ training
    def start_training(self):
        self._start_job("training", self._train)

    def _train(self):
        self._set(mode="training", message="Training the face model...", progress=None)
        summary = train_model(log=lambda text: self._set(message=text))
        if summary["people"] == 0:
            self._event("No students with images - model cleared.", "warning")
        else:
            acc = (f", hold-out accuracy {summary['holdout_accuracy']}%"
                   if summary["holdout_accuracy"] is not None else "")
            self._event(f"Model trained on {summary['people']} student(s){acc}.", "success")

    def delete_student(self, student_id):
        self._ensure_idle()
        if not db.get_student(student_id):
            raise ValueError("Student not found.")
        db.delete_student(student_id)
        shutil.rmtree(config.DATASET_DIR / student_id, ignore_errors=True)
        self._event(f"Deleted student {student_id}. Retraining...", "info")
        self._start_job("training", self._train)

    # ------------------------------------------------------------ attendance
    def start_attendance(self, course="", minutes=0):
        self._ensure_idle()
        if not config.KNN_MODEL_PATH.exists():
            raise ValueError("No trained model yet. Add at least one student first.")
        minutes = float(minutes or 0)
        if minutes < 0 or minutes > 600:
            raise ValueError("Auto-stop must be between 0 and 600 minutes.")
        course = course.strip()
        if course and course not in db.list_courses():
            raise ValueError(f"No students registered for course '{course}'.")
        self._start_job("attendance", self._attendance, course, minutes)

    def _attendance(self, course, minutes):
        model = KNNFaceModel.load(config.KNN_MODEL_PATH)
        people = model.people
        students = {s["student_id"]: s for s in db.list_students()}
        eligible = {sid for sid, s in students.items()
                    if sid in people and (not course or s["course"] == course)}

        camera = open_camera()               # open before creating the session row
        session_id = db.start_session(course)
        started = datetime.now()
        date = started.strftime("%Y-%m-%d")
        limit = minutes * 60 if minutes else config.SESSION_SECONDS
        present = {}                         # sid -> {"time": datetime, "confidence": float}
        streaks = {sid: 0 for sid in people}
        first_seen = {}

        def publish_session():
            rows = sorted(present.items(), key=lambda kv: kv[1]["time"])
            self._set(session={
                "id": session_id, "course": course or "All courses",
                "started_at": started.strftime("%H:%M:%S"), "date": date,
                "elapsed": int((datetime.now() - started).total_seconds()),
                "remaining": int(limit - (datetime.now() - started).total_seconds()) if limit else None,
                "enrolled": len(eligible), "present_count": len(present),
                "present": [{"student_id": sid, "name": students[sid]["name"],
                             "course": students[sid]["course"], "batch": students[sid]["batch"],
                             "time": p["time"].strftime("%H:%M:%S"),
                             "confidence": round(p["confidence"], 4)} for sid, p in rows],
            })

        self._event(f"Attendance started for {course or 'all courses'} "
                    f"({len(eligible)} enrolled).", "info")
        publish_session()
        save_daily_file(date)
        last_publish = 0
        try:
            for frame in self._frames(camera):
                if self.stop_flag.is_set():
                    break
                if limit and (datetime.now() - started).total_seconds() >= limit:
                    self._event("Auto-stop time reached.", "info")
                    break

                seen = {}
                for face in detect_faces(frame):
                    emb = get_embedding(recognizer.alignCrop(frame, face))
                    sid, score = predict_face(model, emb, people, config.CONFIDENCE_THRESHOLD)
                    if sid == "Unknown":
                        draw_face_label(frame, face, f"Unknown {score:.0%}", RED)
                        continue
                    name = students.get(sid, {}).get("name", sid)
                    if sid not in eligible:
                        draw_face_label(frame, face, f"{name} - not in {course}", ORANGE)
                        continue
                    seen[sid] = max(score, seen.get(sid, 0.0))
                    if sid in present:
                        label, color = f"{name} - PRESENT", GREEN
                    else:
                        label = f"{name} {streaks[sid] + 1}/{config.RECOGNITION_CONFIRMATION_FRAMES}"
                        color = BLUE
                    draw_face_label(frame, face, label, color)

                for sid in people:
                    if sid not in seen:
                        streaks[sid] = 0
                        first_seen.pop(sid, None)
                        continue
                    if sid in present:
                        present[sid]["confidence"] = max(present[sid]["confidence"], seen[sid])
                        continue
                    if streaks[sid] == 0:
                        first_seen[sid] = datetime.now()
                    streaks[sid] += 1
                    if streaks[sid] >= config.RECOGNITION_CONFIRMATION_FRAMES:
                        present[sid] = {"time": first_seen[sid], "confidence": seen[sid]}
                        db.mark_present(session_id, students[sid], first_seen[sid], seen[sid])
                        self._event(f"Present: {students[sid]['name']} ({sid}) "
                                    f"at {first_seen[sid]:%H:%M:%S}", "success")
                        _, err = save_daily_file(date)
                        if err:
                            self._event(err, "warning")
                        publish_session()

                elapsed = int((datetime.now() - started).total_seconds())
                timer = (f"{max(0, int(limit) - elapsed)}s left" if limit
                         else f"{elapsed // 60:02d}:{elapsed % 60:02d}")
                msg = f"Present {len(present)}/{len(eligible)}  |  {timer}"
                draw_message(frame, msg)
                self._publish(frame)
                if time.time() - last_publish > 1:
                    self._set(message=msg)
                    publish_session()
                    last_publish = time.time()
        finally:
            camera.release()
            db.update_confidence(session_id, {sid: p["confidence"] for sid, p in present.items()})
            db.finish_session(session_id)
            path, err = save_daily_file(date)
            self._event(f"Attendance stopped: {len(present)} present, "
                        f"{len(eligible) - len(present)} absent. Saved to {path.name}.", "success")
            if err:
                self._event(err, "warning")


service = CameraService()
