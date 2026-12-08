"""Face Attendance - web UI.

Run:  python app.py      then open http://127.0.0.1:5000
"""
import re
import threading
import webbrowser

from flask import Flask, Response, jsonify, render_template, request, send_file

import config
from src import db
from src.camera_service import BusyError, service
from src.excel_report import workbook_bytes

app = Flask(__name__)
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@app.errorhandler(ValueError)
def bad_request(exc):
    return jsonify(error=str(exc)), 400


@app.errorhandler(BusyError)
def busy(exc):
    return jsonify(error=str(exc)), 409


@app.get("/")
def index():
    return render_template("index.html", default_images=config.IMAGES_PER_PERSON,
                           min_images=config.MIN_IMAGES_PER_PERSON)


@app.get("/video_feed")
def video_feed():
    return Response(service.stream(), mimetype="multipart/x-mixed-replace; boundary=frame",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/status")
def status():
    return jsonify(service.status())


@app.get("/api/students")
def students():
    return jsonify(students=db.list_students(), courses=db.list_courses())


@app.post("/api/students")
def add_student():
    f = request.get_json(force=True) or {}
    service.start_registration(f.get("student_id", ""), f.get("name", ""), f.get("course", ""),
                               f.get("batch", ""), f.get("email", ""), f.get("images"))
    return jsonify(ok=True)


@app.delete("/api/students/<student_id>")
def delete_student(student_id):
    service.delete_student(student_id)
    return jsonify(ok=True)


@app.post("/api/train")
def train():
    service.start_training()
    return jsonify(ok=True)


@app.post("/api/attendance/start")
def start_attendance():
    f = request.get_json(force=True) or {}
    service.start_attendance(f.get("course", ""), f.get("minutes") or 0)
    return jsonify(ok=True)


@app.post("/api/stop")
def stop():
    service.stop(cancel=bool((request.get_json(silent=True) or {}).get("cancel")))
    return jsonify(ok=True)


@app.get("/api/dates")
def dates():
    return jsonify(dates=db.attendance_dates())


@app.get("/api/records")
def records():
    date = request.args.get("date", "")
    if not DATE_RE.match(date):
        raise ValueError("Pick a date.")
    return jsonify(records=db.records_for(date), sessions=db.sessions_for(date))


@app.get("/download")
def download():
    date = request.args.get("date", "all")
    if date != "all" and not DATE_RE.match(date):
        raise ValueError("Invalid date.")
    name = "attendance_all_dates.xlsx" if date == "all" else f"attendance_{date}.xlsx"
    return send_file(workbook_bytes(None if date == "all" else date), as_attachment=True,
                     download_name=name,
                     mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


if __name__ == "__main__":
    db.init_db()
    url = f"http://{'127.0.0.1' if config.HOST == '0.0.0.0' else config.HOST}:{config.PORT}"
    print(f"\n  Face Attendance is running at {url}\n  Press Ctrl+C to quit.\n")
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    app.run(host=config.HOST, port=config.PORT, threaded=True, debug=False, use_reloader=False)
