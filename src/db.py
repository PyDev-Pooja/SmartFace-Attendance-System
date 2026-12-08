"""SQLite storage for students, attendance sessions and attendance records.

Attendance rows keep a copy of the student's name and course at the time of the
session, so history stays correct even if a student is later edited or deleted.
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import config

TIME_FMT = "%Y-%m-%d %H:%M:%S"

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    student_id    TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    course        TEXT NOT NULL,
    batch         TEXT NOT NULL DEFAULT '',
    email         TEXT NOT NULL DEFAULT '',
    image_count   INTEGER NOT NULL DEFAULT 0,
    registered_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    course      TEXT NOT NULL DEFAULT '',      -- '' = all courses
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    session_date TEXT NOT NULL                  -- YYYY-MM-DD of started_at
);
CREATE TABLE IF NOT EXISTS attendance (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL REFERENCES sessions(id),
    student_id  TEXT NOT NULL,
    name        TEXT NOT NULL,
    course      TEXT NOT NULL,
    batch       TEXT NOT NULL DEFAULT '',
    email       TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL,                  -- Present / Absent
    marked_at   TEXT,                           -- first confirmed sighting
    confidence  REAL,                           -- best cosine similarity in the session
    UNIQUE (session_id, student_id)
);
CREATE INDEX IF NOT EXISTS idx_sessions_date ON sessions(session_date);
"""


def now_str():
    return datetime.now().strftime(TIME_FMT)


@contextmanager
def connect():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with connect() as conn:
        conn.executescript(SCHEMA)
    _import_legacy_people()
    _close_dangling_sessions()


def _import_legacy_people():
    """One-time import of the old data/people.json ({name: course})."""
    if not config.LEGACY_PEOPLE_FILE.exists():
        return
    with connect() as conn:
        if conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]:
            return
        people = json.loads(config.LEGACY_PEOPLE_FILE.read_text(encoding="utf-8"))
        for folder_name, course in people.items():
            images = len(list((config.DATASET_DIR / folder_name).glob("*.jpg")))
            conn.execute(
                "INSERT OR IGNORE INTO students VALUES (?,?,?,?,?,?,?)",
                (folder_name, folder_name.replace("_", " "), course, "", "", images, now_str()),
            )
    config.LEGACY_PEOPLE_FILE.rename(config.LEGACY_PEOPLE_FILE.with_suffix(".json.imported"))


def _close_dangling_sessions():
    """Finalize sessions left open by a crash or a closed terminal."""
    with connect() as conn:
        rows = conn.execute("SELECT id, started_at FROM sessions WHERE ended_at IS NULL").fetchall()
    for row in rows:
        with connect() as conn:
            last = conn.execute(
                "SELECT MAX(marked_at) FROM attendance WHERE session_id=?", (row["id"],)
            ).fetchone()[0]
        finish_session(row["id"], ended_at=last or row["started_at"])


# ---------------------------------------------------------------- students
def list_students():
    with connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM students ORDER BY course, name")]


def get_student(student_id):
    with connect() as conn:
        row = conn.execute("SELECT * FROM students WHERE student_id=?", (student_id,)).fetchone()
        return dict(row) if row else None


def student_exists(student_id):
    with connect() as conn:
        return conn.execute(
            "SELECT 1 FROM students WHERE lower(student_id)=lower(?)", (student_id,)
        ).fetchone() is not None


def add_student(student_id, name, course, batch, email, image_count):
    with connect() as conn:
        conn.execute(
            "INSERT INTO students VALUES (?,?,?,?,?,?,?)",
            (student_id, name, course, batch, email, image_count, now_str()),
        )


def delete_student(student_id):
    with connect() as conn:
        conn.execute("DELETE FROM students WHERE student_id=?", (student_id,))


def list_courses():
    with connect() as conn:
        return [r[0] for r in conn.execute("SELECT DISTINCT course FROM students ORDER BY course")]


# ---------------------------------------------------------------- sessions
def start_session(course):
    started = datetime.now()
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO sessions (course, started_at, session_date) VALUES (?,?,?)",
            (course, started.strftime(TIME_FMT), started.strftime("%Y-%m-%d")),
        )
        return cur.lastrowid


def mark_present(session_id, student, marked_at, confidence):
    with connect() as conn:
        conn.execute(
            """INSERT OR IGNORE INTO attendance
               (session_id, student_id, name, course, batch, email, status, marked_at, confidence)
               VALUES (?,?,?,?,?,?, 'Present', ?, ?)""",
            (session_id, student["student_id"], student["name"], student["course"],
             student["batch"], student["email"], marked_at.strftime(TIME_FMT), round(confidence, 4)),
        )


def update_confidence(session_id, best_confidence):
    """best_confidence: {student_id: confidence} - keeps the highest score seen."""
    with connect() as conn:
        conn.executemany(
            "UPDATE attendance SET confidence=MAX(COALESCE(confidence,0),?) "
            "WHERE session_id=? AND student_id=?",
            [(round(c, 4), session_id, sid) for sid, c in best_confidence.items()],
        )


def finish_session(session_id, ended_at=None):
    """Close the session and write an Absent row for every eligible student not marked."""
    with connect() as conn:
        session = conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if session is None:
            return
        ended_at = ended_at or now_str()
        query = "SELECT * FROM students WHERE registered_at <= ?"
        params = [ended_at]
        if session["course"]:
            query += " AND course = ?"
            params.append(session["course"])
        for s in conn.execute(query, params).fetchall():
            conn.execute(
                """INSERT OR IGNORE INTO attendance
                   (session_id, student_id, name, course, batch, email, status)
                   VALUES (?,?,?,?,?,?, 'Absent')""",
                (session_id, s["student_id"], s["name"], s["course"], s["batch"], s["email"]),
            )
        conn.execute("UPDATE sessions SET ended_at=? WHERE id=?", (ended_at, session_id))


# ---------------------------------------------------------------- reports
def attendance_dates():
    """[{date, sessions, present}] newest first."""
    with connect() as conn:
        rows = conn.execute(
            """SELECT s.session_date AS date, COUNT(DISTINCT s.id) AS sessions,
                      SUM(CASE WHEN a.status='Present' THEN 1 ELSE 0 END) AS present
               FROM sessions s LEFT JOIN attendance a ON a.session_id = s.id
               GROUP BY s.session_date ORDER BY s.session_date DESC"""
        ).fetchall()
        return [dict(r) for r in rows]


def sessions_for(date=None):
    with connect() as conn:
        if date:
            rows = conn.execute(
                "SELECT * FROM sessions WHERE session_date=? ORDER BY started_at", (date,))
        else:
            rows = conn.execute("SELECT * FROM sessions ORDER BY started_at")
        return [dict(r) for r in rows]


def records_for(date=None):
    """Attendance rows joined with their session, ordered for reporting."""
    sql = """SELECT s.session_date, s.id AS session_id, s.course AS session_course,
                    s.started_at, s.ended_at, a.student_id, a.name, a.course, a.batch,
                    a.email, a.status, a.marked_at, a.confidence
             FROM attendance a JOIN sessions s ON s.id = a.session_id"""
    params = []
    if date:
        sql += " WHERE s.session_date = ?"
        params.append(date)
    sql += " ORDER BY s.started_at, a.status DESC, a.course, a.name"
    with connect() as conn:
        return [dict(r) for r in conn.execute(sql, params)]
