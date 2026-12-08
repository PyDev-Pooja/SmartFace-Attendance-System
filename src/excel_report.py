"""Builds attendance workbooks from the database."""
from datetime import datetime
from io import BytesIO

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

import config
from src import db

HEADER_FILL = PatternFill("solid", fgColor="1F3864")
PRESENT_FILL = PatternFill("solid", fgColor="E2EFDA")
ABSENT_FILL = PatternFill("solid", fgColor="FCE4D6")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def _dt(value):
    return datetime.strptime(value, db.TIME_FMT) if value else None


def _header(ws, headers, widths):
    ws.append(headers)
    for cell in ws[ws.max_row]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER
    for i, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = width


def build_workbook(date=None):
    """date: 'YYYY-MM-DD' or None for every date. Returns an openpyxl Workbook."""
    records = db.records_for(date)
    sessions = db.sessions_for(date)
    label = date or "All dates"

    wb = Workbook()
    ws = wb.active
    ws.title = "Attendance"
    ws.append([f"Attendance Register - {label}"])
    ws["A1"].font = Font(bold=True, size=14)
    ws.append([f"Generated {datetime.now():%Y-%m-%d %H:%M:%S}"])
    ws["A2"].font = Font(italic=True, color="808080")
    ws.append([])
    headers = ["Date", "Session #", "Session Course", "Session Start", "Session End",
               "Student ID", "Name", "Course", "Batch", "Email", "Status",
               "Time Marked", "Match Score"]
    _header(ws, headers, (12, 10, 18, 20, 20, 14, 24, 18, 12, 26, 10, 20, 12))
    header_row = ws.max_row

    for r in records:
        ws.append([
            _dt(r["started_at"]).date(), r["session_id"], r["session_course"] or "All courses",
            _dt(r["started_at"]), _dt(r["ended_at"]) if r["ended_at"] else "In progress",
            r["student_id"], r["name"], r["course"], r["batch"], r["email"], r["status"],
            _dt(r["marked_at"]), r["confidence"],
        ])
        row = ws[ws.max_row]
        fill = PRESENT_FILL if r["status"] == "Present" else ABSENT_FILL
        for cell in row:
            cell.border = BORDER
        row[10].fill = fill
        row[10].font = Font(bold=True)
        row[0].number_format = "yyyy-mm-dd"
        for i in (3, 4, 11):
            row[i].number_format = "yyyy-mm-dd hh:mm:ss"
        row[12].number_format = "0.0%"

    ws.freeze_panes = ws.cell(row=header_row + 1, column=1)
    if records:
        ws.auto_filter.ref = f"A{header_row}:{get_column_letter(len(headers))}{ws.max_row}"
    else:
        ws.append(["No attendance recorded for this date."])

    # ---- Summary sheet: one line per session
    sm = wb.create_sheet("Summary")
    _header(sm, ["Date", "Session #", "Course", "Start", "End", "Duration (min)",
                 "Enrolled", "Present", "Absent", "Attendance %"],
            (12, 10, 18, 20, 20, 14, 10, 10, 10, 13))
    for s in sessions:
        rows = [r for r in records if r["session_id"] == s["id"]]
        present = sum(r["status"] == "Present" for r in rows)
        absent = sum(r["status"] == "Absent" for r in rows)
        start, end = _dt(s["started_at"]), _dt(s["ended_at"])
        duration = round((end - start).total_seconds() / 60, 1) if end else None
        total = present + absent
        sm.append([start.date(), s["id"], s["course"] or "All courses", start,
                   end or "In progress", duration, total, present, absent,
                   present / total if total else None])
        row = sm[sm.max_row]
        for cell in row:
            cell.border = BORDER
        row[0].number_format = "yyyy-mm-dd"
        row[3].number_format = row[4].number_format = "yyyy-mm-dd hh:mm:ss"
        row[9].number_format = "0.0%"
    sm.freeze_panes = "A2"

    notes = wb.create_sheet("Notes")
    for line in (
        "Status: Present = recognised for "
        f"{config.RECOGNITION_CONFIRMATION_FRAMES} consecutive frames; "
        "Absent = enrolled in the session's course but not recognised.",
        "Time Marked = when the student was first seen in the confirming run of frames.",
        "Match Score = best cosine similarity between the live face and the student's "
        f"registered images (minimum to be recognised: {config.CONFIDENCE_THRESHOLD:.0%}). "
        "It is a similarity score, not a probability.",
        "Names and courses are recorded as they were at the time of the session.",
    ):
        notes.append([line])
    notes.column_dimensions["A"].width = 120
    return wb


def workbook_bytes(date=None):
    buffer = BytesIO()
    build_workbook(date).save(buffer)
    buffer.seek(0)
    return buffer


def save_daily_file(date):
    """Write attendance/attendance_<date>.xlsx. Returns (path, error_message)."""
    config.ATTENDANCE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.ATTENDANCE_DIR / f"attendance_{date}.xlsx"
    try:
        build_workbook(date).save(path)
        return path, None
    except PermissionError:
        return path, f"{path.name} is open in another program - close it so it can be updated."
