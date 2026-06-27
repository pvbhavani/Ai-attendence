import csv
import os
import sqlite3
from datetime import datetime, date
from io import StringIO

import cv2
import numpy as np
from flask import Flask, render_template_string, request, redirect, url_for, flash, session, Response


HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>AI Smart Attendance</title>
    <style>
      body { font-family: Arial, sans-serif; margin: 2rem; background: #f5f7fb; color: #1f2937; }
      .card { background: white; padding: 1.2rem; border-radius: 12px; box-shadow: 0 8px 24px rgba(0,0,0,0.08); margin-bottom: 1rem; }
      .grid { display: grid; gap: 1rem; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); }
      input, button, select { padding: 0.7rem; border-radius: 8px; border: 1px solid #cbd5e1; width: 100%; margin-top: 0.4rem; }
      button { background: #2563eb; color: white; cursor: pointer; border: none; }
      .muted { color: #64748b; font-size: 0.95rem; }
      table { width: 100%; border-collapse: collapse; }
      th, td { padding: 0.7rem; border-bottom: 1px solid #e2e8f0; text-align: left; }
      h1, h2 { margin-bottom: 0.5rem; }
    </style>
  </head>
  <body>
    <h1>AI Smart Attendance</h1>
    <p class="muted">Face recognition, automated attendance, reports, and admin management in one simple dashboard.</p>

    {% with messages = get_flashed_messages() %}
      {% if messages %}
        {% for msg in messages %}
          <div class="card" style="border-left: 5px solid #2563eb;">{{ msg }}</div>
        {% endfor %}
      {% endif %}
    {% endwith %}

    <div class="grid">
      <div class="card">
        <h2>Register Student</h2>
        <form method="post" action="{{ url_for('register_student') }}">
          <input name="student_id" placeholder="Student ID" required>
          <input name="name" placeholder="Full Name" required>
          <input name="course" placeholder="Course" required>
          <input name="department" placeholder="Department" required>
          <input name="email" placeholder="Email" required>
          <button type="submit">Register</button>
        </form>
      </div>

      <div class="card">
        <h2>Face Registration</h2>
        <form method="post" action="{{ url_for('register_face') }}" enctype="multipart/form-data">
          <input name="student_id" placeholder="Student ID" required>
          <input name="name" placeholder="Full Name" required>
          <input name="course" placeholder="Course" required>
          <input name="department" placeholder="Department" required>
          <input name="email" placeholder="Email" required>
          <input type="file" name="image" accept="image/*" required>
          <button type="submit">Register Face</button>
        </form>
      </div>

      <div class="card">
        <h2>Mark Attendance</h2>
        <form method="post" action="{{ url_for('mark_attendance') }}">
          <input name="student_id" placeholder="Student ID" required>
          <button type="submit">Mark Attendance</button>
        </form>
      </div>

      <div class="card">
        <h2>Recognize Face</h2>
        <form method="post" action="{{ url_for('recognize_face') }}" enctype="multipart/form-data">
          <input type="file" name="image" accept="image/*" required>
          <button type="submit">Recognize</button>
        </form>
      </div>

      <div class="card">
        <h2>Admin Login</h2>
        <form method="post" action="{{ url_for('admin_login') }}">
          <input name="username" placeholder="Username" required>
          <input name="password" type="password" placeholder="Password" required>
          <button type="submit">Login</button>
        </form>
        <p class="muted"><a href="{{ url_for('reports') }}">View reports</a> | <a href="{{ url_for('reports_export') }}">Export CSV</a></p>
      </div>
    </div>

    <div class="card">
      <h2>Students</h2>
      <table>
        <tr><th>ID</th><th>Name</th><th>Course</th><th>Department</th><th>Email</th></tr>
        {% for student in students %}
        <tr>
          <td>{{ student[0] }}</td>
          <td>{{ student[1] }}</td>
          <td>{{ student[2] }}</td>
          <td>{{ student[3] }}</td>
          <td>{{ student[4] }}</td>
        </tr>
        {% endfor %}
      </table>
    </div>

    <div class="card">
      <h2>Today’s Attendance</h2>
      <table>
        <tr><th>Student ID</th><th>Name</th><th>Time</th></tr>
        {% for record in attendance %}
        <tr>
          <td>{{ record[0] }}</td>
          <td>{{ record[1] }}</td>
          <td>{{ record[2] }}</td>
        </tr>
        {% endfor %}
      </table>
    </div>
  </body>
</html>
"""


def init_db(db_path):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS students (
            student_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            course TEXT NOT NULL,
            department TEXT NOT NULL,
            email TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            marked_at TEXT NOT NULL,
            attendance_date TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS face_samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            face_vector BLOB NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def create_app(db_path=None):
    app = Flask(__name__)
    app.secret_key = "dev-secret"
    app.config["ADMIN_USERNAME"] = "admin"
    app.config["ADMIN_PASSWORD"] = "admin123"

    if db_path is None:
        db_path = os.path.join(os.path.dirname(__file__), "attendance.db")
    init_db(db_path)

    def get_db():
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        return conn

    @app.route("/", methods=["GET"])
    def index():
        conn = get_db()
        students = conn.execute("SELECT student_id, name, course, department, email FROM students ORDER BY name").fetchall()
        attendance = conn.execute(
            "SELECT a.student_id, s.name, a.marked_at FROM attendance a JOIN students s ON s.student_id = a.student_id WHERE a.attendance_date = ? ORDER BY a.marked_at",
            (date.today().isoformat(),),
        ).fetchall()
        conn.close()
        return render_template_string(HTML_TEMPLATE, students=students, attendance=attendance)

    @app.route("/students", methods=["POST"])
    def register_student():
        student_id = request.form.get("student_id", "").strip()
        name = request.form.get("name", "").strip()
        course = request.form.get("course", "").strip()
        department = request.form.get("department", "").strip()
        email = request.form.get("email", "").strip()

        if not all([student_id, name, course, department, email]):
            flash("Please fill in all student details.")
            return redirect(url_for("index"))

        conn = get_db()
        conn.execute(
            "INSERT OR REPLACE INTO students (student_id, name, course, department, email) VALUES (?, ?, ?, ?, ?)",
            (student_id, name, course, department, email),
        )
        conn.commit()
        conn.close()
        flash(f"Student {name} registered successfully.")
        return redirect(url_for("index"))

    def mark_attendance_by_student(student_id):
        conn = get_db()
        student = conn.execute("SELECT student_id FROM students WHERE student_id = ?", (student_id,)).fetchone()
        if not student:
            conn.close()
            return False

        today = date.today().isoformat()
        existing = conn.execute(
            "SELECT 1 FROM attendance WHERE student_id = ? AND attendance_date = ?",
            (student_id, today),
        ).fetchone()
        if existing:
            conn.close()
            return False

        conn.execute(
            "INSERT INTO attendance (student_id, marked_at, attendance_date) VALUES (?, ?, ?)",
            (student_id, datetime.now().strftime("%H:%M:%S"), today),
        )
        conn.commit()
        conn.close()
        return True

    @app.route("/attendance", methods=["POST"])
    def mark_attendance():
        student_id = request.form.get("student_id", "").strip()
        if not student_id:
            flash("Please provide a student ID.")
            return redirect(url_for("index"))

        if mark_attendance_by_student(student_id):
            flash("Attendance marked successfully.")
        else:
            flash("Attendance could not be marked. Student may be missing or already marked.")
        return redirect(url_for("index"))

    def extract_face_vector(image_bytes):
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Unable to read image")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        if len(faces) == 0:
            face = cv2.resize(gray, (100, 100))
        else:
            x, y, w, h = max(faces, key=lambda item: item[2] * item[3])
            face = gray[y:y + h, x:x + w]
            face = cv2.resize(face, (100, 100))
        face = cv2.equalizeHist(face)
        face = face.astype(np.float32) / 255.0
        return face.flatten().tobytes()

    @app.route("/register_face", methods=["POST"])
    def register_face():
        student_id = request.form.get("student_id", "").strip()
        name = request.form.get("name", "").strip()
        course = request.form.get("course", "").strip()
        department = request.form.get("department", "").strip()
        email = request.form.get("email", "").strip()
        image_file = request.files.get("image")
        if not all([student_id, name, course, department, email]) or image_file is None:
            flash("Please provide full student details and a face image.")
            return redirect(url_for("index"))

        try:
            vector = extract_face_vector(image_file.read())
        except ValueError as exc:
            flash(str(exc))
            return redirect(url_for("index"))

        conn = get_db()
        conn.execute(
            "INSERT OR REPLACE INTO students (student_id, name, course, department, email) VALUES (?, ?, ?, ?, ?)",
            (student_id, name, course, department, email),
        )
        conn.execute("DELETE FROM face_samples WHERE student_id = ?", (student_id,))
        conn.execute("INSERT INTO face_samples (student_id, face_vector) VALUES (?, ?)", (student_id, vector))
        conn.commit()
        conn.close()
        flash("Face sample registered successfully.")
        return redirect(url_for("index"))

    @app.route("/recognize_face", methods=["POST"])
    def recognize_face():
        image_file = request.files.get("image")
        if image_file is None:
            flash("Please upload an image to recognize.")
            return redirect(url_for("index"))

        try:
            probe_vector = extract_face_vector(image_file.read())
        except ValueError as exc:
            flash(str(exc))
            return redirect(url_for("index"))

        conn = get_db()
        samples = conn.execute("SELECT student_id, face_vector FROM face_samples").fetchall()
        conn.close()
        best_match = None
        best_distance = None
        probe = np.frombuffer(probe_vector, dtype=np.uint8)
        for student_id, stored_vector in samples:
            stored = np.frombuffer(stored_vector, dtype=np.uint8)
            if stored.shape != probe.shape:
                continue
            distance = np.linalg.norm(stored.astype(float) - probe.astype(float))
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_match = student_id

        if best_match and (best_distance is None or best_distance < 50000):
            success = mark_attendance_by_student(best_match)
            if success:
                flash(f"Face recognized as {best_match}. Attendance marked automatically.")
            else:
                flash(f"Face recognized as {best_match}. Attendance was already marked today.")
            return redirect(url_for("index"))

        flash("Face not recognized. Please register a sample first.")
        return redirect(url_for("index"))

    @app.route("/admin_login", methods=["GET", "POST"])
    def admin_login():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "").strip()
            if username == app.config["ADMIN_USERNAME"] and password == app.config["ADMIN_PASSWORD"]:
                session["is_admin"] = True
                flash("Admin login successful.")
                return redirect(url_for("admin_dashboard"))
            flash("Invalid admin credentials.")
        return redirect(url_for("index"))

    @app.route("/admin_dashboard")
    def admin_dashboard():
        if not session.get("is_admin"):
            flash("Please log in as admin first.")
            return redirect(url_for("index"))

        conn = get_db()
        student_count = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        attendance_count = conn.execute("SELECT COUNT(*) FROM attendance").fetchone()[0]
        conn.close()
        return render_template_string(
            """
            <h1>Admin Dashboard</h1>
            <p>Students: {{ student_count }}</p>
            <p>Attendance records: {{ attendance_count }}</p>
            <p><a href="{{ url_for('index') }}">Back to dashboard</a></p>
            """,
            student_count=student_count,
            attendance_count=attendance_count,
        )

    @app.route("/reports")
    def reports():
        conn = get_db()
        monthly = conn.execute(
            "SELECT attendance_date, COUNT(*) FROM attendance GROUP BY attendance_date ORDER BY attendance_date DESC"
        ).fetchall()
        conn.close()
        return render_template_string(
            """
            <h1>Reports</h1>
            <ul>
            {% for row in monthly %}
              <li>{{ row[0] }}: {{ row[1] }} present</li>
            {% endfor %}
            </ul>
            <a href="{{ url_for('index') }}">Back to dashboard</a>
            """,
            monthly=monthly,
        )

    @app.route("/reports/export")
    def reports_export():
        conn = get_db()
        rows = conn.execute(
            "SELECT a.student_id, s.name, a.attendance_date, a.marked_at FROM attendance a JOIN students s ON s.student_id = a.student_id ORDER BY a.attendance_date DESC, a.marked_at"
        ).fetchall()
        conn.close()

        buffer = StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["student_id", "name", "attendance_date", "marked_at"])
        for row in rows:
            writer.writerow([row[0], row[1], row[2], row[3]])

        output = buffer.getvalue().encode("utf-8")
        return Response(output, mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=attendance_report.csv"})

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
