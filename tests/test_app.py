import io
import os

import cv2
import numpy as np


def test_app_loads_and_dashboard_works(tmp_path):
    from app import create_app

    db_path = tmp_path / "attendance.db"
    app = create_app(db_path=str(db_path))
    app.config["TESTING"] = True
    client = app.test_client()

    response = client.get("/")
    assert response.status_code == 200
    assert b"AI Smart Attendance" in response.data


def test_student_registration_and_attendance_flow(tmp_path):
    from app import create_app

    db_path = tmp_path / "attendance.db"
    app = create_app(db_path=str(db_path))
    app.config["TESTING"] = True
    client = app.test_client()

    register_response = client.post(
        "/students",
        data={
            "student_id": "S100",
            "name": "Asha Rao",
            "course": "Computer Science",
            "department": "CSE",
            "email": "asha@example.com",
        },
        follow_redirects=True,
    )

    assert register_response.status_code == 200
    assert b"Asha Rao" in register_response.data

    attendance_response = client.post(
        "/attendance",
        data={"student_id": "S100"},
        follow_redirects=True,
    )

    assert attendance_response.status_code == 200
    assert b"Attendance marked" in attendance_response.data
    assert os.path.exists(db_path)


def test_face_registration_and_recognition_flow(tmp_path):
    from app import create_app

    db_path = tmp_path / "attendance.db"
    app = create_app(db_path=str(db_path))
    app.config["TESTING"] = True
    client = app.test_client()

    img = np.full((120, 120, 3), 240, dtype=np.uint8)
    cv2.rectangle(img, (30, 25), (90, 95), (200, 200, 200), -1)
    cv2.circle(img, (50, 50), 6, (0, 0, 0), -1)
    cv2.circle(img, (70, 50), 6, (0, 0, 0), -1)
    cv2.rectangle(img, (55, 70), (65, 85), (0, 0, 0), -1)
    _, buffer = cv2.imencode(".png", img)

    register_face_response = client.post(
        "/register_face",
        data={
            "student_id": "S200",
            "name": "Ravi Kumar",
            "course": "AI",
            "department": "CSE",
            "email": "ravi@example.com",
            "image": (io.BytesIO(buffer), "face.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )

    assert register_face_response.status_code == 200
    assert b"Face sample registered" in register_face_response.data

    recognize_response = client.post(
        "/recognize_face",
        data={"image": (io.BytesIO(buffer), "face.png")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )

    assert recognize_response.status_code == 200
    assert b"recognized" in recognize_response.data.lower()


def test_admin_login_and_csv_export(tmp_path):
    from app import create_app

    db_path = tmp_path / "attendance.db"
    app = create_app(db_path=str(db_path))
    app.config["TESTING"] = True
    client = app.test_client()

    login_response = client.post(
        "/admin_login",
        data={"username": "admin", "password": "admin123"},
        follow_redirects=True,
    )

    assert login_response.status_code == 200
    assert b"Admin Dashboard" in login_response.data

    export_response = client.get("/reports/export")
    assert export_response.status_code == 200
    assert b"student_id" in export_response.data.lower()
