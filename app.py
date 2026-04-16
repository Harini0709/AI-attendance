import os
import re
import cv2
import fitz
import shutil
import sqlite3
import zipfile
import numpy as np
import pandas as pd
import pytesseract

from datetime import datetime
from typing import List, Dict, Any

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


# =========================================================
# CONFIG
# =========================================================
APP_TITLE = "Fast AI Attendance System"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
DATA_DIR = os.path.join(BASE_DIR, "data")
STUDENTS_DIR = os.path.join(DATA_DIR, "students")
EMBEDDINGS_DIR = os.path.join(DATA_DIR, "embeddings")
REPORTS_DIR = os.path.join(DATA_DIR, "reports")
DB_PATH = os.path.join(DATA_DIR, "attendance.db")

# If pytesseract gives error, uncomment and set correct path:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

for path in [UPLOAD_DIR, DATA_DIR, STUDENTS_DIR, EMBEDDINGS_DIR, REPORTS_DIR]:
    os.makedirs(path, exist_ok=True)

app = FastAPI(title=APP_TITLE)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

face_app = None


# =========================================================
# DATABASE
# =========================================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            student_id INTEGER,
            student_name TEXT,
            date TEXT,
            month TEXT,
            status TEXT,
            PRIMARY KEY(student_id, date)
        )
    """)
    conn.commit()
    conn.close()


init_db()


def mark_attendance(student_id: int, student_name: str, status: str):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    date = datetime.now().strftime("%Y-%m-%d")
    month = datetime.now().strftime("%Y-%m")

    cur.execute("""
        INSERT INTO attendance (student_id, student_name, date, month, status)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(student_id, date)
        DO UPDATE SET
            student_name = excluded.student_name,
            month = excluded.month,
            status = excluded.status
    """, (student_id, student_name, date, month, status))

    conn.commit()
    conn.close()


def delete_attendance_by_month(month: str):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("DELETE FROM attendance WHERE month = ?", (month,))
    deleted_count = cur.rowcount
    conn.commit()
    conn.close()
    return deleted_count


# =========================================================
# HELPERS
# =========================================================
def clean_name(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_name(text: str) -> str:
    text = clean_name(text)
    text = re.sub(r"[^A-Za-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def safe_filename(name: str) -> str:
    chars = []
    for ch in clean_name(name):
        if ch.isalnum() or ch in (" ", "_", "-"):
            chars.append(ch)
    out = "".join(chars).strip()
    return out if out else "student"


def clear_folder(folder_path: str):
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    os.makedirs(folder_path, exist_ok=True)


def save_upload_file(upload_file: UploadFile, save_path: str):
    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None:
        return -1.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return -1.0
    return float(np.dot(a, b) / denom)


def sort_reading_order(items, y_key="y", x_key="x", bucket=25):
    return sorted(items, key=lambda item: (round(item[y_key] / bucket), item[x_key]))


def render_page_bgr(page, zoom=2.0):
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR), zoom
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR), zoom


def valid_photo_crop(img: np.ndarray) -> bool:
    if img is None or img.size == 0:
        return False

    h, w = img.shape[:2]
    if h < 40 or w < 40:
        return False

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if gray.std() < 2:
        return False

    return True


def preprocess_for_ocr(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1.8, fy=1.8, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def ocr_name_from_strip(strip_img: np.ndarray) -> str:
    if strip_img is None or strip_img.size == 0:
        return ""
    try:
        proc = preprocess_for_ocr(strip_img)
        text = pytesseract.image_to_string(proc, config="--oem 3 --psm 7")
        text = normalize_name(text)
        if len(text) < 3:
            return ""
        return text
    except Exception:
        return ""


def crop_from_rendered_page(page_bgr: np.ndarray, rect, zoom: float, pad: int = 3):
    x1 = max(0, int(rect.x0 * zoom) - pad)
    y1 = max(0, int(rect.y0 * zoom) - pad)
    x2 = min(page_bgr.shape[1], int(rect.x1 * zoom) + pad)
    y2 = min(page_bgr.shape[0], int(rect.y1 * zoom) + pad)

    if x2 <= x1 or y2 <= y1:
        return None

    return page_bgr[y1:y2, x1:x2].copy()


# =========================================================
# INSIGHTFACE
# =========================================================
def get_face_app():
    global face_app
    if face_app is None:
        from insightface.app import FaceAnalysis
        face_app = FaceAnalysis(name="buffalo_s")
        face_app.prepare(ctx_id=-1, det_size=(640, 640))
    return face_app


# =========================================================
# PDF TEXT NAMES
# =========================================================
def extract_names_from_pdf_text(page) -> List[str]:
    names = []
    skip_words = {
        "IT", "CSE", "ECE", "EEE", "MECH", "AIDS", "AI", "DS", "AI DS",
        "DEPARTMENT", "NAME", "REGISTER", "ROLL", "NO", "STUDENT", "CLASS"
    }

    try:
        blocks = page.get_text("blocks")
    except Exception:
        return []

    for block in blocks:
        try:
            x0, y0, x1, y1, text, *_ = block
        except Exception:
            continue

        if not text:
            continue

        for line in text.split("\n"):
            line = normalize_name(line)
            if not line or len(line) < 3:
                continue
            if line.upper() in skip_words:
                continue
            if any(ch.isalpha() for ch in line):
                names.append({
                    "text": line,
                    "x": float(x0),
                    "y": float(y0)
                })

    unique = []
    seen = set()
    for item in sort_reading_order(names):
        key = item["text"].lower()
        if key not in seen:
            seen.add(key)
            unique.append(item["text"])

    return unique


# =========================================================
# PDF EXTRACTION - FAST VERSION
# =========================================================
def extract_students_from_pdf(pdf_path: str):
    students = []
    student_id = 1

    doc = fitz.open(pdf_path)

    for page_index in range(len(doc)):
        page = doc[page_index]
        page_bgr, zoom = render_page_bgr(page, zoom=2.0)
        text_names = extract_names_from_pdf_text(page)

        page_images = page.get_images(full=True)

        image_entries = []
        seen_rects = set()

        for item in page_images:
            try:
                xref = item[0]
                rects = page.get_image_rects(xref)
            except Exception:
                continue

            for rect in rects:
                try:
                    rect_key = (
                        round(rect.x0, 1),
                        round(rect.y0, 1),
                        round(rect.x1, 1),
                        round(rect.y1, 1),
                    )
                    if rect_key in seen_rects:
                        continue
                    seen_rects.add(rect_key)

                    w = rect.x1 - rect.x0
                    h = rect.y1 - rect.y0
                    if w < 20 or h < 20:
                        continue

                    crop = crop_from_rendered_page(page_bgr, rect, zoom=zoom, pad=3)
                    if crop is None or not valid_photo_crop(crop):
                        continue

                    ch, cw = crop.shape[:2]
                    if cw < 140 or ch < 140:
                        scale = max(140 / max(cw, 1), 140 / max(ch, 1))
                        crop = cv2.resize(
                            crop,
                            (max(140, int(cw * scale)), max(140, int(ch * scale))),
                            interpolation=cv2.INTER_CUBIC
                        )

                    ocr_name = ""
                    if len(text_names) == 0:
                        rx1 = int(rect.x0 * zoom)
                        ry2 = int(rect.y1 * zoom)
                        rx2 = int(rect.x1 * zoom)

                        strip_top = min(page_bgr.shape[0], ry2 + 4)
                        strip_bottom = min(page_bgr.shape[0], ry2 + int((rect.y1 - rect.y0) * zoom * 0.35) + 30)
                        strip_left = max(0, rx1 - 8)
                        strip_right = min(page_bgr.shape[1], rx2 + 8)

                        if strip_bottom > strip_top and strip_right > strip_left:
                            name_strip = page_bgr[strip_top:strip_bottom, strip_left:strip_right].copy()
                            ocr_name = ocr_name_from_strip(name_strip)

                    image_entries.append({
                        "img": crop,
                        "x": float(rect.x0),
                        "y": float(rect.y0),
                        "ocr_name": ocr_name
                    })

                except Exception:
                    continue

        image_entries = sort_reading_order(image_entries)

        if not image_entries:
            continue

        final_names = []

        if text_names and len(text_names) >= len(image_entries):
            final_names = text_names[:len(image_entries)]
        else:
            used = set()
            for idx, item in enumerate(image_entries, start=1):
                name = ""

                if item["ocr_name"]:
                    candidate = item["ocr_name"]
                    if candidate.lower() not in used:
                        name = candidate
                        used.add(candidate.lower())

                if not name and idx <= len(text_names):
                    candidate = text_names[idx - 1]
                    if candidate.lower() not in used:
                        name = candidate
                        used.add(candidate.lower())

                if not name:
                    name = f"Student_{page_index + 1}_{idx}"

                final_names.append(name)

        for i, item in enumerate(image_entries):
            try:
                student_name = final_names[i]
                safe_name = safe_filename(student_name)
                final_path = os.path.join(STUDENTS_DIR, f"{student_id}_{safe_name}.jpg")

                ok = cv2.imwrite(final_path, item["img"])
                if not ok:
                    continue

                students.append({
                    "id": student_id,
                    "name": student_name,
                    "photo_path": final_path,
                    "page": page_index + 1
                })

                student_id += 1

            except Exception:
                continue

    doc.close()
    return students


# =========================================================
# EMBEDDINGS
# =========================================================
def augment_image(img: np.ndarray) -> List[np.ndarray]:
    variants = [img]

    bright = cv2.convertScaleAbs(img, alpha=1.06, beta=8)
    variants.append(bright)

    enlarged = cv2.resize(img, None, fx=1.25, fy=1.25, interpolation=cv2.INTER_CUBIC)
    variants.append(enlarged)

    return variants


def extract_best_embedding(image_bgr: np.ndarray):
    if image_bgr is None or image_bgr.size == 0:
        return None, None

    app_model = get_face_app()

    try:
        faces = app_model.get(image_bgr)
    except Exception:
        faces = []

    if not faces:
        h, w = image_bgr.shape[:2]
        if w < 160 or h < 160:
            enlarged = cv2.resize(
                image_bgr,
                (max(160, w * 2), max(160, h * 2)),
                interpolation=cv2.INTER_CUBIC
            )
            try:
                faces = app_model.get(enlarged)
            except Exception:
                faces = []

    if not faces:
        return None, None

    best_face = max(
        faces,
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
    )

    embedding = best_face.embedding
    bbox = best_face.bbox.astype(int).tolist()
    return embedding, bbox


def build_student_embeddings(students: List[Dict[str, Any]]):
    saved = []
    failed = []

    for student in students:
        img = cv2.imread(student["photo_path"])
        if img is None:
            failed.append({"name": student["name"], "reason": "image_read_failed"})
            continue

        variants = augment_image(img)
        emb_list = []

        for var_img in variants:
            emb, _ = extract_best_embedding(var_img)
            if emb is not None:
                emb_list.append(emb)

        if not emb_list:
            failed.append({"name": student["name"], "reason": "no_face_embedding"})
            continue

        emb_array = np.stack(emb_list)
        emb_path = os.path.join(EMBEDDINGS_DIR, f'{student["id"]}.npy')
        np.save(emb_path, emb_array)

        saved.append({
            "id": student["id"],
            "name": student["name"],
            "photo_path": student["photo_path"],
            "embedding_path": emb_path
        })

    meta_path = os.path.join(EMBEDDINGS_DIR, "students_meta.csv")
    pd.DataFrame(saved).to_csv(meta_path, index=False)

    return saved, failed


def load_student_embeddings():
    meta_path = os.path.join(EMBEDDINGS_DIR, "students_meta.csv")
    if not os.path.exists(meta_path):
        return []

    try:
        df = pd.read_csv(meta_path)
    except Exception:
        return []

    records = []
    for _, row in df.iterrows():
        try:
            emb = np.load(row["embedding_path"])
            records.append({
                "id": int(row["id"]),
                "name": row["name"],
                "photo_path": row["photo_path"],
                "embeddings": emb
            })
        except Exception:
            continue

    return records


# =========================================================
# MATCHING
# =========================================================
def best_similarity(student_embeddings: np.ndarray, face_embedding: np.ndarray) -> float:
    if student_embeddings.ndim == 1:
        return cosine_similarity(student_embeddings, face_embedding)

    scores = [cosine_similarity(e, face_embedding) for e in student_embeddings]
    return max(scores) if scores else -1.0


def match_classroom_image(image_path: str, similarity_threshold: float = 0.45):
    known_students = load_student_embeddings()

    if not known_students:
        return {
            "present": [],
            "absent": [],
            "unknown": [],
            "details": [],
            "annotated_path": None
        }

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not read classroom image")

    h, w = img.shape[:2]
    max_width = 1000
    scale_x = 1.0
    scale_y = 1.0

    if w > max_width:
        new_w = max_width
        new_h = int(h * (new_w / w))
        scale_x = w / new_w
        scale_y = h / new_h
        img_small = cv2.resize(img, (new_w, new_h))
    else:
        img_small = img.copy()

    try:
        faces = get_face_app().get(img_small)
    except Exception:
        faces = []

    present = []
    unknown = []
    matched_ids = set()
    details = []

    annotated = img.copy()

    for face in faces:
        emb = face.embedding
        x1, y1, x2, y2 = map(int, face.bbox)

        x1o = int(x1 * scale_x)
        y1o = int(y1 * scale_y)
        x2o = int(x2 * scale_x)
        y2o = int(y2 * scale_y)

        best_name = "Unknown"
        best_id = None
        best_score = -1.0
        second_best = -1.0

        for student in known_students:
            score = best_similarity(student["embeddings"], emb)

            if score > best_score:
                second_best = best_score
                best_score = score
                best_name = student["name"]
                best_id = student["id"]
            elif score > second_best:
                second_best = score

        gap = best_score - second_best if second_best >= 0 else best_score

        if best_score >= similarity_threshold and gap >= 0.015:
            if best_id not in matched_ids:
                matched_ids.add(best_id)
                present.append(best_name)
                label = f"{best_name} ({best_score:.2f})"
                color = (34, 197, 94)
            else:
                unknown.append("Duplicate/Already Matched")
                label = f"Duplicate ({best_score:.2f})"
                color = (249, 115, 22)
        else:
            unknown.append("Unknown")
            label = f"Unknown ({best_score:.2f})"
            color = (239, 68, 68)

        cv2.rectangle(annotated, (x1o, y1o), (x2o, y2o), color, 2)
        cv2.putText(
            annotated,
            label,
            (x1o, max(25, y1o - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    absent = []
    for student in known_students:
        if student["id"] not in matched_ids:
            absent.append(student["name"])

    for student in known_students:
        status = "Present" if student["name"] in present else "Absent"
        mark_attendance(student["id"], student["name"], status)

    annotated_path = os.path.join(REPORTS_DIR, "annotated_classroom.jpg")
    cv2.imwrite(annotated_path, annotated)

    return {
        "present": present,
        "absent": absent,
        "unknown": unknown,
        "details": details,
        "annotated_path": annotated_path
    }


# =========================================================
# REPORTS
# =========================================================
def get_attendance_by_month(month: str):
    conn = sqlite3.connect(DB_PATH)

    df = pd.read_sql_query(
        "SELECT student_id, student_name, date, month, status FROM attendance WHERE month = ? ORDER BY date ASC, student_name ASC",
        conn,
        params=(month,)
    )

    conn.close()

    if df.empty:
        return {
            "student_summary": [],
            "daily_summary": [],
            "danger_zone": []
        }

    student_summary = df.groupby(["student_id", "student_name"]).agg(
        total_days=("date", "nunique"),
        present_days=("status", lambda x: int((x == "Present").sum())),
        absent_days=("status", lambda x: int((x == "Absent").sum()))
    ).reset_index()

    student_summary["Attendance %"] = (
        (student_summary["present_days"] / student_summary["total_days"]) * 100
    ).round(2)

    student_summary["Danger Zone"] = student_summary["Attendance %"].apply(
        lambda x: "Yes" if x < 65 else "No"
    )

    student_summary = student_summary.rename(columns={
        "student_id": "Student ID",
        "student_name": "Student",
        "total_days": "Total Days",
        "present_days": "Present Days",
        "absent_days": "Absent Days"
    })

    student_summary = student_summary.sort_values(
        by=["Attendance %", "Student"],
        ascending=[False, True]
    )

    daily_summary = df.groupby("date").agg(
        Present=("status", lambda x: int((x == "Present").sum())),
        Absent=("status", lambda x: int((x == "Absent").sum()))
    ).reset_index()

    daily_summary["Total"] = daily_summary["Present"] + daily_summary["Absent"]
    daily_summary = daily_summary.sort_values("date")

    danger_zone = student_summary[student_summary["Danger Zone"] == "Yes"][
        ["Student ID", "Student", "Attendance %"]
    ].to_dict(orient="records")

    return {
        "student_summary": student_summary.to_dict(orient="records"),
        "daily_summary": daily_summary.to_dict(orient="records"),
        "danger_zone": danger_zone
    }


def get_attendance_by_date(date_str: str):
    conn = sqlite3.connect(DB_PATH)

    df = pd.read_sql_query(
        "SELECT student_id, student_name, date, month, status FROM attendance WHERE date = ? ORDER BY student_name ASC",
        conn,
        params=(date_str,)
    )

    conn.close()

    if df.empty:
        return {
            "date": date_str,
            "present": [],
            "absent": [],
            "records": []
        }

    present = df[df["status"] == "Present"]["student_name"].tolist()
    absent = df[df["status"] == "Absent"]["student_name"].tolist()

    return {
        "date": date_str,
        "present": present,
        "absent": absent,
        "records": df.to_dict(orient="records")
    }


# =========================================================
# RESPONSE MODEL
# =========================================================
class MatchResponse(BaseModel):
    present: List[str]
    absent: List[str]
    unknown: List[str]
    details: List[Dict[str, Any]]
    annotated_image: str


# =========================================================
# HTML FRONTEND
# =========================================================
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8" />
    <title>Fast AI Attendance System</title>
    <style>
        * {
            box-sizing: border-box;
        }

        body {
            margin: 0;
            font-family: 'Segoe UI', Arial, sans-serif;
            background: linear-gradient(135deg, #eef2ff 0%, #f8fafc 50%, #ecfeff 100%);
            color: #0f172a;
        }

        .header {
            background: linear-gradient(135deg, #2563eb, #7c3aed);
            color: white;
            padding: 30px 20px;
            text-align: center;
            box-shadow: 0 8px 24px rgba(0,0,0,0.12);
        }

        .header h1 {
            margin: 0;
            font-size: 34px;
            font-weight: 700;
        }

        .header p {
            margin: 8px 0 0;
            opacity: 0.92;
            font-size: 15px;
        }

        .container {
            max-width: 1180px;
            margin: 28px auto;
            padding: 20px;
        }

        .card {
            background: rgba(255,255,255,0.95);
            padding: 24px;
            border-radius: 20px;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
            margin-bottom: 22px;
            border: 1px solid rgba(226, 232, 240, 0.8);
        }

        h2 {
            margin-top: 0;
            color: #1e293b;
        }

        .subtext {
            color: #64748b;
            font-size: 14px;
            margin-bottom: 14px;
        }

        .btn {
            background: linear-gradient(135deg, #2563eb, #1d4ed8);
            color: white;
            border: none;
            padding: 12px 18px;
            border-radius: 12px;
            cursor: pointer;
            margin-top: 10px;
            margin-right: 10px;
            font-weight: 600;
            transition: 0.2s ease;
            box-shadow: 0 8px 18px rgba(37, 99, 235, 0.20);
        }

        .btn:hover {
            transform: translateY(-1px);
            opacity: 0.96;
        }

        .btn.green {
            background: linear-gradient(135deg, #16a34a, #15803d);
            box-shadow: 0 8px 18px rgba(22, 163, 74, 0.18);
        }

        .btn.purple {
            background: linear-gradient(135deg, #7c3aed, #6d28d9);
            box-shadow: 0 8px 18px rgba(124, 58, 237, 0.18);
        }

        input[type="file"], input[type="number"], input[type="text"] {
            display: block;
            width: 100%;
            margin-top: 10px;
            margin-bottom: 10px;
            padding: 12px;
            border: 1px solid #cbd5e1;
            border-radius: 12px;
            background: #fff;
            font-size: 14px;
        }

        .result {
            background: #f8fafc;
            padding: 16px;
            border-radius: 14px;
            margin-top: 15px;
            white-space: pre-wrap;
            overflow-x: auto;
            border: 1px solid #e2e8f0;
        }

        .row {
            display: flex;
            gap: 18px;
            flex-wrap: wrap;
        }

        .box {
            flex: 1;
            min-width: 200px;
            padding: 18px;
            border-radius: 16px;
            color: white;
            box-shadow: 0 8px 20px rgba(0,0,0,0.12);
        }

        .present-box {
            background: linear-gradient(135deg, #22c55e, #15803d);
        }

        .absent-box {
            background: linear-gradient(135deg, #ef4444, #b91c1c);
        }

        .unknown-box {
            background: linear-gradient(135deg, #f59e0b, #d97706);
        }

        .metric-card {
            flex: 1;
            min-width: 180px;
            color: white;
            padding: 18px;
            border-radius: 16px;
            box-shadow: 0 8px 20px rgba(0,0,0,0.10);
        }

        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
            background: white;
            border-radius: 14px;
            overflow: hidden;
        }

        table, th, td {
            border: 1px solid #dbeafe;
        }

        th {
            background: #e0e7ff;
            color: #1e293b;
        }

        th, td {
            padding: 11px;
            text-align: left;
        }

        img {
            max-width: 100%;
            border-radius: 14px;
            margin-top: 12px;
            border: 1px solid #cbd5e1;
        }

        ul {
            padding-left: 20px;
        }

        pre {
            white-space: pre-wrap;
            word-break: break-word;
        }

        canvas {
            max-width: 100%;
            background: #fff;
            border-radius: 14px;
            border: 1px solid #e2e8f0;
        }
    </style>
</head>
<body>

<div class="header">
    <h1>Fast AI Attendance System</h1>
    <p>Professional Attendance Dashboard with PDF Student Extraction and Classroom Matching</p>
</div>

<div class="container">
    <div class="card">
        <h2>1. Upload Student PDF</h2>
        <div class="subtext">Upload the student PDF and generate student embeddings</div>
        <input type="file" id="pdfFile" accept=".pdf" />
        <button class="btn" onclick="uploadPdf()">Process PDF</button>
        <div id="pdfResult" class="result"></div>
    </div>

    <div class="card">
        <h2>2. Upload Classroom Image</h2>
        <div class="subtext">Upload a classroom image and match faces with students</div>
        <input type="file" id="classFile" accept=".jpg,.jpeg,.png" />
        <label><b>Threshold</b></label>
        <input type="number" id="threshold" step="0.01" value="0.45" />
        <button class="btn" onclick="matchClassroom()">Match Classroom</button>
        <div id="matchResult" class="result"></div>
        <div id="annotatedPreview"></div>
    </div>

    <div class="card" style="background: linear-gradient(135deg, #ffffff, #f8fafc);">
        <h2>3. Monthly Attendance Dashboard</h2>
        <div class="subtext">Load monthly attendance and export Excel report</div>
        <input type="text" id="monthInput" placeholder="YYYY-MM" />
        <button class="btn green" onclick="loadMonthly()">Load Monthly Attendance</button>
        <button class="btn purple" onclick="downloadExcel()">Download Excel</button>
        <button class="btn" style="background:linear-gradient(135deg,#dc2626,#b91c1c);" onclick="deleteMonth()">Delete Month Attendance</button>
        <button class="btn" style="background:linear-gradient(135deg,#0f766e,#115e59);" onclick="downloadDailyExcel()">Download Daily Report</button>

        <div id="monthlyCards" style="margin-top:15px;"></div>

        <div class="result" style="margin-top:15px; background:#ffffff;">
            <h3 style="color:#0f172a;">Per Day Attendance Graph</h3>
            <canvas id="attendanceChart" width="1000" height="320"></canvas>
        </div>

        <div id="dangerZoneBox" class="result" style="margin-top:15px; background:#fff7ed;"></div>
        <div id="monthlyResult" class="result" style="margin-top:15px; background:#f8fafc;"></div>
    </div>
</div>

<script>
async function uploadPdf() {
    const fileInput = document.getElementById("pdfFile");
    const resultDiv = document.getElementById("pdfResult");
    resultDiv.innerHTML = "Processing PDF...";

    if (!fileInput.files.length) {
        resultDiv.innerHTML = "Please choose a PDF file";
        return;
    }

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    try {
        const res = await fetch("/upload-pdf", {
            method: "POST",
            body: formData
        });

        const data = await res.json();

        if (!res.ok) {
            resultDiv.innerHTML = "<pre>Error: " + JSON.stringify(data, null, 2) + "</pre>";
            return;
        }

        let html = "";
        html += "<b>Message:</b> " + data.message + "<br>";
        html += "<b>Total Students Found:</b> " + data.total_students_found + "<br>";
        html += "<b>Embeddings Created:</b> " + data.embeddings_created + "<br><br>";

        if (data.failed_embeddings && data.failed_embeddings.length > 0) {
            html += "<b>Failed Embeddings:</b><pre>" + JSON.stringify(data.failed_embeddings, null, 2) + "</pre>";
        }

        if (data.students && data.students.length > 0) {
            html += "<b>Students:</b><ul>";
            for (const s of data.students) {
                html += "<li>" + s.id + " - " + s.name + "</li>";
            }
            html += "</ul>";
        }

        html += '<br><a href="/students/download-all" target="_blank">Download All Student Photos</a>';
        resultDiv.innerHTML = html;
    } catch (err) {
        resultDiv.innerHTML = "Error: " + err;
    }
}

async function matchClassroom() {
    const fileInput = document.getElementById("classFile");
    const threshold = document.getElementById("threshold").value;
    const resultDiv = document.getElementById("matchResult");
    const previewDiv = document.getElementById("annotatedPreview");

    resultDiv.innerHTML = "Matching classroom...";
    previewDiv.innerHTML = "";

    if (!fileInput.files.length) {
        resultDiv.innerHTML = "Please choose a classroom image";
        return;
    }

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    formData.append("threshold", threshold);

    try {
        const res = await fetch("/match-classroom", {
            method: "POST",
            body: formData
        });

        const data = await res.json();

        if (!res.ok) {
            resultDiv.innerHTML = "<pre>Error: " + JSON.stringify(data, null, 2) + "</pre>";
            return;
        }

        let html = "";
        html += "<div class='row'>";
        html += "<div class='box present-box'><b>Present</b><br><span style='font-size:28px;'>" + data.present.length + "</span></div>";
        html += "<div class='box absent-box'><b>Absent</b><br><span style='font-size:28px;'>" + data.absent.length + "</span></div>";
        html += "<div class='box unknown-box'><b>Unknown</b><br><span style='font-size:28px;'>" + data.unknown.length + "</span></div>";
        html += "</div><br>";

        html += "<b>Present Students:</b><ul>";
        for (const x of data.present) html += "<li>" + x + "</li>";
        html += "</ul>";

        html += "<b>Absent Students:</b><ul>";
        for (const x of data.absent) html += "<li>" + x + "</li>";
        html += "</ul>";

        html += "<b>Unknown:</b><ul>";
        for (const x of data.unknown) html += "<li>" + x + "</li>";
        html += "</ul>";

        html += '<a href="/download-annotated" target="_blank">Download Annotated Image</a>';

        resultDiv.innerHTML = html;

        if (data.annotated_image) {
            previewDiv.innerHTML = '<img src="/download-annotated?ts=' + new Date().getTime() + '" alt="Annotated Image">';
        }
    } catch (err) {
        resultDiv.innerHTML = "Error: " + err;
    }
}

async function loadMonthly() {
    const month = document.getElementById("monthInput").value.trim();
    const resultDiv = document.getElementById("monthlyResult");
    const cardsDiv = document.getElementById("monthlyCards");
    const dangerDiv = document.getElementById("dangerZoneBox");

    resultDiv.innerHTML = "Loading monthly attendance...";
    cardsDiv.innerHTML = "";
    dangerDiv.innerHTML = "";

    try {
        const url = month
            ? "/attendance/monthly?month=" + encodeURIComponent(month)
            : "/attendance/monthly";

        const res = await fetch(url);
        const data = await res.json();

        const studentSummary = data.student_summary || [];
        const dailySummary = data.daily_summary || [];
        const dangerZone = data.danger_zone || [];

        if (studentSummary.length === 0 && dailySummary.length === 0) {
            resultDiv.innerHTML = "No attendance data found";
            drawAttendanceChart([]);
            return;
        }

        let totalStudents = studentSummary.length;
        let avgAttendance = 0;

        if (studentSummary.length > 0) {
            avgAttendance =
                studentSummary.reduce((sum, s) => sum + Number(s["Attendance %"] || 0), 0) / studentSummary.length;
            avgAttendance = avgAttendance.toFixed(2);
        }

        cardsDiv.innerHTML = `
            <div class="row">
                <div class="metric-card" style="background:linear-gradient(135deg,#2563eb,#1d4ed8);">
                    <div style="font-size:14px;">Total Students</div>
                    <div style="font-size:28px;font-weight:bold;">${totalStudents}</div>
                </div>
                <div class="metric-card" style="background:linear-gradient(135deg,#16a34a,#15803d);">
                    <div style="font-size:14px;">Average Attendance</div>
                    <div style="font-size:28px;font-weight:bold;">${avgAttendance}%</div>
                </div>
                <div class="metric-card" style="background:linear-gradient(135deg,#ea580c,#c2410c);">
                    <div style="font-size:14px;">Danger Zone Students</div>
                    <div style="font-size:28px;font-weight:bold;">${dangerZone.length}</div>
                </div>
            </div>
        `;

        if (dangerZone.length > 0) {
            let dzHtml = "<h3 style='color:#c2410c;'>Danger Zone Students (&lt; 65%)</h3><ul>";
            for (const student of dangerZone) {
                dzHtml += `<li><b>${student["Student"]}</b> - ${student["Attendance %"]}%</li>`;
            }
            dzHtml += "</ul>";
            dangerDiv.innerHTML = dzHtml;
        } else {
            dangerDiv.innerHTML = "<h3 style='color:#15803d;'>No students in danger zone</h3>";
        }

        let html = "<h3 style='color:#0f172a;'>Student Summary</h3>";
        html += "<table><thead><tr><th>Student ID</th><th>Student</th><th>Total Days</th><th>Present Days</th><th>Absent Days</th><th>Attendance %</th><th>Danger Zone</th></tr></thead><tbody>";

        for (const row of studentSummary) {
            const dzColor = row["Danger Zone"] === "Yes" ? "#fee2e2" : "#dcfce7";
            html += "<tr>";
            html += "<td>" + row["Student ID"] + "</td>";
            html += "<td>" + row["Student"] + "</td>";
            html += "<td>" + row["Total Days"] + "</td>";
            html += "<td>" + row["Present Days"] + "</td>";
            html += "<td>" + row["Absent Days"] + "</td>";
            html += "<td>" + row["Attendance %"] + "</td>";
            html += "<td style='background:" + dzColor + ";font-weight:bold;'>" + row["Danger Zone"] + "</td>";
            html += "</tr>";
        }

        html += "</tbody></table>";
        resultDiv.innerHTML = html;

        drawAttendanceChart(dailySummary);

    } catch (err) {
        resultDiv.innerHTML = "Error: " + err;
    }
}

function drawAttendanceChart(dailySummary) {
    const canvas = document.getElementById("attendanceChart");
    const ctx = canvas.getContext("2d");

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!dailySummary || dailySummary.length === 0) {
        ctx.font = "16px Arial";
        ctx.fillStyle = "#64748b";
        ctx.fillText("No daily attendance data available", 20, 40);
        return;
    }

    const labels = dailySummary.map(d => d.date);
    const present = dailySummary.map(d => d.Present);
    const absent = dailySummary.map(d => d.Absent);

    const chartWidth = canvas.width - 80;
    const chartHeight = canvas.height - 60;
    const startX = 50;
    const startY = 20;
    const barGroupWidth = chartWidth / labels.length;
    const maxValue = Math.max(...present, ...absent, 1);

    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(startX, startY);
    ctx.lineTo(startX, startY + chartHeight);
    ctx.lineTo(startX + chartWidth, startY + chartHeight);
    ctx.stroke();

    for (let i = 0; i < labels.length; i++) {
        const x = startX + i * barGroupWidth + 10;
        const presentHeight = (present[i] / maxValue) * (chartHeight - 20);
        const absentHeight = (absent[i] / maxValue) * (chartHeight - 20);

        ctx.fillStyle = "#22c55e";
        ctx.fillRect(x, startY + chartHeight - presentHeight, 18, presentHeight);

        ctx.fillStyle = "#ef4444";
        ctx.fillRect(x + 24, startY + chartHeight - absentHeight, 18, absentHeight);

        ctx.save();
        ctx.translate(x + 10, startY + chartHeight + 15);
        ctx.rotate(-0.4);
        ctx.fillStyle = "#0f172a";
        ctx.font = "11px Arial";
        ctx.fillText(labels[i], 0, 0);
        ctx.restore();
    }

    ctx.fillStyle = "#22c55e";
    ctx.fillRect(startX + chartWidth - 160, 10, 14, 14);
    ctx.fillStyle = "#0f172a";
    ctx.font = "12px Arial";
    ctx.fillText("Present", startX + chartWidth - 140, 22);

    ctx.fillStyle = "#ef4444";
    ctx.fillRect(startX + chartWidth - 80, 10, 14, 14);
    ctx.fillStyle = "#0f172a";
    ctx.fillText("Absent", startX + chartWidth - 60, 22);
}

function downloadExcel() {
    const month = document.getElementById("monthInput").value.trim();
    const url = month
        ? "/attendance/export-excel?month=" + encodeURIComponent(month)
        : "/attendance/export-excel";
    window.open(url, "_blank");
}

function downloadDailyExcel() {
    const today = new Date();
    const yyyy = today.getFullYear();
    const mm = String(today.getMonth() + 1).padStart(2, "0");
    const dd = String(today.getDate()).padStart(2, "0");
    const dateStr = `${yyyy}-${mm}-${dd}`;

    const url = "/attendance/export-daily?date=" + encodeURIComponent(dateStr);
    window.open(url, "_blank");
}

async function deleteMonth() {
    const month = document.getElementById("monthInput").value.trim();
    const resultDiv = document.getElementById("monthlyResult");
    const cardsDiv = document.getElementById("monthlyCards");
    const dangerDiv = document.getElementById("dangerZoneBox");

    if (!month) {
        alert("Please enter month in YYYY-MM format");
        return;
    }

    const ok = confirm("Are you sure you want to delete attendance for " + month + "?");
    if (!ok) return;

    try {
        const res = await fetch("/attendance/delete-month?month=" + encodeURIComponent(month), {
            method: "DELETE"
        });

        const data = await res.json();

        if (!res.ok) {
            resultDiv.innerHTML = "<pre>Error: " + JSON.stringify(data, null, 2) + "</pre>";
            return;
        }

        alert(data.message);

        resultDiv.innerHTML = "Deleted attendance for month: " + month;
        cardsDiv.innerHTML = "";
        dangerDiv.innerHTML = "";
        drawAttendanceChart([]);
    } catch (err) {
        resultDiv.innerHTML = "Error: " + err;
    }
}
</script>
</body>
</html>
"""


# =========================================================
# ROUTES
# =========================================================
@app.get("/", response_class=HTMLResponse)
def home():
    return HTML_PAGE


@app.get("/health")
def health():
    return {
        "status": "ok",
        "db_path": DB_PATH,
        "students_dir": STUDENTS_DIR,
        "embeddings_dir": EMBEDDINGS_DIR,
        "reports_dir": REPORTS_DIR
    }


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        if not file.filename.lower().endswith(".pdf"):
            return JSONResponse(status_code=400, content={"error": "Only PDF file allowed"})

        pdf_path = os.path.join(UPLOAD_DIR, file.filename)
        save_upload_file(file, pdf_path)

        clear_folder(STUDENTS_DIR)
        clear_folder(EMBEDDINGS_DIR)

        students = extract_students_from_pdf(pdf_path)

        if not students:
            return JSONResponse(
                status_code=400,
                content={"error": "No student images could be extracted from PDF"}
            )

        saved, failed = build_student_embeddings(students)

        if len(saved) == 0:
            return JSONResponse(
                status_code=400,
                content={"error": "Student images were extracted, but no valid face embeddings could be created"}
            )

        return {
            "message": "PDF processed successfully",
            "total_students_found": len(students),
            "embeddings_created": len(saved),
            "failed_embeddings": failed,
            "students": saved
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/match-classroom", response_model=MatchResponse)
async def match_classroom(file: UploadFile = File(...), threshold: float = Form(0.45)):
    try:
        if not file.filename.lower().endswith((".jpg", ".jpeg", ".png")):
            return JSONResponse(status_code=400, content={"error": "Only image file allowed"})

        img_path = os.path.join(UPLOAD_DIR, file.filename)
        save_upload_file(file, img_path)

        result = match_classroom_image(img_path, similarity_threshold=threshold)

        return {
            "present": result["present"],
            "absent": result["absent"],
            "unknown": result["unknown"],
            "details": result["details"],
            "annotated_image": result["annotated_path"] if result["annotated_path"] else ""
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/download-annotated")
def download_annotated():
    path = os.path.join(REPORTS_DIR, "annotated_classroom.jpg")
    if not os.path.exists(path):
        return JSONResponse(status_code=404, content={"error": "Annotated image not found"})
    return FileResponse(path, filename="annotated_classroom.jpg")


@app.get("/attendance/today")
def attendance_today():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM attendance WHERE date=?",
        conn,
        params=(datetime.now().strftime("%Y-%m-%d"),)
    )
    conn.close()
    return df.to_dict(orient="records")


@app.get("/attendance/monthly")
def attendance_monthly(month: str = None):
    if month is None or not month.strip():
        month = datetime.now().strftime("%Y-%m")

    result = get_attendance_by_month(month)
    return result


@app.delete("/attendance/delete-month")
def delete_month_attendance(month: str = None):
    try:
        if month is None or not month.strip():
            month = datetime.now().strftime("%Y-%m")

        deleted_count = delete_attendance_by_month(month)

        return {
            "message": f"Attendance deleted successfully for month {month}",
            "month": month,
            "deleted_records": deleted_count
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/attendance/export-excel")
def export_excel(month: str = None):
    try:
        if month is None or not month.strip():
            month = datetime.now().strftime("%Y-%m")

        result = get_attendance_by_month(month)

        student_summary = pd.DataFrame(result["student_summary"])
        daily_summary = pd.DataFrame(result["daily_summary"])
        danger_zone = pd.DataFrame(result["danger_zone"])

        if student_summary.empty and daily_summary.empty:
            return JSONResponse(
                status_code=404,
                content={"error": f"No attendance data found for month {month}"}
            )

        excel_path = os.path.join(REPORTS_DIR, f"attendance_{month}.xlsx")

        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            if not daily_summary.empty:
                daily_summary.to_excel(writer, index=False, sheet_name="Per Day Attendance")

            if not student_summary.empty:
                student_summary.to_excel(writer, index=False, sheet_name="Student Summary")

            if not danger_zone.empty:
                danger_zone.to_excel(writer, index=False, sheet_name="Danger Zone")

            for sheet_name in writer.sheets:
                ws = writer.sheets[sheet_name]
                for column_cells in ws.columns:
                    max_length = 0
                    column_letter = column_cells[0].column_letter
                    for cell in column_cells:
                        try:
                            cell_value = str(cell.value) if cell.value is not None else ""
                            if len(cell_value) > max_length:
                                max_length = len(cell_value)
                        except Exception:
                            pass
                    ws.column_dimensions[column_letter].width = max_length + 3

        return FileResponse(
            excel_path,
            filename=f"attendance_{month}.xlsx",
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/attendance/export-daily")
def export_daily_excel(date: str = None):
    try:
        if date is None or not date.strip():
            date = datetime.now().strftime("%Y-%m-%d")

        result = get_attendance_by_date(date)

        present_df = pd.DataFrame({"Present Students": result["present"]})
        absent_df = pd.DataFrame({"Absent Students": result["absent"]})
        full_df = pd.DataFrame(result["records"])

        if present_df.empty and absent_df.empty and full_df.empty:
            return JSONResponse(
                status_code=200,
                content={"message": f"No attendance data found for date {date}"}
            )

        excel_path = os.path.join(REPORTS_DIR, f"daily_attendance_{date}.xlsx")

        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            if not full_df.empty:
                full_df.to_excel(writer, index=False, sheet_name="Daily Attendance")

            if not present_df.empty:
                present_df.to_excel(writer, index=False, sheet_name="Present Students")

            if not absent_df.empty:
                absent_df.to_excel(writer, index=False, sheet_name="Absent Students")

            for sheet_name in writer.sheets:
                ws = writer.sheets[sheet_name]
                for column_cells in ws.columns:
                    max_length = 0
                    column_letter = column_cells[0].column_letter
                    for cell in column_cells:
                        try:
                            cell_value = str(cell.value) if cell.value is not None else ""
                            if len(cell_value) > max_length:
                                max_length = len(cell_value)
                        except Exception:
                            pass
                    ws.column_dimensions[column_letter].width = max_length + 3

        return FileResponse(
            excel_path,
            filename=f"daily_attendance_{date}.xlsx",
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/students/download-all")
def download_all_students():
    zip_path = os.path.join(REPORTS_DIR, "student_photos.zip")
    with zipfile.ZipFile(zip_path, "w") as zf:
        for filename in os.listdir(STUDENTS_DIR):
            full_path = os.path.join(STUDENTS_DIR, filename)
            if os.path.isfile(full_path):
                zf.write(full_path, arcname=filename)
    return FileResponse(zip_path, filename="student_photos.zip")