import os
import json
import sqlite3
from datetime import datetime

os.makedirs("assets", exist_ok=True)
DB_PATH = "assets/careermatch.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (
            session_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS created_resumes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            full_name TEXT,
            email TEXT,
            phone TEXT,
            location TEXT,
            resume_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS uploaded_resumes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_type TEXT NOT NULL,
            extracted_text TEXT NOT NULL,
            uploaded_at TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS analysis_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            predicted_category TEXT NOT NULL,
            confidence REAL NOT NULL,
            analysis_json TEXT NOT NULL,
            job_matches_json TEXT NOT NULL,
            analyzed_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def save_session(session_id: str, title: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT OR REPLACE INTO chat_sessions (session_id, title, created_at) VALUES (?, ?, ?)",
        (session_id, title, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    conn.close()


def save_message(session_id: str, role: str, content: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO chat_messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
        (session_id, role, content, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    conn.close()


def get_all_sessions() -> list:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT session_id, title, created_at FROM chat_sessions ORDER BY created_at DESC")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_session_messages(session_id: str) -> list:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT role, content, timestamp FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
        (session_id,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def delete_session_data(session_id: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
    cur.execute("DELETE FROM chat_sessions WHERE session_id = ?", (session_id,))
    conn.commit()
    conn.close()


def save_created_resume(session_id: str, draft: dict):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO created_resumes
           (session_id, full_name, email, phone, location, resume_json, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            session_id,
            draft.get("full_name", ""),
            draft.get("email", ""),
            draft.get("phone", ""),
            draft.get("location", ""),
            json.dumps(draft),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )
    conn.commit()
    conn.close()


def get_all_created_resumes() -> list:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, full_name, email, location, created_at, resume_json FROM created_resumes ORDER BY id DESC")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def save_uploaded_resume_metadata(session_id: str, filename: str, file_type: str, extracted_text: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO uploaded_resumes
           (session_id, filename, file_type, extracted_text, uploaded_at)
           VALUES (?, ?, ?, ?, ?)""",
        (session_id, filename, file_type, extracted_text, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    conn.close()


def save_analysis_and_matches(
    session_id: str,
    predicted_category: str,
    confidence: float,
    analysis: dict,
    job_matches: list,
):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO analysis_history
           (session_id, predicted_category, confidence, analysis_json, job_matches_json, analyzed_at)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            session_id,
            predicted_category,
            confidence,
            json.dumps(analysis),
            json.dumps(job_matches),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )
    conn.commit()
    conn.close()


def get_analysis_history() -> list:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, session_id, predicted_category, confidence, analyzed_at FROM analysis_history ORDER BY id DESC"
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows                             