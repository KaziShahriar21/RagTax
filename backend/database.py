"""
backend/database.py
-------------------
SQLite database for storing user sessions, prompts and predictions.
No external database needed — SQLite runs locally.
"""

import os
import sqlite3
import json
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH  = os.path.join(BASE_DIR, "data", "ragtax.db")


def get_connection():
    """Get database connection."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create all tables if they don't exist."""
    conn = get_connection()
    cursor = conn.cursor()

    # Users table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            username      TEXT    UNIQUE NOT NULL,
            password_hash TEXT    NOT NULL,
            email         TEXT,
            created_at    TEXT    DEFAULT (datetime('now')),
            last_login    TEXT
        )
    """)

    # Sessions table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id         TEXT    PRIMARY KEY,
            user_id    INTEGER NOT NULL,
            created_at TEXT    DEFAULT (datetime('now')),
            expires_at TEXT,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)

    # Predictions table — stores every prediction per user
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id                 INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id            INTEGER NOT NULL,
            case_description   TEXT    NOT NULL,
            prediction         TEXT    NOT NULL,
            confidence         REAL    NOT NULL,
            win_probability    REAL    NOT NULL,
            lose_probability   REAL    NOT NULL,
            summary            TEXT,
            emotion            TEXT,
            emotion_score      REAL,
            source             TEXT,
            created_at         TEXT    DEFAULT (datetime('now')),
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)

    conn.commit()
    conn.close()
    print("[Database] Tables initialized successfully.")


# ── User operations ────────────────────────────────────────────────────────────

def create_user(username: str, password_hash: str,
                email: str = None) -> dict:
    """Create a new user."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO users (username, password_hash, email)
            VALUES (?, ?, ?)
        """, (username, password_hash, email))
        conn.commit()
        user_id = cursor.lastrowid
        return {"id": user_id, "username": username}
    except sqlite3.IntegrityError:
        return None
    finally:
        conn.close()


def get_user_by_username(username: str) -> dict:
    """Get user by username."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM users WHERE username = ?",
            (username,)
        )
        row = cursor.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def update_last_login(user_id: int):
    """Update user's last login time."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE users SET last_login = datetime('now')
            WHERE id = ?
        """, (user_id,))
        conn.commit()
    finally:
        conn.close()


# ── Session operations ─────────────────────────────────────────────────────────

def create_session(session_id: str, user_id: int) -> dict:
    """Create a new session."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO sessions (id, user_id, expires_at)
            VALUES (?, ?, datetime('now', '+7 days'))
        """, (session_id, user_id))
        conn.commit()
        return {"session_id": session_id, "user_id": user_id}
    finally:
        conn.close()


def get_session(session_id: str) -> dict:
    """Get session by ID."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT s.*, u.username
            FROM sessions s
            JOIN users u ON s.user_id = u.id
            WHERE s.id = ?
            AND s.expires_at > datetime('now')
        """, (session_id,))
        row = cursor.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def delete_session(session_id: str):
    """Delete a session (logout)."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "DELETE FROM sessions WHERE id = ?",
            (session_id,)
        )
        conn.commit()
    finally:
        conn.close()


# ── Prediction operations ──────────────────────────────────────────────────────

def save_prediction(user_id: int, data: dict) -> int:
    """Save a prediction to the database."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO predictions (
                user_id, case_description, prediction,
                confidence, win_probability, lose_probability,
                summary, emotion, emotion_score, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id,
            data.get("case_description", ""),
            data.get("prediction", ""),
            data.get("confidence", 0.0),
            data.get("win_probability", 0.0),
            data.get("lose_probability", 0.0),
            data.get("summary", ""),
            data.get("emotion", "neutral"),
            data.get("emotion_score", 0.0),
            data.get("source", "hybrid")
        ))
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_user_predictions(user_id: int,
                         limit: int = 50) -> list:
    """Get all predictions for a user."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM predictions
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT ?
        """, (user_id, limit))
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_user_stats(user_id: int) -> dict:
    """Get statistics for a user's prediction history."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT
                COUNT(*)                                    as total,
                SUM(CASE WHEN prediction = 'Allowed'
                    THEN 1 ELSE 0 END)                     as allowed,
                SUM(CASE WHEN prediction = 'Dismissed'
                    THEN 1 ELSE 0 END)                     as dismissed,
                AVG(confidence)                             as avg_confidence,
                AVG(CASE WHEN emotion IN ('fear', 'sadness', 'anger')
                    THEN 1.0 ELSE 0.0 END)                 as distress_rate
            FROM predictions
            WHERE user_id = ?
        """, (user_id,))
        row = cursor.fetchone()
        return dict(row) if row else {
            "total": 0, "allowed": 0, "dismissed": 0,
            "avg_confidence": 0, "distress_rate": 0
        }
    finally:
        conn.close()