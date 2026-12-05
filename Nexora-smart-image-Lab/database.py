
import sqlite3
from datetime import datetime, timedelta

DB_NAME = "nexora_history.db"


def create_database():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            recommendation TEXT,
            date TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_history(filename, recommendation):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO history (filename, recommendation, date)
        VALUES (?, ?, ?)
    """, (
        filename,
        recommendation,
        datetime.now().isoformat()
    ))

    conn.commit()
    conn.close()


def get_history():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM history ORDER BY id DESC")
    records = cursor.fetchall()

    conn.close()
    return records


def delete_old_history():
    cutoff = (datetime.now() - timedelta(hours=48)).isoformat()

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM history WHERE date < ?",
        (cutoff,)
    )

    conn.commit()
    conn.close()
