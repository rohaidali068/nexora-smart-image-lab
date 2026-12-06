"""
NEXORA Smart Image Lab - database.py
SQLite storage for enhancement history (one history per user),
with automatic 48-hour cleanup.
"""
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import config


def _connect():
    """Open a connection. Rows can be used like dictionaries: rec['mode']."""
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the table if it does not exist yet (and add the owner column to old databases)."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS history (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                original_name TEXT    NOT NULL,
                mode          TEXT    NOT NULL,
                scale         INTEGER NOT NULL,
                original_path TEXT    NOT NULL,
                enhanced_path TEXT    NOT NULL,
                created_at    TEXT    NOT NULL,
                expires_at    TEXT    NOT NULL,
                owner         TEXT
            )
            """
        )
        columns = [row["name"] for row in conn.execute("PRAGMA table_info(history)").fetchall()]
        if "owner" not in columns:
            conn.execute("ALTER TABLE history ADD COLUMN owner TEXT")


def add_record(original_name, mode, scale, original_path, enhanced_path, owner=None):
    """Save one enhancement. It expires after config.RETENTION_HOURS."""
    now = datetime.now()
    expires = now + timedelta(hours=config.RETENTION_HOURS)
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO history
                (original_name, mode, scale, original_path, enhanced_path,
                 created_at, expires_at, owner)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                original_name, mode, int(scale), original_path, enhanced_path,
                now.isoformat(timespec="seconds"),
                expires.isoformat(timespec="seconds"),
                owner,
            ),
        )
        return cur.lastrowid


def get_history(limit=30, owner=None):
    """Newest records first. With owner=..., only that user's photos are returned."""
    cleanup_expired()
    with _connect() as conn:
        if owner is None:
            rows = conn.execute(
                "SELECT * FROM history ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM history WHERE owner = ? ORDER BY id DESC LIMIT ?",
                (owner, limit),
            ).fetchall()
    return rows


def _delete_files(*paths):
    """Delete image files safely (no error if already gone)."""
    for p in paths:
        try:
            Path(p).unlink(missing_ok=True)
        except Exception:
            pass


def delete_record(record_id):
    """Delete one record and its image files."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT original_path, enhanced_path FROM history WHERE id = ?",
            (record_id,),
        ).fetchone()
        if row:
            _delete_files(row["original_path"], row["enhanced_path"])
        conn.execute("DELETE FROM history WHERE id = ?", (record_id,))


def cleanup_expired():
    """Delete every record (and its files) older than the retention time."""
    now = datetime.now().isoformat(timespec="seconds")
    removed = 0
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, original_path, enhanced_path FROM history WHERE expires_at <= ?",
            (now,),
        ).fetchall()
        for row in rows:
            _delete_files(row["original_path"], row["enhanced_path"])
            conn.execute("DELETE FROM history WHERE id = ?", (row["id"],))
            removed += 1
    return removed
