"""
NEXORA Smart Image Lab - database.py
SQLite storage and safe schema migrations for users and enhancement history,
with strict per-user isolation and automatic 48-hour image cleanup.
"""
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import config


def get_connection():
    """Open a SQLite connection with dictionary-like Row access."""
    conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _table_columns(conn, table_name):
    return {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    }


def init_db():
    """
    Create tables if missing and safely migrate existing SQLite schemas
    without deleting or overwriting existing records.
    """
    with get_connection() as conn:
        # 1. History table (preserve existing schema + migrate new columns)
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
                owner         TEXT,
                output_width  INTEGER,
                output_height INTEGER
            )
            """
        )
        h_cols = _table_columns(conn, "history")
        if "owner" not in h_cols:
            conn.execute("ALTER TABLE history ADD COLUMN owner TEXT")
        if "output_width" not in h_cols:
            conn.execute("ALTER TABLE history ADD COLUMN output_width INTEGER")
        if "output_height" not in h_cols:
            conn.execute("ALTER TABLE history ADD COLUMN output_height INTEGER")

        # 2. Users table (preserve legacy columns + migrate email & bcrypt hash)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT NOT NULL UNIQUE,
                email         TEXT,
                full_name     TEXT NOT NULL DEFAULT '',
                salt          BLOB NOT NULL DEFAULT x'',
                pw_hash       BLOB NOT NULL DEFAULT x'',
                password_hash TEXT NOT NULL DEFAULT '',
                settings      TEXT NOT NULL DEFAULT '{}',
                created_at    TEXT NOT NULL
            )
            """
        )
        u_cols = _table_columns(conn, "users")
        if "email" not in u_cols:
            conn.execute("ALTER TABLE users ADD COLUMN email TEXT")
        if "password_hash" not in u_cols:
            conn.execute("ALTER TABLE users ADD COLUMN password_hash TEXT NOT NULL DEFAULT ''")
        if "settings" not in u_cols:
            conn.execute("ALTER TABLE users ADD COLUMN settings TEXT NOT NULL DEFAULT '{}'")

        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email ON users(email) WHERE email IS NOT NULL AND email != ''"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_history_owner ON history(owner)"
        )


def add_record(
    original_name,
    mode,
    scale,
    original_path,
    enhanced_path,
    owner=None,
    output_width=None,
    output_height=None,
):
    """Save one enhancement record. Expires automatically after config.RETENTION_HOURS."""
    now = datetime.now()
    expires = now + timedelta(hours=config.RETENTION_HOURS)
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO history
                (original_name, mode, scale, original_path, enhanced_path,
                 created_at, expires_at, owner, output_width, output_height)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                original_name,
                mode,
                int(max(1, round(float(scale)))),
                original_path,
                enhanced_path,
                now.isoformat(timespec="seconds"),
                expires.isoformat(timespec="seconds"),
                owner,
                int(output_width) if output_width else None,
                int(output_height) if output_height else None,
            ),
        )
        return cur.lastrowid


def get_history(limit=30, owner=None):
    """Return newest records first. Strictly scoped when owner is provided."""
    cleanup_expired()
    with get_connection() as conn:
        if owner is None:
            rows = conn.execute(
                "SELECT * FROM history ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM history WHERE owner = ? ORDER BY id DESC LIMIT ?",
                (owner, int(limit)),
            ).fetchall()
    return rows


def _delete_files(*paths):
    """Delete image files safely (no error if already missing)."""
    for p in paths:
        if not p:
            continue
        try:
            Path(p).unlink(missing_ok=True)
        except Exception:
            pass


def delete_record(record_id, owner=None):
    """Delete one record and its image files, verifying owner when provided."""
    with get_connection() as conn:
        if owner is not None:
            row = conn.execute(
                "SELECT original_path, enhanced_path FROM history WHERE id = ? AND owner = ?",
                (int(record_id), owner),
            ).fetchone()
            if row:
                _delete_files(row["original_path"], row["enhanced_path"])
                conn.execute(
                    "DELETE FROM history WHERE id = ? AND owner = ?",
                    (int(record_id), owner),
                )
        else:
            row = conn.execute(
                "SELECT original_path, enhanced_path FROM history WHERE id = ?",
                (int(record_id),),
            ).fetchone()
            if row:
                _delete_files(row["original_path"], row["enhanced_path"])
            conn.execute("DELETE FROM history WHERE id = ?", (int(record_id),))


def cleanup_expired():
    """Delete every record (and its files) older than config.RETENTION_HOURS."""
    now = datetime.now().isoformat(timespec="seconds")
    removed = 0
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, original_path, enhanced_path FROM history WHERE expires_at <= ?",
            (now,),
        ).fetchall()
        for row in rows:
            _delete_files(row["original_path"], row["enhanced_path"])
            conn.execute("DELETE FROM history WHERE id = ?", (row["id"],))
            removed += 1
    return removed