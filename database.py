"""
NEXORA Smart Image Lab - database.py
SQLite storage and safe schema migrations for users, persistent sessions,
login history, and enhancement history (with automatic 48-hour image cleanup).
"""
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import config


class _ClosingConnection(sqlite3.Connection):
    """SQLite connection that also closes when used as a context manager.

    sqlite3.Connection.__exit__ commits or rolls back, but does not close the
    connection. Closing here prevents file locks from surviving a with-block,
    especially on Windows where open database files cannot be removed.
    """

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


def get_connection():
    """Open a SQLite connection with Row access and deterministic cleanup."""
    conn = sqlite3.connect(
        config.DB_PATH,
        check_same_thread=False,
        factory=_ClosingConnection,
    )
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
    without deleting or overwriting any existing accounts or history.
    """
    with get_connection() as conn:
        # 1. History table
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

        # 2. Users table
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

        # 3. Persistent sessions table (stores SHA-256 hash of session token only)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_sessions (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email   TEXT    NOT NULL,
                token_hash   TEXT    NOT NULL UNIQUE,
                remember_me  INTEGER NOT NULL DEFAULT 1,
                created_at   TEXT    NOT NULL,
                expires_at   TEXT    NOT NULL,
                last_seen_at TEXT    NOT NULL,
                revoked      INTEGER NOT NULL DEFAULT 0
            )
            """
        )

        # 4. Login history table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS login_history (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email TEXT NOT NULL,
                status     TEXT NOT NULL,
                method     TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email ON users(email) WHERE email IS NOT NULL AND email != ''"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_history_owner ON history(owner)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_history_expiry ON history(expires_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_user ON user_sessions(user_email)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_login_history_user ON login_history(user_email)")


# ----------------------------------------------------------------------
# Persistent session & login-history operations
# ----------------------------------------------------------------------
def create_session(user_email: str, token_hash: str, ttl_hours: int, remember_me: bool = True):
    now = datetime.now()
    expires = now + timedelta(hours=int(ttl_hours))
    now_s = now.isoformat(timespec="seconds")
    exp_s = expires.isoformat(timespec="seconds")
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO user_sessions
                (user_email, token_hash, remember_me, created_at, expires_at, last_seen_at, revoked)
            VALUES (?, ?, ?, ?, ?, ?, 0)
            """,
            (user_email.lower(), token_hash, 1 if remember_me else 0, now_s, exp_s, now_s),
        )
    return exp_s


def get_valid_session(token_hash: str):
    if not token_hash:
        return None
    now_s = datetime.now().isoformat(timespec="seconds")
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT s.*, u.full_name, u.email, u.username
            FROM user_sessions s
            JOIN users u ON LOWER(COALESCE(NULLIF(u.email, ''), u.username)) = LOWER(s.user_email)
            WHERE s.token_hash = ? AND s.revoked = 0 AND s.expires_at > ?
            LIMIT 1
            """,
            (token_hash, now_s),
        ).fetchone()
        if row is not None:
            conn.execute(
                "UPDATE user_sessions SET last_seen_at = ? WHERE id = ?",
                (now_s, row["id"]),
            )
            return dict(row)
    return None


def revoke_session(token_hash: str):
    if not token_hash:
        return
    with get_connection() as conn:
        conn.execute(
            "UPDATE user_sessions SET revoked = 1 WHERE token_hash = ?",
            (token_hash,),
        )


def revoke_all_user_sessions(user_email: str):
    if not user_email:
        return
    with get_connection() as conn:
        conn.execute(
            "UPDATE user_sessions SET revoked = 1 WHERE LOWER(user_email) = ?",
            (user_email.strip().lower(),),
        )


def log_login_event(user_email: str, status: str, method: str = "password"):
    now_s = datetime.now().isoformat(timespec="seconds")
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO login_history (user_email, status, method, created_at) VALUES (?, ?, ?, ?)",
            ((user_email or "").strip().lower(), status, method, now_s),
        )


def get_login_history(user_email: str, limit: int = 10):
    if not user_email:
        return []
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT status, method, created_at
            FROM login_history
            WHERE LOWER(user_email) = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_email.strip().lower(), int(limit)),
        ).fetchall()
    return [dict(r) for r in rows]


# ----------------------------------------------------------------------
# Image enhancement history operations (48-hour auto-cleanup)
# ----------------------------------------------------------------------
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
    """Return history only for an explicitly supplied signed-in owner."""
    if not owner:
        return []
    cleanup_expired()
    safe_limit = max(1, min(int(limit), 100))
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM history WHERE owner = ? ORDER BY id DESC LIMIT ?",
            (owner, safe_limit),
        ).fetchall()
    return rows


def _managed_image_path(path):
    """Resolve a stored image path and accept only NEXORA upload/output folders."""
    if not path:
        return None
    try:
        candidate = Path(path).resolve()
        allowed_roots = (
            Path(config.UPLOAD_DIR).resolve(),
            Path(config.OUTPUT_DIR).resolve(),
        )
        if any(candidate != root and candidate.is_relative_to(root) for root in allowed_roots):
            return candidate
    except (OSError, RuntimeError, TypeError, ValueError):
        return None
    return None


def _delete_files(*paths):
    """Delete only image files inside the app's managed upload/output directories."""
    for raw_path in paths:
        managed = _managed_image_path(raw_path)
        if managed is None:
            continue
        try:
            managed.unlink(missing_ok=True)
        except OSError:
            pass


def health_check():
    """Return a small, read-only SQLite integrity and schema diagnostic."""
    required_tables = {"history", "users", "user_sessions", "login_history"}
    try:
        with get_connection() as conn:
            integrity_row = conn.execute("PRAGMA quick_check").fetchone()
            integrity = integrity_row[0] if integrity_row else "unknown"
            tables = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            missing_tables = sorted(required_tables - tables)
            return {
                "ok": integrity == "ok" and not missing_tables,
                "integrity": integrity,
                "missing_tables": missing_tables,
                "database_path": str(config.DB_PATH),
            }
    except (sqlite3.Error, OSError) as exc:
        return {
            "ok": False,
            "integrity": "error",
            "missing_tables": sorted(required_tables),
            "error": str(exc),
            "database_path": str(config.DB_PATH),
        }


def delete_record(record_id, owner=None):
    """Delete one record only when its signed-in owner is explicitly supplied."""
    if not owner:
        return False
    with get_connection() as conn:
        row = conn.execute(
            "SELECT original_path, enhanced_path FROM history WHERE id = ? AND owner = ?",
            (int(record_id), owner),
        ).fetchone()
        if not row:
            return False
        paths = (row["original_path"], row["enhanced_path"])
        conn.execute(
            "DELETE FROM history WHERE id = ? AND owner = ?",
            (int(record_id), owner),
        )
    # Remove files only after the database deletion commits successfully.
    _delete_files(*paths)
    return True


def cleanup_expired():
    """Delete expired history records, then remove their managed image files."""
    now = datetime.now().isoformat(timespec="seconds")
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, original_path, enhanced_path FROM history WHERE expires_at <= ?",
            (now,),
        ).fetchall()
        for row in rows:
            conn.execute("DELETE FROM history WHERE id = ?", (row["id"],))
        conn.execute(
            "DELETE FROM user_sessions WHERE expires_at <= ? OR revoked = 1",
            (now,),
        )
    # Database changes are committed before file cleanup. A failed unlink may
    # leave an orphan file, but cannot leave a history row pointing to a file
    # that was already deleted by this cleanup pass.
    for row in rows:
        _delete_files(row["original_path"], row["enhanced_path"])
    return len(rows)