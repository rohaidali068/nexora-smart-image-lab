"""
NEXORA Smart Image Lab - auth.py
Secure Sign Up & Login system using bcrypt password hashing and parameterized SQLite queries.

DEPLOYMENT & VERIFICATION NOTES:
1. Local vs. Cloud SQLite: On Streamlit Community Cloud, the local container filesystem is
   ephemeral and may reset on app sleep, reboot, or redeployment. For production persistence,
   upgrade to a managed database (e.g., PostgreSQL / Supabase / Neon / Turso).
2. Email Verification: This implementation validates email format and uniqueness, but does
   not verify email inbox ownership unless an external email-verification service (SMTP/OTP)
   is configured.
"""
import hashlib
import hmac
import json
import re
import sqlite3
import time
from datetime import datetime

import bcrypt
import streamlit as st

import database

MIN_PASSWORD = 6
MAX_BCRYPT_BYTES = 72
SETTING_KEYS = ("s_light", "s_text", "s_motion", "s_splash")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


# ----------------------------------------------------------------------
# Database initialization & password hashing
# ----------------------------------------------------------------------
def init_users():
    """Ensure users table and safe migrations are initialized."""
    database.init_db()


def _bcrypt_hash(password: str) -> str:
    pw_bytes = password.encode("utf-8")
    return bcrypt.hashpw(pw_bytes, bcrypt.gensalt(rounds=12)).decode("utf-8")


def _bcrypt_verify(password: str, stored_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8"))
    except Exception:
        return False


def _legacy_pbkdf2_verify(password: str, salt: bytes, pw_hash: bytes) -> bool:
    """Compatibility fallback for accounts created before the bcrypt upgrade."""
    if not salt or not pw_hash:
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return hmac.compare_digest(digest, pw_hash)


def _normalize_email(email: str) -> str:
    return (email or "").strip().lower()


# ----------------------------------------------------------------------
# Account creation & verification
# ----------------------------------------------------------------------
def create_user(full_name: str, email: str, password: str, confirm_password: str):
    """
    Validate fields and create a new user with bcrypt password hashing.
    Returns (ok: bool, message: str).
    """
    full_name = (full_name or "").strip()[:80]
    email_clean = _normalize_email(email)

    if not full_name or len(full_name) < 2:
        return False, "Full name is required (at least 2 characters)."
    if not email_clean:
        return False, "Email address is required."
    if not _EMAIL_RE.match(email_clean):
        return False, "Please enter a valid email address (for example, name@example.com)."
    if not password:
        return False, "Password is required."
    if len(password) < MIN_PASSWORD:
        return False, f"Password must be at least {MIN_PASSWORD} characters."
    if len(password.encode("utf-8")) > MAX_BCRYPT_BYTES:
        return False, f"Password must be {MAX_BCRYPT_BYTES} bytes or fewer."
    if password != confirm_password:
        return False, "Password and Confirm Password do not match."

    pw_hash_str = _bcrypt_hash(password)
    now = datetime.now().isoformat(timespec="seconds")

    try:
        with database.get_connection() as conn:
            existing = conn.execute(
                "SELECT id FROM users WHERE LOWER(email) = ? OR LOWER(username) = ?",
                (email_clean, email_clean),
            ).fetchone()
            if existing is not None:
                return False, "An account with this email address already exists."

            conn.execute(
                """
                INSERT INTO users
                    (username, email, full_name, salt, pw_hash, password_hash, settings, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (email_clean, email_clean, full_name, b"", b"", pw_hash_str, "{}", now),
            )
    except sqlite3.IntegrityError:
        return False, "An account with this email address already exists."
    except Exception as exc:
        return False, f"Could not create account: {exc}"

    return True, "Account created successfully."


def check_login(email_or_username: str, password: str):
    """
    Verify credentials against SQLite using parameterized queries and bcrypt.
    Returns user dict (without password hashes) if valid, otherwise None.
    """
    identifier = _normalize_email(email_or_username)
    if not identifier or not password:
        return None
    if len(password.encode("utf-8")) > MAX_BCRYPT_BYTES:
        return None

    with database.get_connection() as conn:
        row = conn.execute(
            """
            SELECT * FROM users
            WHERE LOWER(email) = ? OR LOWER(username) = ?
            LIMIT 1
            """,
            (identifier, identifier),
        ).fetchone()

    if row is None:
        # Constant-time dummy work to prevent timing enumeration
        bcrypt.checkpw(b"dummy-check-value", bcrypt.gensalt(rounds=12))
        return None

    stored_bcrypt = row["password_hash"] or ""
    verified = False

    if stored_bcrypt:
        verified = _bcrypt_verify(password, stored_bcrypt)
    elif row["salt"] and row["pw_hash"]:
        # Legacy PBKDF2 migration: verify once, then seamlessly upgrade to bcrypt
        if _legacy_pbkdf2_verify(password, row["salt"], row["pw_hash"]):
            verified = True
            try:
                new_hash = _bcrypt_hash(password)
                with database.get_connection() as conn:
                    conn.execute(
                        "UPDATE users SET password_hash = ?, email = COALESCE(NULLIF(email, ''), username) WHERE id = ?",
                        (new_hash, row["id"]),
                    )
            except Exception:
                pass

    if not verified:
        return None

    return {
        "id": row["id"],
        "username": row["username"],
        "email": row["email"] or row["username"],
        "full_name": row["full_name"] or row["username"],
        "settings": row["settings"],
    }


def load_settings(owner_key: str) -> dict:
    key = _normalize_email(owner_key)
    try:
        with database.get_connection() as conn:
            row = conn.execute(
                "SELECT settings FROM users WHERE LOWER(email) = ? OR LOWER(username) = ? LIMIT 1",
                (key, key),
            ).fetchone()
        data = json.loads(row["settings"]) if row and row["settings"] else {}
    except Exception:
        data = {}
    return {k: v for k, v in data.items() if k in SETTING_KEYS}


def save_settings(owner_key: str, settings: dict):
    key = _normalize_email(owner_key)
    clean = {k: settings.get(k) for k in SETTING_KEYS if k in settings}
    try:
        with database.get_connection() as conn:
            conn.execute(
                "UPDATE users SET settings = ? WHERE LOWER(email) = ? OR LOWER(username) = ?",
                (json.dumps(clean), key, key),
            )
    except Exception:
        pass


# ----------------------------------------------------------------------
# Session helpers (never store passwords in st.session_state)
# ----------------------------------------------------------------------
def current_user():
    return st.session_state.get("user")


def current_display_name():
    return st.session_state.get("display_name") or st.session_state.get("user") or "User"


def current_owner():
    """Unique identifier used to isolate History records per account."""
    return st.session_state.get("user")


def logout():
    ss = st.session_state
    for key in (
        "user",
        "user_email",
        "display_name",
        "_saved_settings",
        "result",
        "analysis",
        "source_key",
        "ps_export",
        "ps_cache",
        "ps_ai_result",
    ):
        ss.pop(key, None)
    st.rerun()


def _login_ok(user_info: dict):
    ss = st.session_state
    owner_id = user_info["email"] or user_info["username"]
    ss["user"] = owner_id
    ss["user_email"] = owner_id
    ss["display_name"] = user_info["full_name"] or owner_id
    ss["_pending_settings"] = load_settings(owner_id)
    ss["result"] = None
    ss["analysis"] = None
    ss["source_key"] = None
    st.rerun()


# ----------------------------------------------------------------------
# Authentication screen
# ----------------------------------------------------------------------
def login_screen(logo=None):
    ss = st.session_state
    _, mid, _ = st.columns([1, 1.5, 1])
    with mid:
        st.markdown(
            '<div class="nx-card" style="text-align:center">'
            '<h3 style="font-size:1.55rem;margin-bottom:.35rem">🔐 Welcome to NEXORA Smart Image Lab</h3>'
            '<span style="color:#9db4de">Sign in or create an account to access Pro Studio, '
            'Real-ESRGAN AI Ultra Restore, and your private enhancement history.</span></div>',
            unsafe_allow_html=True,
        )

        st.toggle("☀️ Light mode", key="s_light")
        tab_in, tab_up = st.tabs(["🔐 Log In", "📝 Sign Up"])

        with tab_in:
            with st.form("login_form", clear_on_submit=False):
                email_in = st.text_input("Email Address", placeholder="you@example.com")
                pw_in = st.text_input("Password", type="password", placeholder="Enter your password")
                go_in = st.form_submit_button("Log In", type="primary", use_container_width=True)

            if go_in:
                wait = ss.get("lock_until", 0) - time.time()
                if wait > 0:
                    st.error(f"Too many failed attempts. Please wait {int(wait) + 1} seconds.")
                else:
                    user_info = check_login(email_in, pw_in)
                    if user_info:
                        ss["fails"] = 0
                        _login_ok(user_info)
                    else:
                        ss["fails"] = ss.get("fails", 0) + 1
                        if ss["fails"] >= 5:
                            ss["lock_until"] = time.time() + 30
                            ss["fails"] = 0
                        st.error("Invalid email address or password.")

        with tab_up:
            with st.form("signup_form", clear_on_submit=False):
                full_name = st.text_input("Full Name", placeholder="Your full name")
                email_up = st.text_input("Email Address", placeholder="you@example.com")
                pw1 = st.text_input(
                    "Password",
                    type="password",
                    help=f"Minimum {MIN_PASSWORD} characters.",
                )
                pw2 = st.text_input("Confirm Password", type="password")
                go_up = st.form_submit_button("Create Account", type="primary", use_container_width=True)

            if go_up:
                ok, msg = create_user(full_name, email_up, pw1, pw2)
                if ok:
                    st.success(f"{msg} Signing you in...")
                    user_info = check_login(email_up, pw1)
                    if user_info:
                        _login_ok(user_info)
                else:
                    st.error(msg)

        st.caption(
            "Note: Email format & uniqueness are validated locally; inbox ownership verification "
            "requires an email service. On Streamlit Community Cloud, local SQLite storage can reset "
            "across restarts (use a managed database such as PostgreSQL/Supabase for permanent cloud accounts)."
        )


def require_login(logo=None):
    """Show the authentication screen and stop execution until the user logs in."""
    init_users()
    if st.session_state.get("user"):
        return
    login_screen(logo)
    st.stop()