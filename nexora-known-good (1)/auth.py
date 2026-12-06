"""
NEXORA Smart Image Lab - auth.py
Sign up / log in with hashed passwords (SQLite), guest mode, and saved user settings.

Note: accounts live in the app's SQLite file. On free hosting that file can be reset
when the app restarts, so accounts may disappear there. On your own laptop they stay.
"""
import hashlib
import hmac
import json
import os
import re
import sqlite3
import time
import uuid
from datetime import datetime

import streamlit as st

import config

ALLOW_GUEST = True          # show the "Continue as guest" button
MIN_PASSWORD = 6
SETTING_KEYS = ("s_light", "s_text", "s_motion", "s_splash")
_USERNAME = re.compile(r"^[A-Za-z0-9_.]{3,20}$")


# ----------------------------------------------------------------------
# Database
# ----------------------------------------------------------------------
def _connect():
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_users():
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                username   TEXT NOT NULL UNIQUE,
                full_name  TEXT NOT NULL DEFAULT '',
                salt       BLOB NOT NULL,
                pw_hash    BLOB NOT NULL,
                settings   TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
            """
        )


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)


def create_user(username, password, confirm, full_name=""):
    """Returns (ok, message)."""
    username = (username or "").strip().lower()
    full_name = (full_name or "").strip()[:40]
    if not _USERNAME.match(username):
        return False, "Username must be 3 to 20 characters: letters, numbers, dot or underscore."
    if len(password or "") < MIN_PASSWORD:
        return False, f"Password must be at least {MIN_PASSWORD} characters."
    if password != confirm:
        return False, "The two passwords do not match."
    salt = os.urandom(16)
    try:
        with _connect() as conn:
            conn.execute(
                "INSERT INTO users (username, full_name, salt, pw_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                (username, full_name, salt, _hash(password, salt),
                 datetime.now().isoformat(timespec="seconds")),
            )
    except sqlite3.IntegrityError:
        return False, "That username is already taken. Please choose another one."
    return True, "Account created."


def check_login(username, password):
    """Returns the user row as a dict if the password is right, otherwise None."""
    username = (username or "").strip().lower()
    with _connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    if row is None:
        _hash(password or "", b"0" * 16)          # same time as a real check
        return None
    if hmac.compare_digest(_hash(password or "", row["salt"]), row["pw_hash"]):
        return dict(row)
    return None


def load_settings(username):
    try:
        with _connect() as conn:
            row = conn.execute("SELECT settings FROM users WHERE username = ?", (username,)).fetchone()
        data = json.loads(row["settings"]) if row else {}
    except Exception:
        data = {}
    return {k: v for k, v in data.items() if k in SETTING_KEYS}


def save_settings(username, settings):
    clean = {k: settings.get(k) for k in SETTING_KEYS if k in settings}
    try:
        with _connect() as conn:
            conn.execute("UPDATE users SET settings = ? WHERE username = ?",
                         (json.dumps(clean), username))
    except Exception:
        pass


# ----------------------------------------------------------------------
# Session helpers
# ----------------------------------------------------------------------
def current_user():
    return st.session_state.get("user")


def current_owner():
    """Name used to keep each person's History separate (guests get a private id)."""
    user = st.session_state.get("user")
    if user:
        return user
    if "guest_id" not in st.session_state:
        st.session_state["guest_id"] = "guest-" + uuid.uuid4().hex[:8]
    return st.session_state["guest_id"]


def logout():
    ss = st.session_state
    for key in ("user", "display_name", "guest", "_saved_settings"):
        ss.pop(key, None)
    ss["result"] = None
    ss["analysis"] = None
    ss["source_key"] = None
    st.rerun()


def _login_ok(user_row):
    ss = st.session_state
    ss["user"] = user_row["username"]
    ss["display_name"] = user_row["full_name"] or user_row["username"]
    ss["_pending_settings"] = load_settings(user_row["username"])
    ss.pop("guest", None)
    ss["result"] = None
    ss["analysis"] = None
    ss["source_key"] = None
    st.rerun()


# ----------------------------------------------------------------------
# Login screen
# ----------------------------------------------------------------------
def login_screen(logo=None):
    ss = st.session_state
    _, mid, _ = st.columns([1, 1.6, 1])
    with mid:
        st.markdown(
            '<div class="nx-card" style="text-align:center">'
            '<h3 style="font-size:1.5rem;margin-bottom:.3rem">👋 Welcome to NEXORA</h3>'
            '<span style="color:#9db4de">Log in or create a free account to enhance your photos.'
            ' Your photo history stays private to you.</span></div>',
            unsafe_allow_html=True,
        )
        st.toggle("☀️ Light mode", key="s_light")
        tab_in, tab_up = st.tabs(["🔐 Log in", "📝 Sign up"])

        with tab_in:
            with st.form("login_form"):
                u = st.text_input("Username")
                p = st.text_input("Password", type="password")
                go = st.form_submit_button("Log in", type="primary", use_container_width=True)
            if go:
                wait = ss.get("lock_until", 0) - time.time()
                if wait > 0:
                    st.error(f"Too many wrong tries. Please wait {int(wait) + 1} seconds.")
                else:
                    row = check_login(u, p)
                    if row:
                        ss["fails"] = 0
                        _login_ok(row)
                    else:
                        ss["fails"] = ss.get("fails", 0) + 1
                        if ss["fails"] >= 5:
                            ss["lock_until"] = time.time() + 30
                            ss["fails"] = 0
                        st.error("Wrong username or password.")

        with tab_up:
            with st.form("signup_form"):
                name = st.text_input("Full name (optional)")
                u2 = st.text_input("Choose a username", help="3 to 20 letters, numbers, dot or underscore")
                p1 = st.text_input("Password", type="password", key="su_p1",
                                   help=f"At least {MIN_PASSWORD} characters")
                p2 = st.text_input("Repeat password", type="password", key="su_p2")
                go2 = st.form_submit_button("Create account", type="primary", use_container_width=True)
            if go2:
                ok, msg = create_user(u2, p1, p2, name)
                if ok:
                    _login_ok(check_login(u2, p1))
                else:
                    st.error(msg)

        if ALLOW_GUEST:
            st.markdown("<div style='text-align:center;margin:.6rem 0 .2rem 0;opacity:.7'>or</div>",
                        unsafe_allow_html=True)
            if st.button("👤 Continue as guest", use_container_width=True):
                ss["guest"] = True
                st.rerun()
        st.caption("Tip: use a password you do not use anywhere else.")


def require_login(logo=None):
    """Call near the top of app.py. Shows the login screen and stops until the user is in."""
    init_users()
    ss = st.session_state
    if ss.get("user") or ss.get("guest"):
        return
    login_screen(logo)
    st.stop()
