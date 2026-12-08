"""
NEXORA Smart Image Lab - auth.py
Secure Sign Up & Login using bcrypt hashing, parameterized SQLite queries,
and Remember Me persistent sessions backed by server-side SHA-256 session tokens.

ARCHITECTURE & DEPLOYMENT NOTES:
1. Persistent Cookie Sessions: When "Remember me" is checked, an opaque random
   token (secrets.token_urlsafe) is stored in a browser cookie via CookieManager
   and ONLY its SHA-256 hash is stored in SQLite (`user_sessions`). Passwords and
   raw tokens are never stored in browser localStorage or logs.
2. Cloud Storage Limitation: On Streamlit Community Cloud, local SQLite storage is
   ephemeral across container restarts. For permanent cloud accounts and sessions,
   upgrade the database layer to PostgreSQL/Supabase.
"""
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import time
from datetime import datetime, timedelta

import bcrypt
import streamlit as st

import config
import database

try:
    import extra_streamlit_components as stx
except Exception:
    stx = None

MIN_PASSWORD = 6
MAX_BCRYPT_BYTES = 72
COOKIE_NAME = "nexora_session"
SETTING_KEYS = ("s_light", "s_text", "s_motion", "s_splash")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


# ----------------------------------------------------------------------
# Database & Hashing Helpers
# ----------------------------------------------------------------------
def init_users():
    database.init_db()


def _bcrypt_hash(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("utf-8")


def _bcrypt_verify(password: str, stored_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8"))
    except Exception:
        return False


def _legacy_pbkdf2_verify(password: str, salt: bytes, pw_hash: bytes) -> bool:
    if not salt or not pw_hash:
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return hmac.compare_digest(digest, pw_hash)


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _normalize_email(email: str) -> str:
    return (email or "").strip().lower()


# ----------------------------------------------------------------------
# Cookie Manager Bridge (for Remember Me across browser restarts)
# ----------------------------------------------------------------------
def _get_cookie_manager():
    if stx is None:
        return None
    if "_nx_cookie_mgr" not in st.session_state:
        st.session_state["_nx_cookie_mgr"] = stx.CookieManager(key="nx_cookie_mgr")
    return st.session_state["_nx_cookie_mgr"]


def _read_session_cookie():
    """Read opaque session token from request cookies or CookieManager."""
    try:
        ctx_cookies = getattr(st, "context", None)
        if ctx_cookies is not None and ctx_cookies.cookies:
            tok = ctx_cookies.cookies.get(COOKIE_NAME)
            if tok:
                return str(tok)
    except Exception:
        pass

    cm = _get_cookie_manager()
    if cm is not None:
        try:
            all_c = cm.get_all(key="nx_get_all_cookies") or {}
            tok = all_c.get(COOKIE_NAME)
            if tok:
                return str(tok)
        except Exception:
            pass
    return None


def _write_session_cookie(raw_token: str, days: int):
    cm = _get_cookie_manager()
    if cm is not None:
        try:
            exp = datetime.now() + timedelta(days=int(days))
            cm.set(COOKIE_NAME, raw_token, expires_at=exp, key="nx_set_cookie")
        except Exception:
            pass


def _delete_session_cookie():
    cm = _get_cookie_manager()
    if cm is not None:
        try:
            cm.delete(COOKIE_NAME, key="nx_del_cookie")
        except Exception:
            pass


# ----------------------------------------------------------------------
# Account creation & verification
# ----------------------------------------------------------------------
def create_user(full_name: str, email: str, password: str, confirm_password: str):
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
        bcrypt.checkpw(b"dummy-check-value", bcrypt.gensalt(rounds=12))
        return None

    stored_bcrypt = row["password_hash"] or ""
    verified = False

    if stored_bcrypt:
        verified = _bcrypt_verify(password, stored_bcrypt)
    elif row["salt"] and row["pw_hash"]:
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
# Session helpers
# ----------------------------------------------------------------------
def current_user():
    return st.session_state.get("user")


def current_display_name():
    return st.session_state.get("display_name") or st.session_state.get("user") or "User"


def current_owner():
    return st.session_state.get("user")


def logout(revoke_all: bool = False):
    ss = st.session_state
    user = ss.get("user")
    tok_hash = ss.get("_session_token_hash")
    if revoke_all and user:
        database.revoke_all_user_sessions(user)
    elif tok_hash:
        database.revoke_session(tok_hash)

    _delete_session_cookie()
    ss["_just_logged_out"] = True

    for key in (
        "user", "user_email", "display_name", "_saved_settings",
        "_session_token_hash", "result", "analysis", "source_key",
        "ps_export", "ps_cache", "ps_ai_result",
    ):
        ss.pop(key, None)
    st.rerun()


def _login_ok(user_info: dict, remember_me: bool = False, method: str = "password"):
    ss = st.session_state
    owner_id = user_info["email"] or user_info["username"]
    ss["user"] = owner_id
    ss["user_email"] = owner_id
    ss["display_name"] = user_info["full_name"] or owner_id
    ss["_pending_settings"] = load_settings(owner_id)
    ss.pop("_just_logged_out", None)
    ss["result"] = None
    ss["analysis"] = None
    ss["source_key"] = None

    database.log_login_event(owner_id, "success", method=method)

    if remember_me:
        raw_token = secrets.token_urlsafe(32)
        tok_hash = _hash_token(raw_token)
        ttl_hours = config.REMEMBER_ME_DAYS * 24
        database.create_session(owner_id, tok_hash, ttl_hours=ttl_hours, remember_me=True)
        ss["_session_token_hash"] = tok_hash
        _write_session_cookie(raw_token, days=config.REMEMBER_ME_DAYS)

    st.rerun()


def _try_restore_persistent_session():
    """Restore authenticated session automatically from valid Remember Me cookie."""
    ss = st.session_state
    if ss.get("user") or ss.get("_just_logged_out"):
        return False

    raw_token = _read_session_cookie()
    if not raw_token:
        return False

    tok_hash = _hash_token(raw_token)
    sess = database.get_valid_session(tok_hash)
    if not sess:
        return False

    owner_id = sess.get("email") or sess.get("username") or sess.get("user_email")
    ss["user"] = owner_id
    ss["user_email"] = owner_id
    ss["display_name"] = sess.get("full_name") or owner_id
    ss["_session_token_hash"] = tok_hash
    ss["_pending_settings"] = load_settings(owner_id)
    database.log_login_event(owner_id, "restored", method="remember_me")
    return True


def account_activity_panel():
    """Show recent login history and session revocation button inside Sidebar."""
    user = current_user()
    if not user:
        return
    with st.expander("🛡️ Security & Login History"):
        hist = database.get_login_history(user, limit=6)
        if not hist:
            st.caption("No login events recorded yet.")
        else:
            for item in hist:
                st.caption(f"• {item['created_at']} — {item['status']} ({item['method']})")
        if st.button("🔒 Log out all remembered devices", key="btn_revoke_all", use_container_width=True):
            logout(revoke_all=True)


# ----------------------------------------------------------------------
# Login / Sign-up screen
# ----------------------------------------------------------------------
def login_screen(logo=None):
    ss = st.session_state
    _, mid, _ = st.columns([1, 1.5, 1])
    with mid:
        st.markdown(
            '<div class="nx-card" style="text-align:center">'
            '<h3 style="font-size:1.55rem;margin-bottom:.35rem">🔐 Welcome to NEXORA Smart Image Lab</h3>'
            '<span style="color:#9db4de">Sign in or create an account to access Pro Studio, '
            'AI Restoration, and your private enhancement history.</span></div>',
            unsafe_allow_html=True,
        )

        st.toggle("☀️ Light mode", key="s_light")
        tab_in, tab_up = st.tabs(["🔐 Log In", "📝 Sign Up"])

        with tab_in:
            with st.form("login_form", clear_on_submit=False):
                email_in = st.text_input("Email Address", placeholder="you@example.com")
                pw_in = st.text_input("Password", type="password", placeholder="Enter your password")
                remember = st.checkbox(
                    f"Remember me for {config.REMEMBER_ME_DAYS} days",
                    value=True,
                    help="Keeps you signed in when you reopen the website using a secure session cookie.",
                )
                go_in = st.form_submit_button("Log In", type="primary", use_container_width=True)

            if go_in:
                wait = ss.get("lock_until", 0) - time.time()
                if wait > 0:
                    st.error(f"Too many failed attempts. Please wait {int(wait) + 1} seconds.")
                else:
                    user_info = check_login(email_in, pw_in)
                    if user_info:
                        ss["fails"] = 0
                        _login_ok(user_info, remember_me=remember, method="password")
                    else:
                        if email_in.strip():
                            database.log_login_event(email_in, "failed", method="password")
                        ss["fails"] = ss.get("fails", 0) + 1
                        if ss["fails"] >= 5:
                            ss["lock_until"] = time.time() + 30
                            ss["fails"] = 0
                        st.error("Invalid email address or password.")

        with tab_up:
            with st.form("signup_form", clear_on_submit=False):
                full_name = st.text_input("Full Name", placeholder="Your full name")
                email_up = st.text_input("Email Address", placeholder="you@example.com")
                pw1 = st.text_input("Password", type="password", help=f"Minimum {MIN_PASSWORD} characters.")
                pw2 = st.text_input("Confirm Password", type="password")
                remember_up = st.checkbox(f"Keep me logged in ({config.REMEMBER_ME_DAYS} days)", value=True)
                go_up = st.form_submit_button("Create Account", type="primary", use_container_width=True)

            if go_up:
                ok, msg = create_user(full_name, email_up, pw1, pw2)
                if ok:
                    st.success(f"{msg} Signing you in...")
                    user_info = check_login(email_up, pw1)
                    if user_info:
                        _login_ok(user_info, remember_me=remember_up, method="signup")
                else:
                    st.error(msg)

        st.caption(
            "Security: Passwords are salted and hashed with bcrypt; Remember Me uses an opaque random "
            "session token matched against its SHA-256 hash in SQLite (no plain-text passwords or tokens stored). "
            "Note: On Streamlit Community Cloud, local SQLite storage may reset on container restarts."
        )


def require_login(logo=None):
    """Restore persistent session if available; otherwise show Login screen and stop."""
    init_users()
    if st.session_state.get("user"):
        return
    if _try_restore_persistent_session():
        st.rerun()
        return
    login_screen(logo)
    st.stop()