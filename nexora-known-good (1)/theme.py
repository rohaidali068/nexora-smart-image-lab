"""
NEXORA Smart Image Lab - theme.py
App settings (Dark / Light mode, text size, calmer animations, welcome screen)
and the account box in the sidebar.
"""
import streamlit as st

import auth

# Light mode: the app is built dark, so we flip it. Pictures, the header banner
# and the full-screen overlays are flipped back so they keep their real colors.
LIGHT_CSS = """
html { filter: invert(1) hue-rotate(180deg); color-scheme: light; }
img, video, canvas, iframe, .nx-hero, #nx-splash, #nx-load { filter: invert(1) hue-rotate(180deg); }
.nx-hero img, #nx-splash img, #nx-load img { filter: none; }
iframe { background: #0b1433; border-radius: 18px; }
"""

TEXT_SIZES = {"Small": "88%", "Normal": "100%", "Large": "115%"}


def apply_settings():
    """Call once near the top (before the login screen)."""
    ss = st.session_state

    # settings loaded at login are applied here, before any widget uses them
    pending = ss.pop("_pending_settings", None)
    if pending:
        for key, value in pending.items():
            ss[key] = value

    ss.setdefault("s_light", False)
    ss.setdefault("s_text", "Normal")
    ss.setdefault("s_motion", False)
    ss.setdefault("s_splash", True)

    css = ""
    if ss["s_light"]:
        css += LIGHT_CSS
    size = TEXT_SIZES.get(ss["s_text"], "100%")
    if size != "100%":
        css += f"html {{ font-size: {size}; }}\n"
    if ss["s_motion"]:
        css += ".nx-card, .nx-hero { animation: none !important; }\n"
        css += "div.stButton > button, div.stDownloadButton > button { transition: none !important; }\n"
    if css:
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def sidebar_panel():
    """Account box + app settings. Call inside `with st.sidebar:`."""
    ss = st.session_state
    user = ss.get("user")

    if user:
        st.markdown(f"👤 **{ss.get('display_name', user)}**  \n<span style='opacity:.7'>@{user}</span>",
                    unsafe_allow_html=True)
        if st.button("Log out", key="btn_logout", use_container_width=True):
            auth.logout()
    else:
        st.markdown("👤 **Guest mode**  \n<span style='opacity:.7'>History is private to this visit</span>",
                    unsafe_allow_html=True)
        if st.button("Log in / Sign up", key="btn_login_guest", use_container_width=True):
            auth.logout()

    with st.expander("🎨 App settings"):
        st.toggle("☀️ Light mode", key="s_light")
        st.selectbox("Text size", list(TEXT_SIZES.keys()), key="s_text")
        st.toggle("Reduce animations", key="s_motion")
        st.toggle("Show welcome screen", key="s_splash",
                  help="Plays the animated intro when you open the app.")

    # remember each user's settings
    if user:
        current = {k: ss.get(k) for k in auth.SETTING_KEYS}
        if ss.get("_saved_settings") != current:
            auth.save_settings(user, current)
            ss["_saved_settings"] = current
    st.divider()
