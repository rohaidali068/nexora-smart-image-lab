"""
NEXORA Smart Image Lab - theme.py
App appearance settings (Dark / Light mode, text size, animations, welcome screen)
and the logged-in user card + logout control in the sidebar.
"""
import streamlit as st

import auth

LIGHT_CSS = """
html { filter: invert(1) hue-rotate(180deg); color-scheme: light; }
img, video, canvas, iframe, .nx-hero, #nx-splash, #nx-load { filter: invert(1) hue-rotate(180deg); }
.nx-hero img, #nx-splash img, #nx-load img { filter: none; }
iframe { background: #0b1433; border-radius: 18px; }
"""

TEXT_SIZES = {"Small": "88%", "Normal": "100%", "Large": "115%"}


def apply_settings():
    """Apply saved per-user UI preferences before rendering widgets."""
    ss = st.session_state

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
    """Render user welcome banner, Logout button, and App Settings inside `st.sidebar`."""
    ss = st.session_state
    user = ss.get("user")

    if user:
        display_name = auth.current_display_name()
        st.markdown(
            f'<div class="nx-user-box">'
            f'<b>Welcome, {display_name}</b>'
            f'<small>{user}</small>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if st.button("🚪 Logout", key="btn_logout", use_container_width=True):
            auth.logout()

    with st.expander("🎨 App settings"):
        st.toggle("☀️ Light mode", key="s_light")
        st.selectbox("Text size", list(TEXT_SIZES.keys()), key="s_text")
        st.toggle("Reduce animations", key="s_motion")
        st.toggle(
            "Show welcome screen",
            key="s_splash",
            help="Plays the animated intro when you open the app.",
        )

    if user:
        current = {k: ss.get(k) for k in auth.SETTING_KEYS}
        if ss.get("_saved_settings") != current:
            auth.save_settings(user, current)
            ss["_saved_settings"] = current

    st.divider()