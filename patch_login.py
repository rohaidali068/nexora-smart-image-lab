"""
NEXORA - patch_login.py
Adds the login screen and the app settings to your app.py.
Run it once from the project folder:   python patch_login.py
A backup of your app.py is saved as app_before_login.py first.
"""
import re
import sys
from pathlib import Path

APP = Path("app.py")
if not APP.exists():
    sys.exit("app.py was not found. Run this from the nexora-smart-image-lab folder.")

raw = APP.read_bytes().decode("utf-8")
newline = "\r\n" if "\r\n" in raw else "\n"
text = raw.replace("\r\n", "\n")

if "auth.require_login" in text:
    sys.exit("Already done: app.py already has the login code.")

results = []


def edit(name, pattern, repl, flags=re.M):
    global text
    new_text, count = re.subn(pattern, repl, text, count=1, flags=flags)
    results.append((name, count == 1))
    if count == 1:
        text = new_text


# 1) imports
edit("imports", r"^import database$", "import auth\nimport database\nimport theme")

# 2) settings + welcome screen + login gate (replaces the top-level show_splash() call)
edit("login gate", r"^show_splash\(\)$",
     "theme.apply_settings()\n"
     "if st.session_state.get(\"s_splash\", True):\n"
     "    show_splash()\n"
     "auth.require_login(logo_img)")

# 3) account box + app settings at the top of the sidebar settings
edit("sidebar", r"^([ \t]+)st\.header\(\s*[\"'][^\"']*Settings[\"']\s*\)",
     lambda m: f"{m.group(1)}theme.sidebar_panel()\n\n{m.group(0)}")

# 4) each user sees only their own history
edit("history", r"database\.get_history\(limit=(\d+)\)",
     lambda m: f"database.get_history(limit={m.group(1)}, owner=auth.current_owner())")

# 5) save each photo under the user's name
edit("save", r"^(\s*)database\.add_record\((.*)\)$",
     lambda m: f"{m.group(1)}database.add_record({m.group(2)}, owner=auth.current_owner())")

failed = [name for name, ok in results if not ok]
for name, ok in results:
    print(("OK      " if ok else "MISSING ") + name)

if failed:
    print("\nNothing was changed, because these places were not found in app.py:", ", ".join(failed))
    print("Send me a screenshot of this message and I will fix it.")
    sys.exit(1)

try:
    compile(text, "app.py", "exec")
except SyntaxError as e:
    print("\nThe result did not compile (", e, "). Nothing was changed.")
    sys.exit(1)

backup = Path("app_before_login.py")
if not backup.exists():
    backup.write_bytes(raw.encode("utf-8"))
APP.write_bytes(text.replace("\n", newline).encode("utf-8"))
print("\nDone! Your old file was saved as app_before_login.py")
