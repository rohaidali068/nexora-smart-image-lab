"""
NEXORA - patch_studio.py
Adds the "Pro Edit Studio" tab to your app.py.
Run it once from the project folder:   python patch_studio.py
A backup of your app.py is saved as app_before_studio.py first.
"""
import re
import sys
from pathlib import Path

APP = Path("app.py")
if not APP.exists():
    sys.exit("app.py was not found. Run this from the nexora-smart-image-lab folder.")
if not Path("edit_studio.py").exists():
    sys.exit("edit_studio.py was not found in this folder. Create it first.")

raw = APP.read_bytes().decode("utf-8")
newline = "\r\n" if "\r\n" in raw else "\n"
text = raw.replace("\r\n", "\n")

if "edit_studio.render" in text:
    sys.exit("Already done: app.py already has the Pro Edit Studio tab.")

results = []


def edit(name, pattern, repl, flags=re.M):
    global text
    new_text, count = re.subn(pattern, repl, text, count=1, flags=flags)
    results.append((name, count == 1))
    if count == 1:
        text = new_text


edit("import", r"^import database$", "import database\nimport edit_studio")

edit("tabs", r"^tab_enhance, tab_history, tab_about = st\.tabs\(\[.*\]\)$",
     'tab_enhance, tab_studio, tab_history, tab_about = st.tabs(\n'
     '    ["✨ Enhance", "🎨 Pro Edit Studio", "🕘 History", "ℹ️ About"]\n)')

edit("studio tab", r"^with tab_history:$",
     "with tab_studio:\n"
     "    edit_studio.render(\n"
     "        viewer_builder=build_viewer,\n"
     "        load_image=load_image,\n"
     "        enhanced_result=st.session_state.get(\"result\"),\n"
     "    )\n\n\n"
     "with tab_history:")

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

backup = Path("app_before_studio.py")
if not backup.exists():
    backup.write_bytes(raw.encode("utf-8"))
APP.write_bytes(text.replace("\n", newline).encode("utf-8"))
print("\nDone! Your old file was saved as app_before_studio.py")