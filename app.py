"""
ONE-CLICK LAUNCHER  —  open this file in Spyder and press the green ▶ Run button (F5).

It will:
  1. install any missing packages (first time only)
  2. train the models if ./artifacts does not exist yet (first time only, a few minutes)
  3. start the Streamlit dashboard
  4. open it in your web browser automatically

To STOP the dashboard: press the red ■ stop button in Spyder's console (or Ctrl+C).
Keep this file in the same folder as app.py, hf_core.py and train.py.
"""

import importlib.util
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser

# ---------------------------------------------------------------------------
# 0. Work from the folder this file lives in (fixes "No module named hf_core")
# ---------------------------------------------------------------------------
try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # some consoles don't define __file__
    HERE = os.getcwd()
os.chdir(HERE)
PY = sys.executable

needed = ["app.py", "hf_core.py", "train.py", "requirements.txt"]
missing = [f for f in needed if not os.path.exists(os.path.join(HERE, f))]
if missing:
    raise SystemExit(f"❌ These files are missing from {HERE}: {missing}\n"
                     "Put run_dashboard.py in the same folder as app.py, hf_core.py and train.py.")

print(f"📁 Project folder: {HERE}")

# ---------------------------------------------------------------------------
# 1. Install missing packages
# ---------------------------------------------------------------------------
PACKAGES = {"streamlit": "streamlit", "plotly": "plotly", "sklearn": "scikit-learn",
            "scipy": "scipy", "pandas": "pandas", "joblib": "joblib", "jinja2": "jinja2",
            "ucimlrepo": "ucimlrepo"}
to_install = [pip for mod, pip in PACKAGES.items() if importlib.util.find_spec(mod) is None]
if to_install:
    print(f"📦 Installing: {', '.join(to_install)} (first time only)…")
    subprocess.check_call([PY, "-m", "pip", "install", *to_install])
else:
    print("✅ All packages installed")

# ---------------------------------------------------------------------------
# 2. Train models if needed
# ---------------------------------------------------------------------------
if not os.path.exists(os.path.join(HERE, "artifacts", "models.joblib")):
    print("🧠 Training models (first time only, takes a few minutes)…")
    subprocess.check_call([PY, "train.py"], cwd=HERE)
else:
    print("✅ Trained models found in ./artifacts")


# ---------------------------------------------------------------------------
# 3. Start Streamlit on a free port
# ---------------------------------------------------------------------------
def free_port(start=8501):
    for port in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start


PORT = free_port()
URL = f"http://localhost:{PORT}"
print(f"🚀 Starting dashboard at {URL} …")

proc = subprocess.Popen(
    [PY, "-m", "streamlit", "run", "app.py",
     "--server.port", str(PORT),
     "--server.headless", "true",          # we open the browser ourselves
     "--browser.gatherUsageStats", "false"],
    cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
)


def echo_output():
    for line in proc.stdout:
        print("   " + line.rstrip())


threading.Thread(target=echo_output, daemon=True).start()

# ---------------------------------------------------------------------------
# 4. Wait until the server answers, then open the browser
# ---------------------------------------------------------------------------
for _ in range(120):
    if proc.poll() is not None:
        raise SystemExit("❌ Streamlit stopped unexpectedly — see the messages above.")
    try:
        urllib.request.urlopen(URL, timeout=1)
        break
    except Exception:
        time.sleep(0.5)

webbrowser.open(URL)
print(f"\n🌐 Dashboard is open in your browser: {URL}")
print("   (If it didn't open, copy that link into Chrome.)")
print("■  To stop: press the red stop button in this console, or Ctrl+C.\n")

# ---------------------------------------------------------------------------
# Keep running until the user stops it, then shut Streamlit down cleanly
# ---------------------------------------------------------------------------
try:
    while proc.poll() is None:
        time.sleep(0.5)
except KeyboardInterrupt:
    pass
finally:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    print("🛑 Dashboard stopped.")
