"""
run_frontend.py
---------------
Starts the React frontend dev server.

Usage:
    python run_frontend.py
"""

import subprocess
import os
import sys
import shutil

frontend_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend")

if not os.path.exists(frontend_dir):
    print("ERROR: frontend/ folder not found.")
    sys.exit(1)

print("Starting frontend at http://localhost:3000 ...")
print("Press CTRL+C to stop.\n")


def find_npm():
    """Find npm executable, checking PATH and common Windows install locations."""

    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if npm:
        return npm

    common_paths = [
        r"C:\Program Files\nodejs\npm.cmd",
        r"C:\Program Files (x86)\nodejs\npm.cmd",
        os.path.expanduser(r"~\AppData\Roaming\npm\npm.cmd"),
        os.path.expanduser(r"~\scoop\shims\npm.cmd"),
        r"C:\ProgramData\chocolatey\bin\npm.cmd",
    ]

    for path in common_paths:
        if os.path.isfile(path):
            return path

    return None


npm = find_npm()

if npm is None:
    print("ERROR: npm not found. Make sure Node.js is installed.")
    print("Download from: https://nodejs.org/")
    sys.exit(1)

print(f"Found npm at: {npm}")

subprocess.run(
    [npm, "run", "start"],   # ← FIXED: "start" instead of "dev"
    cwd    = frontend_dir,
    stdout = sys.stdout,
    stderr = sys.stderr,
    env    = {**os.environ, "PYTHONIOENCODING": "utf-8"}
)