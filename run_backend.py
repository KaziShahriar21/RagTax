"""
run_backend.py
--------------
Starts the FastAPI backend server.

Usage:
    python run_backend.py
"""

import subprocess
import os
import sys

backend_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend")

if not os.path.exists(backend_dir):
    print("ERROR: backend/ folder not found.")
    sys.exit(1)

print("Starting backend at http://localhost:8000 ...")
print("Press CTRL+C to stop.\n")

subprocess.run(
    [sys.executable, "main.py"],
    cwd = backend_dir,
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
)