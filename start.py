"""
start.py
--------
One-click launcher for RagTax.
Runs backend and frontend simultaneously.

Usage:
    python start.py
"""

import subprocess
import sys
import os
import time
import threading

os.environ["PYTHONIOENCODING"] = "utf-8"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def stream_output(process, prefix):
    """Stream process output to console with a prefix label."""
    for line in iter(process.stdout.readline, ''):
        print(f"[{prefix}] {line}", end="", flush=True)


def main():
    print("=" * 60)
    print("  RagTax - Starting Application")
    print("=" * 60)

    # ── Start backend ──────────────────────────────────────────────────────────
    print("\n[BACKEND] Starting at http://localhost:8000 ...")
    backend = subprocess.Popen(
        [sys.executable, "run_backend.py"],
        cwd      = BASE_DIR,
        stdout   = subprocess.PIPE,
        stderr   = subprocess.STDOUT,
        text     = True,
        bufsize  = 1,
        encoding = "utf-8",
        errors   = "replace",
        env      = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    )

    time.sleep(3)

    # ── Start frontend ─────────────────────────────────────────────────────────
    print("[FRONTEND] Starting at http://localhost:3000 ...")
    frontend = subprocess.Popen(
        [sys.executable, "run_frontend.py"],
        cwd      = BASE_DIR,
        stdout   = subprocess.PIPE,
        stderr   = subprocess.STDOUT,
        text     = True,
        bufsize  = 1,
        encoding = "utf-8",
        errors   = "replace",
        env      = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    )

    # ── Stream logs from both in separate threads ──────────────────────────────
    threading.Thread(
        target=stream_output, args=(backend,  "BACKEND"),
        daemon=True).start()
    threading.Thread(
        target=stream_output, args=(frontend, "FRONTEND"),
        daemon=True).start()

    print("\n" + "=" * 60)
    print("  RagTax is running!")
    print("  Backend  -> http://localhost:8000")
    print("  Frontend -> http://localhost:3000")
    print("  API Docs -> http://localhost:8000/docs")
    print("  Press CTRL+C to stop both servers")
    print("=" * 60 + "\n")

    # ── Keep BOTH processes alive, exit if either crashes ─────────────────────
    try:
        while True:
            if backend.poll() is not None:
                print(f"\n[ERROR] Backend exited with code {backend.returncode}")
                frontend.terminate()
                break
            if frontend.poll() is not None:
                print(f"\n[ERROR] Frontend exited with code {frontend.returncode}")
                backend.terminate()
                break
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n\nShutting down RagTax ...")
        backend.terminate()
        frontend.terminate()
        print("Stopped.")
        sys.exit(0)


if __name__ == "__main__":
    main()