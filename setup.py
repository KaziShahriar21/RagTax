"""
setup.py
--------
Run this ONCE to install all dependencies for RagTax.

Usage:
    python setup.py
"""

import subprocess
import sys
import os


PYTHON_DEPENDENCIES = [
    # PDF processing
    "pymupdf",
    "tqdm",

    # Data processing
    "pandas",
    "numpy",

    # RAG pipeline
    "sentence-transformers",
    "chromadb",

    # Backend API
    "fastapi",
    "uvicorn",

    # Utilities
    "python-dotenv",
    "scikit-learn",
    "scipy",
    "joblib",

    # BERT models
    "torch",
    "transformers",
    "accelerate",
]


def install_python_deps():
    print("=" * 60)
    print("STEP 1: Installing Python dependencies ...")
    print("=" * 60)

    for package in PYTHON_DEPENDENCIES:
        print(f"\nInstalling {package} ...")
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", package],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            print(f"   OK: {package} installed")
        else:
            print(f"   FAILED: {package} — {result.stderr.strip()}")


def install_frontend_deps():
    print("\n" + "=" * 60)
    print("STEP 2: Installing frontend dependencies ...")
    print("=" * 60)

    frontend_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "frontend")

    if not os.path.exists(frontend_dir):
        print("   frontend/ folder not found. Skipping.")
        return

    if not os.path.exists(os.path.join(frontend_dir, "package.json")):
        print("   package.json not found. Skipping.")
        return

    npm = "npm.cmd" if sys.platform == "win32" else "npm"
    print("\nRunning npm install ...")
    result = subprocess.run(
        [npm, "install"],
        cwd=frontend_dir,
        capture_output=True,
        text=True,
        shell=True
    )
    if result.returncode == 0:
        print("   OK: npm packages installed")
    else:
        print(f"   FAILED: {result.stderr.strip()}")


def print_next_steps():
    print("\n" + "=" * 60)
    print("Setup complete!")
    print("=" * 60)
    print("\nRun the pipeline in this order:\n")
    print("   python scripts/clean_pdfs.py")
    print("   python scripts/pdf_to_csv.py")
    print("   python scripts/label_unknowns.py")
    print("   python scripts/compare_models.py   <- NEW: compare all models")
    print("   python scripts/train.py")
    print("   python scripts/ingest.py")
    print("\nThen start the app:\n")
    print("   python start.py")
    print("=" * 60)


if __name__ == "__main__":
    install_python_deps()
    install_frontend_deps()
    print_next_steps()