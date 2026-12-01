@echo off
setlocal
cd /d "%~dp0"
title RagTax

REM Data bundle (vector DB + trained models), downloaded on first run.
set DATA_URL=https://github.com/KaziShahriar21/RagTax/releases/download/v1.0/data.zip

REM Python 3.11 is required: several pinned packages (chroma-hnswlib 0.7.3,
REM numpy 1.26.4, pandas 2.2.2, scikit-learn 1.4.2, pydantic-core 2.18.1)
REM have no Windows wheels for 3.12 / 3.13 and would need a C/Rust compiler.
set PYVER=3.11

echo ============================================
echo   RagTax - setup and launch
echo ============================================
echo.

REM ---- 1. Make sure Python 3.11 and Node are installed ----
py -%PYVER% -c "import sys" >nul 2>nul
if errorlevel 1 (
    echo Python %PYVER% not found. Installing Python %PYVER%...
    winget install -e --id Python.Python.%PYVER% --accept-package-agreements --accept-source-agreements
    set NEED_RESTART=1
)

where npm >nul 2>nul
if errorlevel 1 (
    echo Node.js not found. Installing Node.js LTS...
    winget install -e --id OpenJS.NodeJS.LTS --accept-package-agreements --accept-source-agreements
    set NEED_RESTART=1
)

if defined NEED_RESTART (
    echo.
    echo Required tools were installed.
    echo Please CLOSE this window and double-click run.bat again.
    pause
    exit /b
)

REM ---- 2. Python environment (rebuilt if it is not Python 3.11) ----
if exist ".venv\Scripts\python.exe" (
    .venv\Scripts\python.exe -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)" >nul 2>nul
    if errorlevel 1 (
        echo Existing .venv uses the wrong Python version. Recreating it...
        rmdir /s /q .venv
    )
)
if not exist ".venv\Scripts\python.exe" (
    echo Creating Python %PYVER% environment...
    py -%PYVER% -m venv .venv || goto :error
)
call .venv\Scripts\activate.bat

REM ---- 3. Python packages (reinstalled whenever requirements.txt changes) ----
fc /b requirements.txt .venv\installed-requirements.txt >nul 2>nul
if errorlevel 1 (
    echo Installing Python packages. The first run can take 10+ minutes...
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt || goto :error
    copy /y requirements.txt .venv\installed-requirements.txt >nul
)

REM ---- 4. Frontend packages (first run only) ----
if not exist "frontend\node_modules" (
    echo Installing frontend packages...
    pushd frontend
    call npm install || (popd & goto :error)
    popd
)

REM ---- 5. Download the data (first run only) ----
if not exist "data\chroma_db\chroma.sqlite3" (
    echo Downloading data. This may take a while...
    powershell -NoProfile -Command "$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri '%DATA_URL%' -OutFile 'data.zip'" || goto :error
    powershell -NoProfile -Command "Expand-Archive -Force 'data.zip' '.'" || goto :error
    del data.zip
)

if not exist "models\roberta_classifier.pkl" (
    echo.
    echo WARNING: models\roberta_classifier.pkl was not found.
    echo The classifier will not load. Train it with: python scripts\train_roberta.py
    echo.
)

REM ---- 6. Start the app ----
echo.
echo Starting RagTax... your browser will open at http://localhost:3000
python start.py
pause
exit /b

:error
echo.
echo Something went wrong. Scroll up to see the error message.
pause
exit /b 1
