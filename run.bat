@echo off
setlocal
cd /d "%~dp0"
title RagTax

REM ===== EDIT THESE TWO LINES =====
set DATA_URL=https://github.com/BinarySher/RagTax/releases/download/v1.0/data.zip
set START_SCRIPT=start.py
REM ================================

echo ============================================
echo   RagTax - setup and launch
echo ============================================
echo.

REM ---- 1. Make sure Python and Node are installed ----
python -c "import sys" >nul 2>nul
if errorlevel 1 (
    echo Python not found. Installing Python 3.13...
    winget install -e --id Python.Python.3.13 --accept-package-agreements --accept-source-agreements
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

REM ---- 2. Python environment and packages (first run only) ----
if not exist ".venv\Scripts\python.exe" (
    echo Creating Python environment...
    python -m venv .venv || goto :error
)
call .venv\Scripts\activate.bat

if not exist ".venv\installed.txt" (
    echo Installing Python packages. The first run can take 10+ minutes...
    python -m pip install --upgrade pip
    pip install -r requirements.txt || goto :error
    echo done> .venv\installed.txt
)

REM ---- 3. Frontend packages (first run only) ----
if not exist "frontend\node_modules" (
    echo Installing frontend packages...
    pushd frontend
    call npm install || (popd & goto :error)
    popd
)

REM ---- 4. Download the data (first run only) ----
if not exist "data\chroma_db\chroma.sqlite3" (
    echo Downloading data. This may take a while...
    powershell -NoProfile -Command "$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri '%DATA_URL%' -OutFile 'data.zip'" || goto :error
    powershell -NoProfile -Command "Expand-Archive -Force 'data.zip' '.'" || goto :error
    del data.zip
)

REM ---- 5. API keys (first run only) ----
if not exist ".env" if exist ".env.example" (
    copy .env.example .env >nul
    echo.
    echo A settings file will open. Fill in the API keys, save, and close it.
    notepad .env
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