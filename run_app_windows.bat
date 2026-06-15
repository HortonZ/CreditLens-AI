@echo off
setlocal

cd /d "%~dp0"

set "PYTHON_CMD="

where python >nul 2>nul
if %errorlevel%==0 set "PYTHON_CMD=python"

if "%PYTHON_CMD%"=="" (
    where py >nul 2>nul
    if %errorlevel%==0 set "PYTHON_CMD=py -3"
)

if "%PYTHON_CMD%"=="" (
    if exist "C:\Users\18145\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" (
        set "PYTHON_CMD=C:\Users\18145\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
    )
)

if "%PYTHON_CMD%"=="" (
    echo Python was not found. Install Python 3.10+ or run with the bundled Codex Python path.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    %PYTHON_CMD% -m venv .venv
)

".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt

if not exist "models\logistic_model.joblib" (
    ".venv\Scripts\python.exe" src\train_models.py
)

start "" http://localhost:8501
".venv\Scripts\python.exe" -m streamlit run app.py

endlocal
