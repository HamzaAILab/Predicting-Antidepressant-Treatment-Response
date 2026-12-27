@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Complete the virtual environment and installation steps in the guide first.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run dashboard.py --server.address 127.0.0.1
pause
