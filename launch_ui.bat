@echo off
cd /d "%~dp0"
echo Launching ArmDream-MPPI Real-Time "Robot's Dream" Gradio Console...
.\.venv\Scripts\python.exe ui\app.py --port 7860
pause
