@echo off
cd /d "%~dp0"
echo Starting MediaPipe VR Studio Local Relay (ws://127.0.0.1:8765 -> SteamVR & Trinus FreePIE)...
python -m pip install -q -r requirements.txt
python relay_server.py
pause
