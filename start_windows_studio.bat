@echo off
cd /d "%~dp0\native\pc-local-relay"
echo ====================================================================
echo  MediaPipe VR Studio — 本機 3D 調試台 + SteamVR / Trinus 橋接器
echo  - 自動開啟本機調試台網頁 : http://127.0.0.1:5173 (免裝 Node.js)
echo  - SteamVR 共享記憶體橋接 : ws://127.0.0.1:8765
echo  - 手機雙鏡接收匯流排     : ws://0.0.0.0:8766 / UDP :8767
echo ====================================================================
python -m pip install -q -r requirements.txt
python relay_server.py
pause
