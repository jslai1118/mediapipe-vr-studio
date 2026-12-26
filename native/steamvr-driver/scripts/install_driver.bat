@echo off
setlocal
echo === Installing MediaPipe VR 31-Bone Hand & FBT Driver into SteamVR ===

set "STEAMVR_DIR=C:\Program Files (x86)\Steam\steamapps\common\SteamVR"
if not exist "%STEAMVR_DIR%\bin\win64\vrpathreg.exe" (
    echo [ERROR] SteamVR not found at "%STEAMVR_DIR%". Edit STEAMVR_DIR in install_driver.bat.
    pause
    exit /b 1
)

set "DRIVER_ROOT=%~dp0mediapipe_vr"
if not exist "%DRIVER_ROOT%\driver.vrdrivermanifest" set "DRIVER_ROOT=%~dp0..\mediapipe_vr"
if not exist "%DRIVER_ROOT%\bin\win64\driver_mediapipe_vr.dll" (
    echo [WARN] driver_mediapipe_vr.dll not found in "%DRIVER_ROOT%\bin\win64". Download the GitHub Release zip.
)
"%STEAMVR_DIR%\bin\win64\vrpathreg.exe" adddriver "%DRIVER_ROOT%"

echo.
echo [INFO] Ensuring activateMultipleDrivers = true in steamvr.vrsettings so Trinus VR HMD + MediaPipe Hands/FBT coexist...
powershell -NoProfile -Command ^
  "$p = 'C:\Program Files (x86)\Steam\config\steamvr.vrsettings'; " ^
  "if (Test-Path $p) { " ^
  "  $j = Get-Content $p -Raw | ConvertFrom-Json; " ^
  "  if (-not $j.steamvr) { $j | Add-Member -NotePropertyName steamvr -NotePropertyValue ([pscustomobject]@{}) }; " ^
  "  $j.steamvr | Add-Member -Force -NotePropertyName activateMultipleDrivers -NotePropertyValue $true; " ^
  "  $j | ConvertTo-Json -Depth 10 | Set-Content $p -Encoding UTF8; " ^
  "  Write-Host '[OK] Updated steamvr.vrsettings (activateMultipleDrivers = true)' " ^
  "}"

echo.
echo [DONE] Restart SteamVR after compiling driver_mediapipe_vr.dll into mediapipe_vr\bin\win64\
pause
