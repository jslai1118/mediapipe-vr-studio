@echo off
chcp 65001 >nul
setlocal
echo ====================================================================
echo  MediaPipe VR Studio — SteamVR 驅動自動安裝／修復腳本
echo  (提示：也可以直接打開 MediaPipeVRStudio.exe 按一鍵安裝)
echo ====================================================================

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference = 'Stop'; " ^
  "$src = Join-Path '%~dp0' 'mediapipe_vr'; " ^
  "if (-not (Test-Path (Join-Path $src 'driver.vrdrivermanifest'))) { $src = Join-Path '%~dp0' '..\mediapipe_vr' }; " ^
  "if (-not (Test-Path (Join-Path $src 'bin\win64\driver_mediapipe_vr.dll'))) { throw '找不到 driver_mediapipe_vr.dll！' }; " ^
  "$steamPath = (Get-ItemProperty -Path 'HKCU:\Software\Valve\Steam' -ErrorAction SilentlyContinue).SteamPath; " ^
  "if (-not $steamPath) { $steamPath = 'C:\Program Files (x86)\Steam' }; " ^
  "$steamPath = $steamPath -replace '/', '\'; " ^
  "$candidates = @((Join-Path $steamPath 'steamapps\common\SteamVR')); " ^
  "$vdf = Join-Path $steamPath 'steamapps\libraryfolders.vdf'; " ^
  "if (Test-Path $vdf) { " ^
  "  foreach ($m in [regex]::Matches((Get-Content $vdf -Raw), '\"path\"\s+\"([^\"]+)\"')) { " ^
  "    $lib = $m.Groups[1].Value -replace '\\\\', '\'; " ^
  "    $candidates += (Join-Path $lib 'steamapps\common\SteamVR'); " ^
  "  } " ^
  "}; " ^
  "$vrDir = $candidates | Where-Object { Test-Path (Join-Path $_ 'bin\win64\vrpathreg.exe') } | Select-Object -First 1; " ^
  "if (-not $vrDir) { throw '找不到 SteamVR！請先在 Steam 安裝並啟動過一次 SteamVR。' }; " ^
  "Write-Host ('[OK] 找到 SteamVR: ' + $vrDir); " ^
  "$dest = 'C:\ProgramData\MediaPipeVR\driver\mediapipe_vr'; " ^
  "New-Item -ItemType Directory -Force -Path $dest | Out-Null; " ^
  "Copy-Item -Recurse -Force (Join-Path $src '*') $dest; " ^
  "$vrpathreg = Join-Path $vrDir 'bin\win64\vrpathreg.exe'; " ^
  "& $vrpathreg removedriver $dest | Out-Null; " ^
  "& $vrpathreg adddriver $dest; " ^
  "$cfg = Join-Path $steamPath 'config\steamvr.vrsettings'; " ^
  "if (Test-Path $cfg) { " ^
  "  $raw = [System.IO.File]::ReadAllText($cfg, [System.Text.UTF8Encoding]::new($false)); " ^
  "  $j = $raw | ConvertFrom-Json; " ^
  "} else { $j = [pscustomobject]@{} }; " ^
  "if (-not $j.steamvr) { $j | Add-Member -NotePropertyName steamvr -NotePropertyValue ([pscustomobject]@{}) }; " ^
  "$j.steamvr | Add-Member -Force -NotePropertyName activateMultipleDrivers -NotePropertyValue $true; " ^
  "if (-not $j.driver_mediapipe_vr) { $j | Add-Member -NotePropertyName driver_mediapipe_vr -NotePropertyValue ([pscustomobject]@{}) }; " ^
  "$j.driver_mediapipe_vr | Add-Member -Force -NotePropertyName enable -NotePropertyValue $true; " ^
  "$j.driver_mediapipe_vr | Add-Member -Force -NotePropertyName blocked_by_safe_mode -NotePropertyValue $false; " ^
  "$j.driver_mediapipe_vr | Add-Member -Force -NotePropertyName loadPriority -NotePropertyValue -10; " ^
  "$jsonOut = $j | ConvertTo-Json -Depth 10; " ^
  "[System.IO.File]::WriteAllText($cfg, $jsonOut, [System.Text.UTF8Encoding]::new($false)); " ^
  "Write-Host '[OK] 已安裝至 ASCII 安全路徑、註冊驅動、開啟 activateMultipleDrivers 並解除安全模式封鎖！'; " ^
  "Write-Host '[下一步] 請完全關閉並重新啟動 SteamVR，再開啟 MediaPipeVRStudio.exe。'"

pause
