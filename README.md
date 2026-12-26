# MediaPipe VR Studio — 異質三鏡頭全身追蹤 ＋ SteamVR 31 指骨直通調試台

專為 **Google AI Studio (Build Mode)** 打造的即時視覺動捕與調試應用，針對 **「電腦 Anker PowerConf C300 (115°) ＋ 手機超廣角 (~120°) ＋ 手機主鏡頭 (~78° 手部特寫)」** 異質三鏡頭架構設計，讓 **Trinus VR** 在沒有任何實體手把的情況下，同時擁有：
1. **仿 Apple Vision Pro 五指骨骼直通（`vr::VRSkeletalTracking_Full` 31-Bone Hand Skeleton）**
2. **3 / 5 / 7 點全身追蹤（虛擬 HTC Vive Trackers）**
3. **Trinus 3DoF 頭顯自動升級 6DoF 空間位移（透過 `FreePIE` 共享記憶體）**

---

## 0. 最快上手（全部在 GitHub 上跑／打包）

| 用途 | 位置 |
|---|---|
| 線上調試台（GitHub Pages，每次 push 自動部署） | https://jslai1118.github.io/mediapipe-vr-studio/ |
| Windows 一鍵包（GitHub Actions 自動打包） | [Releases ➔ latest ➔ `MediaPipeVRStudio-win64.zip`](https://github.com/jslai1118/mediapipe-vr-studio/releases/tag/latest) |
| Android 頭顯手追 App（GitHub Actions 自動打包） | [Releases ➔ latest ➔ `MediaPipeVR-HeadsetTracker.apk`](https://github.com/jslai1118/mediapipe-vr-studio/releases/tag/latest) |

**手機當頭顯（Trinus VR）＋ 電腦 Anker C300 使用方式：**
1. **電腦端**：解壓 `MediaPipeVRStudio-win64.zip` ➔ 執行 `install_driver.bat`（註冊驅動並開 `activateMultipleDrivers`）➔ 重開 SteamVR ➔ 雙擊 `MediaPipeVRStudio.exe`。
2. **手機端（頭顯內）**：安裝 `MediaPipeVR-HeadsetTracker.apk` ➔ 允許相機與「顯示在其他應用程式上層」懸浮視窗權限（防止切去 Trinus VR 時系統暫停鏡頭）➔ 點「自動搜尋電腦」➔ 點「啟動背景追蹤」➔ 直接切回 **Trinus VR** 裝入頭顯。螢幕邊角會有極小圓點（可拖到視野外）維持鏡頭存活。
3. **分工**：手機後置鏡頭在頭顯內第一人稱追雙手 31 指骨（自動跟隨 Trinus 轉頭）；桌上 Anker C300 負責 7 點全身追蹤（FBT）與頭部 6DoF。
4. **預設手勢按鍵（防食指誤觸）**：
   - **中指＋拇指捏合**：主按鍵（Trigger Click，含防誤觸專屬判定與去抖動，亦可在調試台切回食指）
   - **無名指＋拇指短按**：A 鍵；**捏住拖曳**：虛擬搖桿
   - **小指＋拇指捏合**：B 鍵

> 用 GitHub Pages（HTTPS）連本機橋接器時，Chrome 可能跳出「允許存取本機網路裝置」提示，請按允許；若被擋，改用 EXE 開出的 127.0.0.1:5173 本機調試台即可。

---

## 1. 一鍵匯入 Google AI Studio (Build Mode) 調試

本專案根目錄完全符合 Google AI Studio Build 規範（含 `metadata.json` 相機權限宣告、React 19 + TypeScript + Vite + `@mediapipe/tasks-vision` WebGPU + Three.js）：

1. 打開 **Google AI Studio** ➔ 左側切換至 **Build**。
2. 點選輸入框旁的 **`+` (Add files) ➔ `Import from GitHub`**，選擇本儲存庫。
3. 右側預覽視窗載入後：
   * 預設啟動 **「3-Cam 模擬三鏡動捕源」**，可免接線即時旋轉 3D 骨架、切換左右手 31 指骨特寫視角、測試食指捏合距離（mm）與調整 1€ Filter 防抖／防麻花指參數。
   * 切換至 **「實機 Anker C300」** 即可直接在瀏覽器以 WebGPU 60Hz 追蹤全身與雙手！
   * **注意**：開啟 Anker C300 前，請先在 `AnkerWork` 官方軟體關閉 **AI Auto-Frame** 並鎖定 **Fixed Angle 115°**。

---

## 2. 本機 SteamVR 驅動與共享記憶體橋接啟動步驟 (Windows)

### 步驟 A：編譯並註冊 SteamVR 原生 C++ 驅動
1. 將 Valve [OpenVR SDK](https://github.com/ValveSoftware/openvr) 放入 `native/steamvr-driver/third_party/openvr`，使用 CMake (Visual Studio x64) 編譯出 `driver_mediapipe_vr.dll` 輸出至 `native/steamvr-driver/mediapipe_vr/bin/win64/`。
2. 執行 `native/steamvr-driver/scripts/install_driver.bat`（腳本會自動透過 `vrpathreg.exe` 註冊驅動，並將 `steamvr.vrsettings` 的 `activateMultipleDrivers` 設為 `true`，確保 Trinus HMD 與本驅動同時運作）。

### 步驟 B：啟動本機低延遲 WebSocket 橋接器
1. 雙擊執行 `native/pc-local-relay/start_relay.bat`（監聽 `ws://127.0.0.1:8765` 與手機雙鏡接收埠 `:8766 / UDP :8767`）。
2. 在 Google AI Studio App 右側切到 **「SteamVR橋接」** 分頁，點擊 **「連線至本機 SteamVR 橋接器」**，即可將 60Hz 的 `2092-byte` 二進位骨骼封包寫入 `Local\MediaPipeVRSharedState` 驅動 SteamVR！

### 步驟 C：（進階）開啟手機「主鏡＋超廣角」雙物理流同開
* 透過 Android Studio 編譯安裝 `native/android-dualcam-sender`（基於 Android 9+ `Camera2` `LOGICAL_MULTI_CAMERA` API 同時開啟後置超廣角與主鏡頭，並在手機 GPU 直接執行 MediaPipe Tasks 回傳 2D 特徵點）。
* 將手機架設於與 Anker C300 **水平距離 60～90 cm** 的另一側，主鏡頭對準胸前手部操作區，即可啟用三視角焦距加權 DLT 毫米級手指追蹤！
