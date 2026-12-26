# MediaPipe VR Studio — 原生 Windows 桌面版 ＋ Android 頭顯手追（搭配 Trinus VR）

免開瀏覽器、免手把，用 **Android 手機當頭顯（跑 Trinus VR）＋ 電腦 Anker PowerConf C300** 實現 SteamVR **31 指骨手部追蹤（仿 Vision Pro）＋ 7 點全身追蹤（FBT）＋ 頭部 6DoF**。

---

## 1. 下載最新版本（GitHub Actions 自動編譯、帶版本號）

前往 **[Releases ➔ Latest](https://github.com/jslai1118/mediapipe-vr-studio/releases/latest)** 下載：
1. **`MediaPipeVRStudio-vX.Y.Z-bN-win64.zip`**：Windows 原生桌面程式（雙擊 `MediaPipeVRStudio.exe`，**不開網頁**）＋ 已編譯的 SteamVR 驅動 `driver_mediapipe_vr.dll`。
2. **`MediaPipeVR-HeadsetTracker-vX.Y.Z-bN.apk`**：Android 頭顯背景手追 App（固定正式金鑰簽署＋自動遞增 `versionCode`，**往後版本可直接覆蓋更新，不用先解除安裝**）。

---

## 2. 怎麼正確連接 SteamVR

1. **先完全關閉 SteamVR**。
2. 解壓 Windows zip，雙擊打開 **`MediaPipeVRStudio.exe`**。
3. 在「**SteamVR 連線**」分頁按下 **「安裝／修復驅動」**（程式會自動掃描所有磁碟的 SteamVR 位置、把驅動複製到純英文路徑 `C:\ProgramData\MediaPipeVR\driver\mediapipe_vr`、執行 `vrpathreg` 註冊、開啟 `activateMultipleDrivers = true` 與 Trinus 共存、並解除 SteamVR 安全模式封鎖，寫入無 BOM 的 UTF-8 設定檔）。
4. **重新啟動 SteamVR** 與 **Trinus VR**。
5. 看 `MediaPipeVRStudio.exe` 上方狀態列：
   - **`● SteamVR 驅動已連線`**（綠燈，顯示即時接收幀數）代表驅動已成功載入！SteamVR 狀態視窗會出現兩隻 Index 手把圖示。
   - 想先不裝手機測試？按左下角 **「開啟 SteamVR 測試模擬器」**，頭顯內應立刻看到左右手揮動與中指捏合。

---

## 3. 手機端使用與「手機算 ⇄ 電腦算」切換

1. 手機安裝 APK，允許 **相機、通知、顯示在其他應用程式上層（懸浮視窗）** 與 **關閉電池最佳化**（防止切回 Trinus VR 後系統把鏡頭停掉）。
2. 選擇運算方式（**手機端或電腦桌面程式皆可一鍵即時切換**）：
   - **傳畫面給電腦算（推薦）**：手機不做 MediaPipe 推論，直接壓縮 JPEG 串流到電腦 `TCP :8768`，由電腦跑 MediaPipe 並在視窗顯示即時鏡頭畫面，手機在頭顯內低溫省電。
   - **手機算完傳座標**：手機本機跑 MediaPipe，只送出約 1.5 KB 的座標封包到電腦 `UDP :8767`，最省 Wi-Fi 頻寬。
3. 點 **「自動搜尋電腦」**（支援同 Wi-Fi 或 USB 網路共用）➔ 點 **「啟動背景追蹤」** ➔ 直接切到 **Trinus VR** 放進頭顯。螢幕邊角極小圓點可拖到視野角落，連點兩下可回設定頁。

---

## 4. 預設手勢按鍵（防食指誤觸）

- **中指＋拇指捏合**：主按鍵（Trigger Click，含「中指須比食指更近」與「按住去抖時間」兩層防誤觸；也可在調試頁切回食指）。
- **無名指＋拇指短按**：A 鍵；**捏住拖曳**：虛擬搖桿（15% 死區）。
- **小指＋拇指捏合**：B 鍵。
