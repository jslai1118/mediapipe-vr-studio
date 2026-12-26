package com.mediapipevr.dualcam

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.provider.Settings
import android.text.InputType
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.util.concurrent.Executors

/**
 * v2.0 Multi-Node Control UI for MediaPipe VR Studio:
 *  - Role 1: HMD Headset Node (recommended: Galaxy S20 FE -> 0.5x UW 60fps Hands + Haptic/TTS Feedback)
 *  - Role 2: Desk Base Station Node (recommended: Galaxy A54 -> 5GHz Hotspot + 0.5x UW 30fps Full-Body Pose)
 *  - Zero-Firewall Reverse-Connect: phone opens TCP :8770 so PC connects outbound automatically without manual IP!
 */
class DualCamMediaPipeActivity : ComponentActivity() {

    private lateinit var config: TrackerConfig
    private val ioExec = Executors.newSingleThreadExecutor()
    private val uiHandler = Handler(Looper.getMainLooper())
    private var suppressSpinnerEvents = false

    private lateinit var statusTitle: TextView
    private lateinit var statusConn: TextView
    private lateinit var statusDetail: TextView
    private lateinit var localIpText: TextView
    private lateinit var ipInput: EditText
    private lateinit var portInput: EditText
    private lateinit var startStopBtn: Button
    private lateinit var overlayPermBtn: Button
    private lateinit var batteryBtn: Button
    private lateinit var mountSpinner: Spinner
    private lateinit var computeSpinner: Spinner
    private lateinit var overlaySpinner: Spinner

    private val deskDimRunnable = Runnable {
        if (HeadsetTrackerService.latestStatus.running &&
            config.mountMode == MountMode.DESK &&
            config.deskKeepScreenDim
        ) {
            val lp = window.attributes
            lp.screenBrightness = 0.05f
            window.attributes = lp
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        config = TrackerConfig.load(this)
        intent?.getStringExtra("PC_IP")?.takeIf { it.isNotBlank() }?.let {
            config = config.copy(pcIp = it)
            config.save(this)
        }

        setContentView(buildUi())
        requestBasePermissions()
    }

    override fun dispatchTouchEvent(ev: MotionEvent?): Boolean {
        if (ev?.action == MotionEvent.ACTION_DOWN) {
            restoreBrightnessAndRescheduleDim()
        }
        return super.dispatchTouchEvent(ev)
    }

    override fun onResume() {
        super.onResume()
        config = TrackerConfig.load(this)
        syncSpinnersFromConfig()
        ipInput.setText(config.pcIp)
        HeadsetTrackerService.onStatusChanged = { st -> runOnUiThread { renderStatus(st) } }
        renderStatus(HeadsetTrackerService.latestStatus)
        refreshLocalIps()
        refreshPermissionButtons()
        restoreBrightnessAndRescheduleDim()
    }

    override fun onPause() {
        super.onPause()
        HeadsetTrackerService.onStatusChanged = null
        uiHandler.removeCallbacks(deskDimRunnable)
    }

    override fun onDestroy() {
        uiHandler.removeCallbacks(deskDimRunnable)
        ioExec.shutdownNow()
        super.onDestroy()
    }

    private fun restoreBrightnessAndRescheduleDim() {
        uiHandler.removeCallbacks(deskDimRunnable)
        val lp = window.attributes
        if (lp.screenBrightness >= 0f) {
            lp.screenBrightness = WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
            window.attributes = lp
        }
        val keepOn = HeadsetTrackerService.latestStatus.running &&
            config.mountMode == MountMode.DESK &&
            config.deskKeepScreenDim
        if (keepOn) {
            window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            uiHandler.postDelayed(deskDimRunnable, 30_000L)
        } else {
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
    }

    private fun syncSpinnersFromConfig() {
        suppressSpinnerEvents = true
        try {
            mountSpinner.setSelection(MountMode.entries.indexOf(config.mountMode))
            computeSpinner.setSelection(ComputeMode.entries.indexOf(config.computeMode))
            overlaySpinner.setSelection(OverlayMode.entries.indexOf(config.overlayMode))
        } finally {
            suppressSpinnerEvents = false
        }
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    private fun cardBg(colorHex: String, radiusDp: Int = 12): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(radiusDp).toFloat()
            setColor(Color.parseColor(colorHex))
        }

    private fun buildUi(): View {
        val scroll = ScrollView(this).apply {
            setBackgroundColor(Color.parseColor("#0B1120"))
            isFillViewport = true
        }
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(22), dp(16), dp(32))
        }

        root.addView(TextView(this).apply {
            text = "MediaPipe VR 節點追蹤  v${BuildConfig.VERSION_NAME}"
            textSize = 19f
            setTypeface(null, Typeface.BOLD)
            setTextColor(Color.parseColor("#F8FAFC"))
        })
        root.addView(TextView(this).apply {
            text = "裝置：${TrackerConfig.friendlyModelName()} ｜ 節點編號：${config.nodeId}\n免填 IP 反向直連（自動穿透電腦熱點防火牆），支援雙機分工：S20 FE 頭顯手追 ＋ A54 桌面全身基地台。"
            textSize = 12f
            setTextColor(Color.parseColor("#94A3B8"))
            setPadding(0, dp(4), 0, dp(10))
        })

        // Status Card
        val statusCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = cardBg("#1E293B")
            setPadding(dp(14), dp(12), dp(14), dp(12))
        }
        statusTitle = TextView(this).apply {
            text = "● 未啟動"
            textSize = 15f
            setTypeface(null, Typeface.BOLD)
            setTextColor(Color.parseColor("#F59E0B"))
        }
        statusConn = TextView(this).apply {
            text = "連線：等待啟動（啟動後電腦端會自動主動連入本機 :${config.nodeServerPort}）"
            textSize = 12f
            setTextColor(Color.parseColor("#38BDF8"))
            setPadding(0, dp(4), 0, 0)
        }
        statusDetail = TextView(this).apply {
            text = "v${BuildConfig.VERSION_NAME} (code ${BuildConfig.VERSION_CODE}) · 準備就緒"
            textSize = 12f
            setTextColor(Color.parseColor("#CBD5E1"))
            setPadding(0, dp(4), 0, 0)
        }
        localIpText = TextView(this).apply {
            text = "本機區網／熱點 IP：偵測中..."
            textSize = 11f
            setTextColor(Color.parseColor("#94A3B8"))
            setPadding(0, dp(4), 0, 0)
        }
        statusCard.addView(statusTitle)
        statusCard.addView(statusConn)
        statusCard.addView(statusDetail)
        statusCard.addView(localIpText)
        root.addView(statusCard, lpBottom(12))

        // Main Start/Stop Button
        startStopBtn = Button(this).apply {
            text = "啟動節點追蹤"
            textSize = 15f
            setTypeface(null, Typeface.BOLD)
            setTextColor(Color.WHITE)
            background = cardBg("#0D9488", 10)
            setPadding(dp(12), dp(14), dp(12), dp(14))
            setOnClickListener { toggleService() }
        }
        root.addView(startStopBtn, lpBottom(14))

        // Section 1: Device Role (HMD vs Desk Base Station)
        val roleCard = makeSectionCard("1. 本機角色分工（兩支手機請各選一個）")
        mountSpinner = makeSpinner(
            MountMode.entries.map { it.label },
            MountMode.entries.indexOf(config.mountMode)
        ) { idx ->
            if (suppressSpinnerEvents) return@makeSpinner
            val picked = MountMode.entries[idx]
            if (picked != config.mountMode) {
                val suggestedOverlay = if (picked == MountMode.DESK) OverlayMode.NONE else OverlayMode.DOT_KEEPALIVE
                saveConfig { copy(mountMode = picked, overlayMode = suggestedOverlay) }
                syncSpinnersFromConfig()
                restartIfRunning()
            }
        }
        roleCard.addView(mountSpinner, lpBottom(8))

        roleCard.addView(makeLabel("運算端切換（也可由電腦端對每支手機單獨切換）"))
        computeSpinner = makeSpinner(
            ComputeMode.entries.map { it.label },
            ComputeMode.entries.indexOf(config.computeMode)
        ) { idx ->
            if (suppressSpinnerEvents) return@makeSpinner
            val picked = ComputeMode.entries[idx]
            if (picked != config.computeMode) {
                saveConfig { copy(computeMode = picked) }
                restartIfRunning()
            }
        }
        roleCard.addView(computeSpinner)
        root.addView(roleCard, lpBottom(12))

        // Section 2: Zero-Firewall Auto Connection + Optional Manual PC IP
        val netCard = makeSectionCard("2. 連線設定（v2.0 免填 IP：電腦會自動連入本機 :8770）")
        netCard.addView(TextView(this).apply {
            text = "建議接法：A54 開 5GHz 熱點，電腦與 S20 FE 都連進 A54 熱點（切勿同時開 USB 網路共用與 Wi-Fi 熱點）。啟動本 App 後，電腦會主動連過來，不需設定 Windows 防火牆！"
            textSize = 11f
            setTextColor(Color.parseColor("#94A3B8"))
            setPadding(0, 0, 0, dp(8))
        })

        val ipRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        ipInput = EditText(this).apply {
            setText(config.pcIp)
            hint = "可留空（選填：手動指定電腦 IP）"
            setTextColor(Color.WHITE)
            setHintTextColor(Color.parseColor("#64748B"))
            background = cardBg("#0F172A", 8)
            setPadding(dp(10), dp(10), dp(10), dp(10))
            setSingleLine(true)
        }
        portInput = EditText(this).apply {
            setText(config.pcVideoPort.toString())
            inputType = InputType.TYPE_CLASS_NUMBER
            setTextColor(Color.WHITE)
            background = cardBg("#0F172A", 8)
            setPadding(dp(8), dp(10), dp(8), dp(10))
            setSingleLine(true)
        }
        ipRow.addView(ipInput, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
            marginEnd = dp(8)
        })
        ipRow.addView(portInput, LinearLayout.LayoutParams(dp(74), LinearLayout.LayoutParams.WRAP_CONTENT))
        netCard.addView(ipRow, lpBottom(8))

        val discoverBtn = Button(this).apply {
            text = "手動搜尋電腦 / 刷新本機 IP"
            textSize = 13f
            setTextColor(Color.parseColor("#E2E8F0"))
            background = cardBg("#334155", 8)
            setOnClickListener {
                refreshLocalIps()
                discoverPcHost()
            }
        }
        netCard.addView(discoverBtn)
        root.addView(netCard, lpBottom(12))

        // Section 3: Samsung 0.5x Ultrawide & Orientation
        val optCard = makeSectionCard("3. 鏡頭（三星 0.5x 超廣角直通・關閉 EIS）與方向")

        optCard.addView(makeLabel("後置鏡頭模式"))
        optCard.addView(makeSpinner(
            CameraMode.entries.map { it.label },
            CameraMode.entries.indexOf(config.cameraMode)
        ) { idx ->
            if (!suppressSpinnerEvents) {
                saveConfig { copy(cameraMode = CameraMode.entries[idx]) }
                restartIfRunning()
            }
        }, lpBottom(8))

        optCard.addView(makeLabel("防後台停鏡頭（頭顯切 Trinus VR 時請選極小懸浮點）"))
        overlaySpinner = makeSpinner(
            OverlayMode.entries.map { it.label },
            OverlayMode.entries.indexOf(config.overlayMode)
        ) { idx ->
            if (!suppressSpinnerEvents) {
                saveConfig { copy(overlayMode = OverlayMode.entries[idx]) }
                restartIfRunning()
            }
        }
        optCard.addView(overlaySpinner, lpBottom(8))

        val rotChoices = listOf(-1 to "自動旋轉（跟隨手機橫置方向）", 0 to "固定 0°", 90 to "固定 90°", 180 to "固定 180°", 270 to "固定 270°")
        optCard.addView(makeLabel("鏡頭畫面旋轉（放進頭顯上下顛倒時可改 180°）"))
        optCard.addView(makeSpinner(
            rotChoices.map { it.second },
            rotChoices.indexOfFirst { it.first == config.rotationDeg }.coerceAtLeast(0)
        ) { idx ->
            if (!suppressSpinnerEvents) saveConfig { copy(rotationDeg = rotChoices[idx].first) }
        }, lpBottom(8))

        optCard.addView(CheckBox(this).apply {
            text = "鏡頭左右反轉（水平鏡像，解決左右方向相反）"
            isChecked = config.flipHorizontal
            setTextColor(Color.parseColor("#F59E0B"))
            setOnCheckedChangeListener { _, checked -> saveConfig { copy(flipHorizontal = checked) } }
        })
        optCard.addView(CheckBox(this).apply {
            text = "反轉左右手（僅互換左手／右手標籤）"
            isChecked = config.swapHandedness
            setTextColor(Color.parseColor("#E2E8F0"))
            setOnCheckedChangeListener { _, checked -> saveConfig { copy(swapHandedness = checked) } }
        })
        optCard.addView(CheckBox(this).apply {
            text = "手機端算啟用 GPU 推論加速（S20 FE 高通建議開，不穩改 CPU）"
            isChecked = config.useGpu
            setTextColor(Color.parseColor("#E2E8F0"))
            setOnCheckedChangeListener { _, checked -> saveConfig { copy(useGpu = checked) } }
        })
        optCard.addView(CheckBox(this).apply {
            text = "桌面模式保持螢幕常亮並 30 秒自動微暗（A54 防烙印）"
            isChecked = config.deskKeepScreenDim
            setTextColor(Color.parseColor("#E2E8F0"))
            setOnCheckedChangeListener { _, checked ->
                saveConfig { copy(deskKeepScreenDim = checked) }
                restoreBrightnessAndRescheduleDim()
            }
        })
        root.addView(optCard, lpBottom(12))

        // Section 4: Audio / TTS / Vibration Feedback (for speakerless PCs like AG32C!)
        val fbCard = makeSectionCard("4. 校正與歸零回饋（電腦無喇叭時直接由手機提醒）")
        fbCard.addView(CheckBox(this).apply {
            text = "啟用手機中文語音＋倒數提示音（TTS + Beep）"
            isChecked = config.feedbackSound
            setTextColor(Color.parseColor("#E2E8F0"))
            setOnCheckedChangeListener { _, checked -> saveConfig { copy(feedbackSound = checked) } }
        })
        fbCard.addView(CheckBox(this).apply {
            text = "啟用頭顯震動觸覺回饋（靜音也能感受倒數與完成）"
            isChecked = config.feedbackVibrate
            setTextColor(Color.parseColor("#E2E8F0"))
            setOnCheckedChangeListener { _, checked -> saveConfig { copy(feedbackVibrate = checked) } }
        })
        val testFbBtn = Button(this).apply {
            text = "測試手機語音與震動回饋"
            textSize = 13f
            setTextColor(Color.WHITE)
            background = cardBg("#0284C7", 8)
            setOnClickListener {
                startService(Intent(this@DualCamMediaPipeActivity, HeadsetTrackerService::class.java).setAction(HeadsetTrackerService.ACTION_TEST_FEEDBACK))
            }
        }
        fbCard.addView(testFbBtn, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            topMargin = dp(6)
        })
        root.addView(fbCard, lpBottom(12))

        // Section 5: Permissions Card
        val permCard = makeSectionCard("5. 防止切到 Trinus VR 後鏡頭中斷的必要權限")
        overlayPermBtn = Button(this).apply {
            textSize = 13f
            setTextColor(Color.WHITE)
            background = cardBg("#2563EB", 8)
            setOnClickListener {
                startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName")))
            }
        }
        permCard.addView(overlayPermBtn, lpBottom(8))

        batteryBtn = Button(this).apply {
            textSize = 13f
            setTextColor(Color.WHITE)
            background = cardBg("#475569", 8)
            setOnClickListener { requestIgnoreBatteryOpt() }
        }
        permCard.addView(batteryBtn)
        root.addView(permCard, lpBottom(12))

        root.addView(TextView(this).apply {
            text = "提示：頭顯 S20 FE 啟動後切到 Trinus VR 裝入頭顯，邊角圓點綠＝追蹤中、藍＝電腦算串流、黃＝等電腦連入、青＝校正中；連點圓點兩下可回本頁。"
            textSize = 12f
            setTextColor(Color.parseColor("#94A3B8"))
        })

        scroll.addView(root)
        return scroll
    }

    private fun makeSectionCard(title: String): LinearLayout =
        LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = cardBg("#1E293B")
            setPadding(dp(14), dp(12), dp(14), dp(12))
            addView(TextView(this@DualCamMediaPipeActivity).apply {
                text = title
                textSize = 14f
                setTypeface(null, Typeface.BOLD)
                setTextColor(Color.parseColor("#38BDF8"))
                setPadding(0, 0, 0, dp(8))
            })
        }

    private fun makeLabel(textStr: String): TextView =
        TextView(this).apply {
            text = textStr
            textSize = 12f
            setTextColor(Color.parseColor("#CBD5E1"))
            setPadding(0, dp(2), 0, dp(4))
        }

    private fun makeSpinner(items: List<String>, selectedIndex: Int, onPick: (Int) -> Unit): Spinner =
        Spinner(this).apply {
            background = cardBg("#0F172A", 8)
            adapter = ArrayAdapter(this@DualCamMediaPipeActivity, android.R.layout.simple_spinner_dropdown_item, items)
            setSelection(selectedIndex.coerceIn(0, items.lastIndex))
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                    (view as? TextView)?.setTextColor(Color.WHITE)
                    onPick(position)
                }
                override fun onNothingSelected(parent: AdapterView<*>?) {}
            }
        }

    private fun lpBottom(bottomDp: Int): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            bottomMargin = dp(bottomDp)
        }

    private fun saveConfig(mut: TrackerConfig.() -> TrackerConfig) {
        config = config.mut()
        config.save(this)
    }

    private fun restartIfRunning() {
        if (HeadsetTrackerService.latestStatus.running) {
            ContextCompat.startForegroundService(
                this,
                Intent(this, HeadsetTrackerService::class.java).setAction(HeadsetTrackerService.ACTION_START)
            )
        }
    }

    private fun persistNetworkFields() {
        val ip = ipInput.text.toString().trim()
        val port = portInput.text.toString().trim().toIntOrNull() ?: 8768
        saveConfig { copy(pcIp = ip, pcVideoPort = port) }
    }

    private fun requestBasePermissions() {
        val needed = mutableListOf<String>()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            needed += Manifest.permission.CAMERA
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            needed += Manifest.permission.POST_NOTIFICATIONS
        }
        if (needed.isNotEmpty()) {
            ActivityCompat.requestPermissions(this, needed.toTypedArray(), 101)
        }
    }

    private fun refreshPermissionButtons() {
        val hasOverlay = Settings.canDrawOverlays(this)
        overlayPermBtn.text = if (hasOverlay) "✓ 已授權懸浮點（背景不中斷鏡頭）" else "授權「顯示在其他應用程式上層」（頭顯必開）"
        overlayPermBtn.background = cardBg(if (hasOverlay) "#15803D" else "#2563EB", 8)

        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        val ignored = pm.isIgnoringBatteryOptimizations(packageName)
        batteryBtn.text = if (ignored) "✓ 已關閉電池省電限制" else "關閉電池省電限制（防止長時間追蹤被殺）"
        batteryBtn.background = cardBg(if (ignored) "#15803D" else "#475569", 8)
    }

    @SuppressLint("BatteryLife")
    private fun requestIgnoreBatteryOpt() {
        try {
            startActivity(Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:$packageName")))
        } catch (_: Exception) {
            startActivity(Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS))
        }
    }

    private fun toggleService() {
        if (HeadsetTrackerService.latestStatus.running) {
            stopService(Intent(this, HeadsetTrackerService::class.java))
            return
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestBasePermissions()
            Toast.makeText(this, "請先允許相機權限", Toast.LENGTH_SHORT).show()
            return
        }
        persistNetworkFields()
        val intent = Intent(this, HeadsetTrackerService::class.java).setAction(HeadsetTrackerService.ACTION_START)
        ContextCompat.startForegroundService(this, intent)
        restoreBrightnessAndRescheduleDim()
    }

    private fun refreshLocalIps() {
        ioExec.execute {
            val ips = HeadsetTrackerService.getLocalLanIps()
            val txt = if (ips.isEmpty()) {
                "本機區網／熱點 IP：尚未連上 Wi-Fi 或尚未開熱點"
            } else {
                "本機區網／熱點 IP：${ips.joinToString(" | ")} (節點埠 :${config.nodeServerPort})"
            }
            runOnUiThread { localIpText.text = txt }
        }
    }

    private fun renderStatus(st: TrackerStatus) {
        if (st.running) {
            val roleTag = st.mountLabel
            statusTitle.text = "● 運行中 [$roleTag · ${st.computeModeLabel}] · ${st.fps} FPS"
            statusTitle.setTextColor(Color.parseColor(if (st.pcConnected) "#10B981" else "#38BDF8"))
            startStopBtn.text = "停止節點追蹤"
            startStopBtn.background = cardBg("#DC2626", 10)
        } else {
            statusTitle.text = "● 未啟動"
            statusTitle.setTextColor(Color.parseColor("#F59E0B"))
            val roleHint = if (config.mountMode == MountMode.DESK) "桌面全身基地台" else "頭顯手追節點（切回 Trinus VR）"
            startStopBtn.text = "啟動：$roleHint"
            startStopBtn.background = cardBg("#0D9488", 10)
        }

        statusConn.text = "連線：${st.connectionDesc}"
        statusConn.setTextColor(Color.parseColor(if (st.pcConnected) "#10B981" else "#38BDF8"))

        val detectPart = if (config.mountMode == MountMode.DESK) {
            if (st.poseDetected) "全身偵測中" else "等待入鏡"
        } else {
            "偵測 ${st.detectedHands} 手"
        }
        val fbPart = st.lastFeedback?.let { " | 提示: $it" } ?: ""
        val errPart = st.lastError?.let { "\n⚠ $it" } ?: ""
        statusDetail.text = "v${BuildConfig.VERSION_NAME} | ${st.activeModeDesc} | ${st.delegateName} | $detectPart | 實送 ${st.packetsSent} 幀$fbPart$errPart"
        if (st.localIps.isNotBlank()) {
            localIpText.text = "本機區網／熱點 IP：${st.localIps} (節點埠 :${config.nodeServerPort})"
        }
        restoreBrightnessAndRescheduleDim()
    }

    private fun discoverPcHost() {
        Toast.makeText(this, "正在掃描所有區網介面尋找電腦端...", Toast.LENGTH_SHORT).show()
        ioExec.execute {
            var foundIp: String? = null
            try {
                DatagramSocket().use { sock ->
                    sock.broadcast = true
                    sock.soTimeout = 1600
                    val probe = "MPVR_DISCOVER".toByteArray(Charsets.UTF_8)
                    val targets = HeadsetTrackerService.getDirectedBroadcasts().toMutableList()
                    for (extra in listOf("192.168.42.129", "192.168.137.1")) {
                        try { targets.add(InetAddress.getByName(extra)) } catch (_: Exception) {}
                    }
                    for (addr in targets) {
                        try {
                            sock.send(DatagramPacket(probe, probe.size, addr, config.pcUdpPort))
                        } catch (_: Exception) {}
                    }
                    val buf = ByteArray(128)
                    val resp = DatagramPacket(buf, buf.size)
                    sock.receive(resp)
                    val msg = String(resp.data, 0, resp.length, Charsets.UTF_8)
                    if (msg.startsWith("MPVR_HERE")) {
                        foundIp = resp.address.hostAddress
                    }
                }
            } catch (_: Exception) {}
            runOnUiThread {
                if (foundIp != null) {
                    ipInput.setText(foundIp)
                    persistNetworkFields()
                    Toast.makeText(this, "已找到電腦：$foundIp", Toast.LENGTH_SHORT).show()
                } else {
                    Toast.makeText(
                        this,
                        "未收到主動回應（v2.0 只要按上方「啟動節點追蹤」，電腦端會自動反向連入本機，不需手動填 IP！）",
                        Toast.LENGTH_LONG
                    ).show()
                }
            }
        }
    }
}
