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
import android.os.PowerManager
import android.provider.Settings
import android.text.InputType
import android.view.Gravity
import android.view.View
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
 * Control UI for MediaPipe VR Headset Hand Tracker.
 * Displays app version, lets user switch between PC-Offload (stream JPEG video to PC) and
 * Phone-Edge (compute MediaPipe on phone), and starts the foreground camera + overlay service.
 */
class DualCamMediaPipeActivity : ComponentActivity() {

    private lateinit var config: TrackerConfig
    private val ioExec = Executors.newSingleThreadExecutor()

    private lateinit var statusTitle: TextView
    private lateinit var statusDetail: TextView
    private lateinit var ipInput: EditText
    private lateinit var portInput: EditText
    private lateinit var startStopBtn: Button
    private lateinit var overlayPermBtn: Button
    private lateinit var batteryBtn: Button
    private lateinit var computeSpinner: Spinner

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

    override fun onResume() {
        super.onResume()
        // Reload in case PC desktop app remotely switched compute mode
        config = TrackerConfig.load(this)
        computeSpinner.setSelection(ComputeMode.entries.indexOf(config.computeMode))
        HeadsetTrackerService.onStatusChanged = { st -> runOnUiThread { renderStatus(st) } }
        renderStatus(HeadsetTrackerService.latestStatus)
        refreshPermissionButtons()
    }

    override fun onPause() {
        super.onPause()
        HeadsetTrackerService.onStatusChanged = null
    }

    override fun onDestroy() {
        ioExec.shutdownNow()
        super.onDestroy()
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
            text = "MediaPipe VR 頭顯手追  v${BuildConfig.VERSION_NAME}"
            textSize = 19f
            setTypeface(null, Typeface.BOLD)
            setTextColor(Color.parseColor("#F8FAFC"))
        })
        root.addView(TextView(this).apply {
            text = "手機放頭顯跑 Trinus VR 時，背景維持鏡頭手追（支援「傳畫面給電腦算」與「手機算完傳座標」隨時切換，中指＋拇指＝主按鍵）。"
            textSize = 12f
            setTextColor(Color.parseColor("#94A3B8"))
            setPadding(0, dp(4), 0, dp(12))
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
        statusDetail = TextView(this).apply {
            text = "版本 v${BuildConfig.VERSION_NAME} (code ${BuildConfig.VERSION_CODE}) · 準備就緒"
            textSize = 12f
            setTextColor(Color.parseColor("#CBD5E1"))
            setPadding(0, dp(4), 0, 0)
        }
        statusCard.addView(statusTitle)
        statusCard.addView(statusDetail)
        root.addView(statusCard, lpBottom(12))

        // Main Start/Stop Button
        startStopBtn = Button(this).apply {
            text = "啟動背景追蹤（之後切回 Trinus VR）"
            textSize = 15f
            setTypeface(null, Typeface.BOLD)
            setTextColor(Color.WHITE)
            background = cardBg("#0D9488", 10)
            setPadding(dp(12), dp(14), dp(12), dp(14))
            setOnClickListener { toggleService() }
        }
        root.addView(startStopBtn, lpBottom(14))

        // Compute Mode Card (Requirement #4!)
        val computeCard = makeSectionCard("1. 運算端切換（也可在電腦端桌面程式一鍵切換）")
        computeSpinner = makeSpinner(
            ComputeMode.entries.map { it.label },
            ComputeMode.entries.indexOf(config.computeMode)
        ) { idx ->
            val picked = ComputeMode.entries[idx]
            if (picked != config.computeMode) {
                saveConfig { copy(computeMode = picked) }
                if (HeadsetTrackerService.latestStatus.running) {
                    // Restart running service cleanly to apply new mode immediately
                    ContextCompat.startForegroundService(
                        this,
                        Intent(this, HeadsetTrackerService::class.java).setAction(HeadsetTrackerService.ACTION_START)
                    )
                }
            }
        }
        computeCard.addView(computeSpinner)
        root.addView(computeCard, lpBottom(12))

        // PC Connection Card
        val netCard = makeSectionCard("2. 電腦連線設定（支援 USB 網路共用或同 Wi-Fi）")
        val ipRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        ipInput = EditText(this).apply {
            setText(config.pcIp)
            hint = "電腦 IP（USB 共用常見 192.168.42.129）"
            setTextColor(Color.WHITE)
            setHintTextColor(Color.parseColor("#64748B"))
            background = cardBg("#0F172A", 8)
            setPadding(dp(10), dp(10), dp(10), dp(10))
            setSingleLine(true)
        }
        portInput = EditText(this).apply {
            setText(config.pcUdpPort.toString())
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
            text = "自動搜尋電腦 (MediaPipeVRStudio.exe)"
            textSize = 13f
            setTextColor(Color.parseColor("#E2E8F0"))
            background = cardBg("#334155", 8)
            setOnClickListener { discoverPcHost() }
        }
        netCard.addView(discoverBtn)
        root.addView(netCard, lpBottom(12))

        // Camera & Headset Options Card
        val optCard = makeSectionCard("3. 頭顯與鏡頭設定")

        optCard.addView(makeLabel("手機架設位置"))
        optCard.addView(makeSpinner(
            MountMode.entries.map { it.label },
            MountMode.entries.indexOf(config.mountMode)
        ) { idx -> saveConfig { copy(mountMode = MountMode.entries[idx]) } }, lpBottom(8))

        optCard.addView(makeLabel("後置鏡頭模式"))
        optCard.addView(makeSpinner(
            CameraMode.entries.map { it.label },
            CameraMode.entries.indexOf(config.cameraMode)
        ) { idx -> saveConfig { copy(cameraMode = CameraMode.entries[idx]) } }, lpBottom(8))

        optCard.addView(makeLabel("防後台停鏡頭（懸浮點覆蓋於 Trinus VR 之上）"))
        optCard.addView(makeSpinner(
            OverlayMode.entries.map { it.label },
            OverlayMode.entries.indexOf(config.overlayMode)
        ) { idx -> saveConfig { copy(overlayMode = OverlayMode.entries[idx]) } }, lpBottom(8))

        val rotChoices = listOf(-1 to "自動旋轉（跟隨手機橫置方向）", 0 to "固定 0°", 90 to "固定 90°", 180 to "固定 180°", 270 to "固定 270°")
        optCard.addView(makeLabel("鏡頭畫面旋轉（放進頭顯上下顛倒時可改 180°）"))
        optCard.addView(makeSpinner(
            rotChoices.map { it.second },
            rotChoices.indexOfFirst { it.first == config.rotationDeg }.coerceAtLeast(0)
        ) { idx -> saveConfig { copy(rotationDeg = rotChoices[idx].first) } }, lpBottom(8))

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
            text = "手機算模式啟用 GPU 推論加速（不穩時可改 CPU）"
            isChecked = config.useGpu
            setTextColor(Color.parseColor("#E2E8F0"))
            setOnCheckedChangeListener { _, checked -> saveConfig { copy(useGpu = checked) } }
        })
        root.addView(optCard, lpBottom(12))

        // Permissions Card
        val permCard = makeSectionCard("4. 防止切到 Trinus VR 後鏡頭中斷的必要權限")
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
            text = "提示：點「啟動背景追蹤」後直接切到 Trinus VR 裝進頭顯。藍點＝傳畫面給電腦算、綠點＝手機端追到手、黃點＝搜尋中；連點兩下圓點可回到本頁。"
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

    private fun makeSpinner(items: List<String>, selected: Int, onPick: (Int) -> Unit): Spinner =
        Spinner(this).apply {
            background = cardBg("#0F172A", 8)
            val adp = ArrayAdapter(this@DualCamMediaPipeActivity, android.R.layout.simple_spinner_dropdown_item, items)
            adapter = adp
            setSelection(selected.coerceIn(0, items.lastIndex))
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(parent: AdapterView<*>?, view: View?, pos: Int, id: Long) {
                    (view as? TextView)?.setTextColor(Color.WHITE)
                    onPick(pos)
                }
                override fun onNothingSelected(parent: AdapterView<*>?) {}
            }
        }

    private fun lpBottom(bottomDp: Int): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { bottomMargin = dp(bottomDp) }

    private fun saveConfig(update: TrackerConfig.() -> TrackerConfig) {
        config = config.update()
        config.save(this)
    }

    private fun persistNetworkFields() {
        val ip = ipInput.text.toString().trim().ifEmpty { "192.168.42.129" }
        val port = portInput.text.toString().trim().toIntOrNull() ?: 8767
        saveConfig { copy(pcIp = ip, pcUdpPort = port) }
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
            ActivityCompat.requestPermissions(this, needed.toTypedArray(), 1001)
        }
    }

    private fun refreshPermissionButtons() {
        val hasOverlay = Settings.canDrawOverlays(this)
        overlayPermBtn.text = if (hasOverlay) "✓ 懸浮視窗權限已開啟" else "開啟「顯示在其他應用程式上層」（推薦防背景斷鏡頭）"
        overlayPermBtn.background = cardBg(if (hasOverlay) "#15803D" else "#2563EB", 8)

        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        val ignoring = pm.isIgnoringBatteryOptimizations(packageName)
        batteryBtn.text = if (ignoring) "✓ 已關閉電池最佳化" else "關閉電池最佳化（防止手機休眠降頻）"
        batteryBtn.background = cardBg(if (ignoring) "#15803D" else "#475569", 8)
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
    }

    private fun renderStatus(st: TrackerStatus) {
        if (st.running) {
            statusTitle.text = "● 運行中 [${st.computeModeLabel}] · ${st.fps} FPS"
            statusTitle.setTextColor(Color.parseColor("#10B981"))
            startStopBtn.text = "停止背景追蹤"
            startStopBtn.background = cardBg("#DC2626", 10)
        } else {
            statusTitle.text = "● 未啟動"
            statusTitle.setTextColor(Color.parseColor("#F59E0B"))
            startStopBtn.text = "啟動背景追蹤（之後切回 Trinus VR）"
            startStopBtn.background = cardBg("#0D9488", 10)
        }

        val errPart = st.lastError?.let { "\n⚠ $it" } ?: ""
        statusDetail.text = "v${BuildConfig.VERSION_NAME} | ${st.activeModeDesc} | ${st.delegateName} | 已送 ${st.packetsSent} 幀$errPart"
    }

    private fun discoverPcHost() {
        val port = portInput.text.toString().trim().toIntOrNull() ?: 8767
        Toast.makeText(this, "正在搜尋電腦端 MediaPipeVRStudio.exe...", Toast.LENGTH_SHORT).show()
        ioExec.execute {
            var foundIp: String? = null
            try {
                DatagramSocket().use { sock ->
                    sock.broadcast = true
                    sock.soTimeout = 1500
                    val probe = "MPVR_DISCOVER".toByteArray(Charsets.UTF_8)
                    val targets = listOf("255.255.255.255", "192.168.42.129", "192.168.137.1")
                    for (t in targets) {
                        try {
                            sock.send(DatagramPacket(probe, probe.size, InetAddress.getByName(t), port))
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
                    Toast.makeText(this, "未收到電腦回應，請確認電腦已執行 MediaPipeVRStudio.exe 並同網段", Toast.LENGTH_LONG).show()
                }
            }
        }
    }
}
