package com.mediapipevr.dualcam

import android.Manifest
import android.annotation.SuppressLint
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.ImageFormat
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.SurfaceTexture
import android.graphics.YuvImage
import android.graphics.drawable.GradientDrawable
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.hardware.display.DisplayManager
import android.media.AudioManager
import android.media.Image
import android.media.ImageReader
import android.media.ToneGenerator
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.provider.Settings
import android.speech.tts.TextToSpeech
import android.util.Log
import android.util.Range
import android.util.Size
import android.view.Display
import android.view.Gravity
import android.view.MotionEvent
import android.view.Surface
import android.view.TextureView
import android.view.View
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.app.ActivityCompat
import androidx.core.app.NotificationCompat
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.OutputStream
import java.net.ConnectException
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.Inet4Address
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.NetworkInterface
import java.net.NoRouteToHostException
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketTimeoutException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.atan
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.tan

/**
 * v2.0 Multi-Node Background Camera2 Tracker (Galaxy S20 FE HMD + Galaxy A54 Desk Base Station).
 *
 * Key v2.0 upgrades:
 *  1. Zero-Firewall Reverse-Connect: listens on TCP :8770 and answers PC UDP :8769 scans
 *     so Windows PC connects OUTBOUND to both A54 (Hotspot Gateway) and S20 FE (Wi-Fi Client),
 *     completely bypassing Windows Public Network inbound firewall.
 *  2. Samsung One UI True 0.5x Ultrawide (CONTROL_ZOOM_RATIO) + TEMPLATE_PREVIEW + EIS/OIS OFF
 *     for zero-crop 123-deg FOV and 60fps HMD / 30fps Desk capture.
 *  3. Strict single-model loading per role:
 *     - HMD + PHONE_EDGE  -> HandLandmarker ONLY (Adreno GPU 45-60fps, <0.4 Mbps)
 *     - DESK + PHONE_EDGE -> PoseLandmarker ONLY (33 full-body points incl. world 3D)
 *     - PC_OFFLOAD        -> Fast NV21->JPEG MPV2 video stream (skips encoding when PC offline)
 *  4. PC-to-Phone TTS + ToneGenerator + Haptic Vibration feedback (for speakerless PCs like AG32C).
 */
class HeadsetTrackerService : Service() {

    private var config: TrackerConfig = TrackerConfig()
    private val mainHandler = Handler(Looper.getMainLooper())

    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null
    private val netExecutor = Executors.newSingleThreadExecutor()
    private val ctrlExecutor = Executors.newCachedThreadPool()

    // Full-duplex MPV2 TCP link (primary: PC reverse-connects to :8770; fallback: outbound to pcIp:8768)
    private val connLock = Any()
    private var serverSocket: ServerSocket? = null
    private var ctrlUdpSocket: DatagramSocket? = null
    private var activeSocket: Socket? = null
    private var activeOut: OutputStream? = null
    private var activePcIp: String? = null
    private var activeIsReverse: Boolean = false
    private var lastOutboundAttemptMs: Long = 0L

    private var wakeLock: PowerManager.WakeLock? = null

    // Phone audio / TTS / vibration feedback (for PCs with no speakers)
    private var tts: TextToSpeech? = null
    @Volatile
    private var ttsReady: Boolean = false
    @Volatile
    private var pendingTtsText: String? = null
    private var toneGen: ToneGenerator? = null
    @Volatile
    private var flashColorOverride: String? = null
    @Volatile
    private var flashUntilMs: Long = 0L

    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var uwReader: ImageReader? = null
    private var mainReader: ImageReader? = null

    // Reusable per-stream buffers (avoid per-frame GC churn)
    private var uwPixels: IntArray? = null
    private var uwBitmap: Bitmap? = null
    private var mainPixels: IntArray? = null
    private var mainBitmap: Bitmap? = null
    private var uwNv21: ByteArray? = null
    private var mainNv21: ByteArray? = null

    private val uwBusy = AtomicBoolean(false)
    private val mainBusy = AtomicBoolean(false)
    private val uwLastTs = AtomicLong(0L)
    private val mainLastTs = AtomicLong(0L)
    private val videoSeq = AtomicLong(0L)

    private var uwSensorOrientation = 90
    private var mainSensorOrientation = 90
    private var uwFovDiagDeg = 123.0
    private var mainFovDiagDeg = 78.0
    private var activeLensDesc = "未啟動"

    private var handLandmarkerUw: HandLandmarker? = null
    private var handLandmarkerMain: HandLandmarker? = null
    private var poseLandmarkerUw: PoseLandmarker? = null

    // Floating overlay widgets
    private var windowManager: WindowManager? = null
    private var overlayRoot: View? = null
    private var overlayDot: View? = null
    private var overlayLabel: TextView? = null
    private var keepaliveTexture: TextureView? = null
    private var keepaliveSurface: Surface? = null

    // Telemetry
    private val packetCounter = AtomicLong(0L)
    private var frameCountWindow = 0
    private var fpsWindowStart = SystemClock.uptimeMillis()
    @Volatile
    private var currentFps = 0
    @Volatile
    private var currentHands = 0
    @Volatile
    private var currentPoseDetected = false
    @Volatile
    private var isStopping = false
    private var activeSingleFallback = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopSelf()
                return START_NOT_STICKY
            }
            ACTION_TEST_FEEDBACK -> {
                config = TrackerConfig.load(this)
                initFeedbackEngines()
                triggerFeedback(
                    tone = "done",
                    ttsText = if (config.mountMode == MountMode.HEADSET) "頭顯語音與震動測試正常" else "桌面基地台提示音正常",
                    vibratePattern = longArrayOf(0L, 90L, 70L, 140L),
                    flashHex = "#06B6D4",
                )
                return START_NOT_STICKY
            }
        }

        if (ActivityCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            != PackageManager.PERMISSION_GRANTED
        ) {
            updateStatus { copy(running = false, lastError = "缺少相機權限 (CAMERA)") }
            stopSelf()
            return START_NOT_STICKY
        }

        config = TrackerConfig.load(this)
        isStopping = false
        activeSingleFallback = false

        ensureNotificationChannel()
        val notif = buildNotification("準備啟動鏡頭...")
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA)
        } else {
            startForeground(NOTIF_ID, notif)
        }

        acquireWakeLock()
        initFeedbackEngines()
        attachFloatingOverlayIfAllowed()
        startDiscoveryResponder()
        startReverseTcpServer()
        startTrackingPipeline()

        return START_NOT_STICKY
    }

    private fun acquireWakeLock() {
        if (wakeLock?.isHeld == true) return
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "MediaPipeVR:HeadsetTracker")
            .apply { acquire(6 * 60 * 60 * 1000L) }
    }

    // -------------------- Phone Audio / TTS / Haptic Feedback Engine --------------------

    private fun initFeedbackEngines() {
        if (tts == null) {
            try {
                tts = TextToSpeech(applicationContext) { status ->
                    if (status == TextToSpeech.SUCCESS) {
                        val res = tts?.setLanguage(Locale.TAIWAN)
                        if (res == TextToSpeech.LANG_MISSING_DATA || res == TextToSpeech.LANG_NOT_SUPPORTED) {
                            tts?.setLanguage(Locale.TRADITIONAL_CHINESE)
                        }
                        ttsReady = true
                        val queued = pendingTtsText
                        pendingTtsText = null
                        if (!queued.isNullOrBlank() && config.feedbackSound) {
                            try {
                                tts?.speak(queued, TextToSpeech.QUEUE_FLUSH, null, "mpvr_fb_q")
                            } catch (_: Exception) {
                            }
                        }
                    }
                }
            } catch (e: Exception) {
                Log.w(TAG, "TTS init failed: ${e.message}")
            }
        }
        if (toneGen == null) {
            try {
                toneGen = ToneGenerator(AudioManager.STREAM_MUSIC, 88)
            } catch (e: Exception) {
                Log.w(TAG, "ToneGenerator init failed: ${e.message}")
            }
        }
    }

    private fun triggerFeedback(
        tone: String?,
        ttsText: String?,
        vibratePattern: LongArray?,
        flashHex: String?,
    ) {
        if (!flashHex.isNullOrBlank()) {
            flashColorOverride = flashHex
            flashUntilMs = SystemClock.uptimeMillis() + 2600L
            refreshOverlayVisuals()
        }
        if (!ttsText.isNullOrBlank()) {
            updateStatus { copy(lastFeedback = ttsText) }
        }
        if (config.feedbackSound) {
            try {
                when (tone) {
                    "tick" -> toneGen?.startTone(ToneGenerator.TONE_PROP_BEEP, 95)
                    "done" -> toneGen?.startTone(ToneGenerator.TONE_PROP_ACK, 260)
                    "recenter" -> toneGen?.startTone(ToneGenerator.TONE_PROP_BEEP2, 220)
                    "warn" -> toneGen?.startTone(ToneGenerator.TONE_PROP_NACK, 240)
                }
            } catch (_: Exception) {
            }
            if (!ttsText.isNullOrBlank()) {
                if (ttsReady) {
                    try {
                        tts?.speak(ttsText, TextToSpeech.QUEUE_FLUSH, null, "mpvr_fb")
                    } catch (_: Exception) {
                    }
                } else {
                    pendingTtsText = ttsText
                }
            }
        }
        if (config.feedbackVibrate && vibratePattern != null && vibratePattern.isNotEmpty()) {
            try {
                val vib: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    val vm = getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
                    vm?.defaultVibrator
                } else {
                    @Suppress("DEPRECATION")
                    getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
                }
                if (vib?.hasVibrator() == true) {
                    if (vibratePattern.size == 1) {
                        vib.vibrate(VibrationEffect.createOneShot(vibratePattern[0].coerceIn(20L, 600L), VibrationEffect.DEFAULT_AMPLITUDE))
                    } else {
                        vib.vibrate(VibrationEffect.createWaveform(vibratePattern, -1))
                    }
                }
            } catch (e: Exception) {
                Log.w(TAG, "Vibration failed: ${e.message}")
            }
        }
    }

    // -------------------- Zero-Firewall Multi-Node Discovery & Reverse TCP Server --------------------

    private fun startDiscoveryResponder() {
        if (ctrlUdpSocket != null) return
        ctrlExecutor.execute {
            try {
                val sock = DatagramSocket(null).apply {
                    reuseAddress = true
                    bind(InetSocketAddress(CTRL_UDP_PORT))
                    soTimeout = 1000
                }
                ctrlUdpSocket = sock
                val buf = ByteArray(512)
                while (!isStopping) {
                    try {
                        val pkt = DatagramPacket(buf, buf.size)
                        sock.receive(pkt)
                        val msg = String(pkt.data, 0, pkt.length, Charsets.UTF_8).trim()
                        val senderIp = pkt.address?.hostAddress
                        when {
                            msg.startsWith("MPVR_PC_SCAN") -> {
                                // Answer immediately to PC's outbound UDP pinhole so Windows Firewall lets reply through!
                                val reply = "MPVR_NODE_READY|${config.nodeId}|${config.mountMode.wireValue}|${config.nodeServerPort}|${config.computeMode.wireValue}|${TrackerConfig.friendlyModelName()}"
                                val rb = reply.toByteArray(Charsets.UTF_8)
                                sock.send(DatagramPacket(rb, rb.size, pkt.address, pkt.port))
                                if (!senderIp.isNullOrBlank() && config.pcIp.isBlank()) {
                                    config = config.copy(pcIp = senderIp)
                                    config.save(this)
                                }
                            }
                            msg.startsWith("SET_MODE:") -> {
                                applyRemoteModeSwitch(msg.removePrefix("SET_MODE:"))
                            }
                        }
                    } catch (_: SocketTimeoutException) {
                    } catch (_: Exception) {
                    }
                }
            } catch (e: Exception) {
                Log.w(TAG, "Discovery UDP :$CTRL_UDP_PORT bind failed: ${e.message}")
            }
        }
    }

    /**
     * Listens on TCP :8770 so Windows MediaPipeVRStudio.exe can initiate an OUTBOUND TCP connection
     * directly to this phone (bypassing Windows Public Network inbound firewall on hotspots!).
     */
    private fun startReverseTcpServer() {
        if (serverSocket != null) return
        ctrlExecutor.execute {
            try {
                val ss = ServerSocket().apply {
                    reuseAddress = true
                    bind(InetSocketAddress(config.nodeServerPort))
                    soTimeout = 1000
                }
                serverSocket = ss
                while (!isStopping) {
                    val client = try {
                        ss.accept()
                    } catch (_: SocketTimeoutException) {
                        continue
                    } catch (_: Exception) {
                        break
                    }
                    attachPcSocket(client, isReverse = true)
                }
            } catch (e: Exception) {
                Log.w(TAG, "Reverse TCP server :${config.nodeServerPort} failed: ${e.message}")
                updateStatus { copy(lastError = "節點埠 :${config.nodeServerPort} 開啟失敗: ${e.message}") }
            }
        }
    }

    private fun attachPcSocket(sock: Socket, isReverse: Boolean) {
        try {
            sock.tcpNoDelay = true
            sock.keepAlive = true
            sock.soTimeout = 0
        } catch (_: Exception) {
        }
        val remoteIp = sock.inetAddress?.hostAddress ?: "PC"
        synchronized(connLock) {
            closeActiveSocketLocked()
            activeSocket = sock
            activeOut = sock.getOutputStream()
            activePcIp = remoteIp
            activeIsReverse = isReverse
        }
        val desc = if (isReverse) "PC 反向直連 $remoteIp (免防火牆)" else "已連至 PC $remoteIp"
        updateStatus {
            copy(
                pcConnected = true,
                connectedPcIp = remoteIp,
                connectionDesc = desc,
                lastError = null,
            )
        }
        updateNotification("$desc | ${activeLensDesc}")
        refreshOverlayVisuals()

        // Push HELLO immediately so PC registers our node_id, mount, lens, and compute mode
        sendHelloFrame()

        // Spawn reader loop to receive PC control/feedback/ping commands on this duplex TCP connection
        ctrlExecutor.execute {
            runPcReaderLoop(sock)
        }
    }

    private fun runPcReaderLoop(sock: Socket) {
        try {
            val dis = DataInputStream(BufferedInputStream(sock.getInputStream()))
            val hdr = ByteArray(MPV2_HEADER_SIZE)
            while (!isStopping && !sock.isClosed) {
                dis.readFully(hdr)
                if (hdr[0] != 'M'.code.toByte() || hdr[1] != 'P'.code.toByte() ||
                    hdr[2] != 'V'.code.toByte() || hdr[3] != '2'.code.toByte()
                ) {
                    break
                }
                val bb = ByteBuffer.wrap(hdr).order(ByteOrder.LITTLE_ENDIAN)
                bb.position(4)
                val msgType = bb.get().toInt() and 0xFF
                bb.get() // flags
                bb.short // reserved
                val payloadLen = bb.int
                if (payloadLen < 0 || payloadLen > 1_000_000) break
                val body = ByteArray(payloadLen)
                if (payloadLen > 0) dis.readFully(body)

                if (msgType == MSG_CONTROL_JSON) {
                    handlePcControlJson(String(body, Charsets.UTF_8))
                }
            }
        } catch (_: Exception) {
        } finally {
            var wasActive = false
            synchronized(connLock) {
                if (activeSocket == sock) {
                    closeActiveSocketLocked()
                    wasActive = true
                }
            }
            if (wasActive && !isStopping) {
                updateStatus {
                    copy(
                        pcConnected = false,
                        connectedPcIp = null,
                        connectionDesc = "等待電腦自動連入 (本機 :${config.nodeServerPort})...",
                    )
                }
                refreshOverlayVisuals()
            }
        }
    }

    private fun handlePcControlJson(raw: String) {
        try {
            val j = JSONObject(raw)
            when (j.optString("cmd")) {
                "ping" -> {
                    val pong = JSONObject().apply {
                        put("node_id", config.nodeId)
                        put("pc_ms", j.optDouble("pc_ms", 0.0))
                        put("phone_ms", SystemClock.elapsedRealtime().toDouble())
                    }.toString().toByteArray(Charsets.UTF_8)
                    netExecutor.execute { sendFramed(MSG_PONG_JSON, pong) }
                }
                "set_mode" -> {
                    applyRemoteModeSwitch(j.optString("mode"))
                }
                "set_mount" -> {
                    val wanted = MountMode.fromName(j.optString("mount"))
                    if (wanted != config.mountMode) {
                        config = config.copy(mountMode = wanted)
                        config.save(this)
                        mainHandler.post { if (!isStopping) startTrackingPipeline() }
                    }
                }
                "set_flip" -> {
                    val flip = j.optBoolean("flip", config.flipHorizontal)
                    if (flip != config.flipHorizontal) {
                        config = config.copy(flipHorizontal = flip)
                        config.save(this)
                    }
                }
                "feedback" -> {
                    val tone = j.optString("tone", "")
                    val ttsText = j.optString("tts", "")
                    val flashHex = j.optString("flash_color", "")
                    val patArr = j.optJSONArray("vibrate_pattern")
                    val vibPat: LongArray? = if (patArr != null && patArr.length() > 0) {
                        LongArray(patArr.length()) { i -> patArr.optLong(i, 60L) }
                    } else if (j.has("vibrate_ms")) {
                        longArrayOf(j.optLong("vibrate_ms", 70L))
                    } else {
                        null
                    }
                    mainHandler.post {
                        triggerFeedback(tone, ttsText, vibPat, flashHex)
                    }
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "Control JSON parse error: ${e.message}")
        }
    }

    private fun applyRemoteModeSwitch(wire: String) {
        val wanted = ComputeMode.fromWireOrName(wire)
        if (wanted != config.computeMode) {
            config = config.copy(computeMode = wanted)
            config.save(this)
            mainHandler.post {
                if (!isStopping) startTrackingPipeline()
            }
        }
    }

    private fun sendHelloFrame() {
        val hello = JSONObject().apply {
            put("node_id", config.nodeId)
            put("model", TrackerConfig.friendlyModelName())
            put("mount", config.mountMode.wireValue)
            put("compute_mode", config.computeMode.wireValue)
            put("lens_desc", activeLensDesc)
            put("fov_diag", r2(uwFovDiagDeg))
            put("version", BuildConfig.VERSION_NAME)
            put("flip_h", config.flipHorizontal)
        }.toString().toByteArray(Charsets.UTF_8)
        netExecutor.execute { sendFramed(MSG_HELLO_JSON, hello) }
    }

    private fun tryOutboundFallbackIfNeeded() {
        if (isPcConnected()) return
        val ip = config.pcIp.trim()
        if (ip.isEmpty()) return
        val now = SystemClock.uptimeMillis()
        if (now - lastOutboundAttemptMs < 2500L) return
        lastOutboundAttemptMs = now
        try {
            val sock = Socket()
            sock.tcpNoDelay = true
            sock.connect(InetSocketAddress(ip, config.pcVideoPort), 900)
            attachPcSocket(sock, isReverse = false)
        } catch (e: SocketTimeoutException) {
            updateStatus {
                copy(
                    connectionDesc = "等待電腦主動連入 :${config.nodeServerPort}（主動連 $ip 逾時：可能是電腦公用網路防火牆）",
                )
            }
        } catch (e: ConnectException) {
            updateStatus {
                copy(connectionDesc = "等待電腦端啟動 MediaPipeVRStudio.exe（$ip 未監聽）")
            }
        } catch (e: NoRouteToHostException) {
            updateStatus {
                copy(lastError = "無法連往 $ip（不同網段或手機開了 VPN）")
            }
        } catch (_: Exception) {
        }
    }

    private fun isPcConnected(): Boolean = synchronized(connLock) {
        activeSocket != null && activeOut != null && !(activeSocket?.isClosed ?: true)
    }

    private fun sendFramed(msgType: Int, payload: ByteArray): Boolean {
        synchronized(connLock) {
            val out = activeOut ?: return false
            return try {
                val hdr = ByteBuffer.allocate(MPV2_HEADER_SIZE).order(ByteOrder.LITTLE_ENDIAN).apply {
                    put('M'.code.toByte())
                    put('P'.code.toByte())
                    put('V'.code.toByte())
                    put('2'.code.toByte())
                    put(msgType.toByte())
                    put(0.toByte())
                    putShort(0.toShort())
                    putInt(payload.size)
                }.array()
                out.write(hdr)
                out.write(payload)
                out.flush()
                true
            } catch (e: Exception) {
                closeActiveSocketLocked()
                updateStatus {
                    copy(
                        pcConnected = false,
                        connectedPcIp = null,
                        connectionDesc = "連線中斷，等待電腦自動重連 (:${config.nodeServerPort})...",
                    )
                }
                refreshOverlayVisuals()
                false
            }
        }
    }

    private fun closeActiveSocketLocked() {
        try { activeOut?.close() } catch (_: Exception) {}
        try { activeSocket?.close() } catch (_: Exception) {}
        activeOut = null
        activeSocket = null
        activePcIp = null
        activeIsReverse = false
    }

    // -------------------- Tracking Pipeline & Role-Strict Model Init --------------------

    private fun startTrackingPipeline() {
        teardownCameraAndModels()

        cameraThread = HandlerThread("MPVR-Camera").apply { start() }
        cameraHandler = Handler(cameraThread!!.looper)

        val mountShort = if (config.mountMode == MountMode.DESK) "桌面 Desk" else "頭顯 HMD"
        val modeShort = if (config.computeMode == ComputeMode.PC_OFFLOAD) "電腦算(傳影像)" else "手機算(傳座標)"
        val ipsStr = getLocalLanIps().joinToString(", ").ifEmpty { "未偵測到區網 IP" }
        updateStatus {
            copy(
                running = true,
                nodeId = config.nodeId,
                mountLabel = mountShort,
                computeModeLabel = modeShort,
                activeModeDesc = "初始化鏡頭...",
                delegateName = if (config.computeMode == ComputeMode.PC_OFFLOAD) "PC 端算" else "-",
                localIps = ipsStr,
                connectionDesc = if (isPcConnected()) connectionDesc else "等待電腦自動連入 (本機 :${config.nodeServerPort})...",
                lastError = null,
            )
        }

        cameraHandler?.post {
            try {
                if (config.computeMode == ComputeMode.PHONE_EDGE) {
                    initLandmarkersForRole()
                }
                openCameras(allowDual = config.cameraMode == CameraMode.AUTO_DUAL)
                if (isPcConnected()) {
                    sendHelloFrame()
                }
            } catch (e: Throwable) {
                Log.e(TAG, "Pipeline init failed", e)
                updateStatus {
                    copy(running = false, lastError = "啟動失敗: ${e.message}")
                }
                mainHandler.post { stopSelf() }
            }
        }
    }

    /**
     * Strict single-model loading per role:
     *  - HMD (S20 FE) : ONLY HandLandmarker (zero Pose heat -> 45~60fps Adreno GPU!)
     *  - DESK (A54)   : ONLY PoseLandmarker (33 full-body points + world 3D, zero wasted hand GPU load!)
     */
    private fun initLandmarkersForRole() {
        val tryDelegates = if (config.useGpu) listOf(Delegate.GPU, Delegate.CPU) else listOf(Delegate.CPU)
        var lastErr: Throwable? = null

        for (delegate in tryDelegates) {
            try {
                if (config.mountMode == MountMode.DESK) {
                    poseLandmarkerUw = buildPoseLandmarker(delegate)
                } else {
                    handLandmarkerUw = buildHandLandmarker(delegate, isMain = false)
                    if (config.cameraMode == CameraMode.AUTO_DUAL) {
                        handLandmarkerMain = buildHandLandmarker(delegate, isMain = true)
                    }
                }
                updateStatus { copy(delegateName = delegate.name) }
                return
            } catch (e: Throwable) {
                lastErr = e
                Log.w(TAG, "MediaPipe delegate $delegate failed, trying fallback", e)
                closeLandmarkers()
            }
        }
        throw IllegalStateException("MediaPipe 初始化失敗: ${lastErr?.message}", lastErr)
    }

    private fun buildHandLandmarker(delegate: Delegate, isMain: Boolean): HandLandmarker {
        val opts = HandLandmarker.HandLandmarkerOptions.builder()
            .setBaseOptions(
                BaseOptions.builder()
                    .setModelAssetPath("hand_landmarker.task")
                    .setDelegate(delegate)
                    .build()
            )
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setNumHands(2)
            .setMinHandDetectionConfidence(0.45f)
            .setMinHandPresenceConfidence(0.45f)
            .setMinTrackingConfidence(0.45f)
            .setResultListener { result, _ ->
                onHandResult(result, isMain)
                if (isMain) mainBusy.set(false) else uwBusy.set(false)
            }
            .setErrorListener { e ->
                Log.w(TAG, "HandLandmarker error (main=$isMain): ${e.message}")
                if (isMain) mainBusy.set(false) else uwBusy.set(false)
            }
            .build()
        return HandLandmarker.createFromOptions(this, opts)
    }

    private fun buildPoseLandmarker(delegate: Delegate): PoseLandmarker {
        val opts = PoseLandmarker.PoseLandmarkerOptions.builder()
            .setBaseOptions(
                BaseOptions.builder()
                    .setModelAssetPath("pose_landmarker_lite.task")
                    .setDelegate(delegate)
                    .build()
            )
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setNumPoses(1)
            .setMinPoseDetectionConfidence(0.48f)
            .setMinPosePresenceConfidence(0.48f)
            .setMinTrackingConfidence(0.48f)
            .setResultListener { result, _ ->
                onPoseResult(result)
                uwBusy.set(false)
            }
            .setErrorListener { e ->
                Log.w(TAG, "PoseLandmarker error: ${e.message}")
                uwBusy.set(false)
            }
            .build()
        return PoseLandmarker.createFromOptions(this, opts)
    }

    // -------------------- Samsung One UI 0.5x Ultrawide + Zero-EIS Camera2 --------------------

    private data class RearCameraPlan(
        val openCameraId: String,
        val uwPhysicalId: String?,
        val mainPhysicalId: String?,
        val singleRoleIsMain: Boolean,
        val zoomRatio: Float, // e.g. 0.5f for Samsung One UI logical UW switch!
        val uwOrientation: Int,
        val mainOrientation: Int,
        val uwFovDiag: Double,
        val mainFovDiag: Double,
        val description: String,
    )

    private fun computeDiagFov(chars: CameraCharacteristics, fallback: Double): Double {
        val focal = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
        val sensor = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
        if (focal != null && focal > 0f && sensor != null && sensor.width > 0f && sensor.height > 0f) {
            val diag = hypot(sensor.width.toDouble(), sensor.height.toDouble())
            return Math.toDegrees(2.0 * atan(diag / (2.0 * focal.toDouble())))
        }
        return fallback
    }

    private fun chooseCameraPlan(manager: CameraManager, allowDual: Boolean): RearCameraPlan {
        if (allowDual) {
            for (camId in manager.cameraIdList) {
                val chars = manager.getCameraCharacteristics(camId)
                if (chars.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_BACK) continue
                val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: intArrayOf()
                if (!caps.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA)) continue

                val physBack = chars.physicalCameraIds.filter { pid ->
                    try {
                        manager.getCameraCharacteristics(pid)
                            .get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
                    } catch (_: Exception) {
                        false
                    }
                }
                if (physBack.size >= 2) {
                    val sorted = physBack.sortedBy { pid ->
                        manager.getCameraCharacteristics(pid)
                            .get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
                            ?.firstOrNull() ?: 99f
                    }
                    val uwId = sorted[0]
                    val mainId = sorted[1]
                    val uwC = manager.getCameraCharacteristics(uwId)
                    val mainC = manager.getCameraCharacteristics(mainId)
                    val uwFov = computeDiagFov(uwC, 120.0)
                    val mainFov = computeDiagFov(mainC, 78.0)
                    return RearCameraPlan(
                        openCameraId = camId,
                        uwPhysicalId = uwId,
                        mainPhysicalId = mainId,
                        singleRoleIsMain = false,
                        zoomRatio = 1.0f,
                        uwOrientation = uwC.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90,
                        mainOrientation = mainC.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90,
                        uwFovDiag = uwFov,
                        mainFovDiag = mainFov,
                        description = String.format(Locale.US, "雙後鏡同開 (UW %.0f° + Main %.0f°)", uwFov, mainFov),
                    )
                }
            }
        }

        data class BackCam(val id: String, val focal: Float, val fov: Double, val orient: Int, val minZoom: Float)
        val backCams = manager.cameraIdList.mapNotNull { id ->
            try {
                val c = manager.getCameraCharacteristics(id)
                if (c.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_BACK) return@mapNotNull null
                val f = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 4.0f
                val fov = computeDiagFov(c, 82.0)
                val orient = c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
                val minZ = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                    c.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)?.lower ?: 1.0f
                } else {
                    1.0f
                }
                BackCam(id, f, fov, orient, minZ)
            } catch (_: Exception) {
                null
            }
        }

        if (backCams.isEmpty()) throw IllegalStateException("找不到任何後置鏡頭")

        val preferMain = config.cameraMode == CameraMode.SINGLE_MAIN
        if (preferMain) {
            val chosen = backCams.firstOrNull { it.fov in 65.0..95.0 } ?: backCams.maxBy { it.focal }
            return RearCameraPlan(
                openCameraId = chosen.id,
                uwPhysicalId = null,
                mainPhysicalId = null,
                singleRoleIsMain = true,
                zoomRatio = 1.0f,
                uwOrientation = chosen.orient,
                mainOrientation = chosen.orient,
                uwFovDiag = chosen.fov,
                mainFovDiag = chosen.fov,
                description = String.format(Locale.US, "1.0x 主鏡 (%.0f° · 無EIS)", chosen.fov),
            )
        }

        // Prefer a dedicated physical ultrawide ID if Samsung exposes one directly (FOV >= 100 deg)
        val directUw = backCams.filter { it.fov >= 100.0 }.maxByOrNull { it.fov }
        if (directUw != null) {
            return RearCameraPlan(
                openCameraId = directUw.id,
                uwPhysicalId = null,
                mainPhysicalId = null,
                singleRoleIsMain = false,
                zoomRatio = 1.0f,
                uwOrientation = directUw.orient,
                mainOrientation = directUw.orient,
                uwFovDiag = directUw.fov,
                mainFovDiag = directUw.fov,
                description = String.format(Locale.US, "獨立超廣角 (%.0f° · 無EIS)", directUw.fov),
            )
        }

        // Samsung One UI logical zoom fallback: switch rear logical camera to minZoom (0.5x / 0.6x) to engage 123-deg UW sensor!
        val zoomUw = backCams.minByOrNull { it.minZoom }!!
        if (zoomUw.minZoom < 0.92f) {
            val halfRad = Math.toRadians(zoomUw.fov * 0.5)
            val effFov = min(126.0, Math.toDegrees(2.0 * atan(tan(halfRad) / zoomUw.minZoom.toDouble())))
            return RearCameraPlan(
                openCameraId = zoomUw.id,
                uwPhysicalId = null,
                mainPhysicalId = null,
                singleRoleIsMain = false,
                zoomRatio = zoomUw.minZoom,
                uwOrientation = zoomUw.orient,
                mainOrientation = zoomUw.orient,
                uwFovDiag = effFov,
                mainFovDiag = effFov,
                description = String.format(Locale.US, "%.1fx 超廣角 (%.0f° · 無EIS)", zoomUw.minZoom, effFov),
            )
        }

        val widest = backCams.minBy { it.focal }
        return RearCameraPlan(
            openCameraId = widest.id,
            uwPhysicalId = null,
            mainPhysicalId = null,
            singleRoleIsMain = widest.fov < 95.0,
            zoomRatio = 1.0f,
            uwOrientation = widest.orient,
            mainOrientation = widest.orient,
            uwFovDiag = widest.fov,
            mainFovDiag = widest.fov,
            description = String.format(Locale.US, "後置廣角 (%.0f° · 無EIS)", widest.fov),
        )
    }

    private fun pickYuvSize(manager: CameraManager, camId: String): Size {
        val map = manager.getCameraCharacteristics(camId)
            .get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        val sizes = map?.getOutputSizes(ImageFormat.YUV_420_888) ?: return Size(640, 480)
        return sizes
            .filter { it.width in 480..720 && it.height in 320..540 }
            .minByOrNull { kotlin.math.abs(it.width - 640) + kotlin.math.abs(it.height - 360) }
            ?: sizes.minByOrNull { kotlin.math.abs(it.width - 640) }
            ?: Size(640, 480)
    }

    private fun pickTargetFpsRange(chars: CameraCharacteristics, isHeadset: Boolean): Range<Int>? {
        val ranges = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES) ?: return null
        if (ranges.isEmpty()) return null
        return if (isHeadset) {
            // S20 FE HMD: prefer [30, 60] or [60, 60] so hands run ultra-smooth 60fps in lit rooms without pitch-black auto-exposure
            ranges.firstOrNull { it.upper == 60 && it.lower in 24..30 }
                ?: ranges.firstOrNull { it.upper == 60 && it.lower == 60 }
                ?: ranges.filter { it.upper <= 60 }.maxByOrNull { it.upper * 100 + it.lower }
                ?: ranges.last()
        } else {
            // A54 Desk: steady 30fps for low heat and better low-light full-body pose visibility
            ranges.firstOrNull { it.upper == 30 && it.lower == 30 }
                ?: ranges.firstOrNull { it.upper == 30 && it.lower >= 15 }
                ?: ranges.filter { it.upper <= 30 }.maxByOrNull { it.upper * 100 + it.lower }
                ?: ranges.first()
        }
    }

    @SuppressLint("MissingPermission")
    private fun openCameras(allowDual: Boolean) {
        if (isStopping) return
        val manager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val plan = chooseCameraPlan(manager, allowDual)

        uwSensorOrientation = plan.uwOrientation
        mainSensorOrientation = plan.mainOrientation
        uwFovDiagDeg = plan.uwFovDiag
        mainFovDiagDeg = plan.mainFovDiag
        activeLensDesc = plan.description

        val isDual = plan.uwPhysicalId != null && plan.mainPhysicalId != null
        val sizeUw = pickYuvSize(manager, plan.uwPhysicalId ?: plan.openCameraId)
        val sizeMain = if (isDual) pickYuvSize(manager, plan.mainPhysicalId!!) else sizeUw

        uwReader?.close()
        mainReader?.close()
        uwReader = null
        mainReader = null

        if (isDual) {
            uwReader = ImageReader.newInstance(sizeUw.width, sizeUw.height, ImageFormat.YUV_420_888, 2).apply {
                setOnImageAvailableListener({ r -> onFrameAvailable(r, isMain = false) }, cameraHandler)
            }
            mainReader = ImageReader.newInstance(sizeMain.width, sizeMain.height, ImageFormat.YUV_420_888, 2).apply {
                setOnImageAvailableListener({ r -> onFrameAvailable(r, isMain = true) }, cameraHandler)
            }
        } else {
            val isMainRole = plan.singleRoleIsMain
            val reader = ImageReader.newInstance(sizeUw.width, sizeUw.height, ImageFormat.YUV_420_888, 2).apply {
                setOnImageAvailableListener({ r -> onFrameAvailable(r, isMain = isMainRole) }, cameraHandler)
            }
            if (isMainRole) mainReader = reader else uwReader = reader
        }

        updateStatus { copy(running = true, activeModeDesc = plan.description, lastError = null) }
        updateNotification("${plan.description} | ${latestStatus.connectionDesc}")

        manager.openCamera(plan.openCameraId, object : CameraDevice.StateCallback() {
            override fun onOpened(device: CameraDevice) {
                if (isStopping) {
                    device.close()
                    return
                }
                cameraDevice = device
                createSession(manager, device, plan)
            }

            override fun onDisconnected(device: CameraDevice) {
                device.close()
                if (cameraDevice == device) cameraDevice = null
                if (!isStopping) {
                    updateStatus { copy(lastError = "鏡頭被系統中斷，1.5秒後重連...") }
                    cameraHandler?.postDelayed({ openCameras(allowDual && !activeSingleFallback) }, 1500)
                }
            }

            override fun onError(device: CameraDevice, error: Int) {
                device.close()
                if (cameraDevice == device) cameraDevice = null
                if (!isStopping && isDual && !activeSingleFallback) {
                    activeSingleFallback = true
                    cameraHandler?.postDelayed({ openCameras(allowDual = false) }, 400)
                } else if (!isStopping) {
                    updateStatus { copy(lastError = "鏡頭錯誤碼 $error，重試中...") }
                    cameraHandler?.postDelayed({ openCameras(allowDual = false) }, 1800)
                }
            }
        }, cameraHandler)
    }

    private fun createSession(manager: CameraManager, device: CameraDevice, plan: RearCameraPlan) {
        val isDual = plan.uwPhysicalId != null && plan.mainPhysicalId != null
        val outputs = mutableListOf<OutputConfiguration>()
        val targets = mutableListOf<Surface>()

        if (isDual) {
            val uwSurf = uwReader!!.surface
            val mainSurf = mainReader!!.surface
            outputs += OutputConfiguration(uwSurf).apply { setPhysicalCameraId(plan.uwPhysicalId!!) }
            outputs += OutputConfiguration(mainSurf).apply { setPhysicalCameraId(plan.mainPhysicalId!!) }
            targets += uwSurf
            targets += mainSurf
        } else {
            val yuvSurf = (uwReader ?: mainReader)!!.surface
            outputs += OutputConfiguration(yuvSurf)
            targets += yuvSurf
            keepaliveSurface?.takeIf { it.isValid }?.let { prev ->
                outputs += OutputConfiguration(prev)
                targets += prev
            }
        }

        val chars = try {
            manager.getCameraCharacteristics(plan.openCameraId)
        } catch (_: Exception) {
            null
        }

        val sessionCfg = SessionConfiguration(
            SessionConfiguration.SESSION_REGULAR,
            outputs,
            { cmd -> cameraHandler?.post(cmd) },
            object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(session: CameraCaptureSession) {
                    if (isStopping) {
                        session.close()
                        return
                    }
                    captureSession = session
                    try {
                        // Use TEMPLATE_PREVIEW (not TEMPLATE_RECORD) so Samsung One UI doesn't silently engage EIS crop/lag!
                        val req = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                            targets.forEach { addTarget(it) }
                            set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF)

                            // Turn off OIS if supported so fast head turns don't create optical floating lag
                            val oisModes = chars?.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)
                            if (oisModes != null && oisModes.contains(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF)) {
                                set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF)
                            }

                            // Engage 0.5x ultrawide sensor on Samsung One UI logical rear camera
                            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && plan.zoomRatio < 0.98f) {
                                set(CaptureRequest.CONTROL_ZOOM_RATIO, plan.zoomRatio)
                            }

                            // Set safe AF mode (fixed-focus ultrawide only supports OFF)
                            val afModes = chars?.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: intArrayOf()
                            when {
                                afModes.contains(CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO) ->
                                    set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
                                afModes.contains(CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE) ->
                                    set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                                else ->
                                    set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                            }

                            // Role-specific FPS range (60fps on HMD S20 FE, steady 30fps on Desk A54)
                            if (chars != null) {
                                pickTargetFpsRange(chars, isHeadset = config.mountMode == MountMode.HEADSET)?.let { rng ->
                                    set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, rng)
                                }
                            }
                        }
                        session.setRepeatingRequest(req.build(), null, cameraHandler)
                    } catch (e: Exception) {
                        Log.e(TAG, "setRepeatingRequest failed", e)
                    }
                }

                override fun onConfigureFailed(session: CameraCaptureSession) {
                    if (!isStopping && isDual && !activeSingleFallback) {
                        activeSingleFallback = true
                        device.close()
                        cameraDevice = null
                        updateStatus { copy(lastError = "此手機不支援雙後鏡同開，已自動降級為 0.5x 超廣角單鏡") }
                        cameraHandler?.postDelayed({ openCameras(allowDual = false) }, 300)
                    } else if (!isStopping) {
                        updateStatus { copy(lastError = "鏡頭管線設定失敗") }
                    }
                }
            }
        )
        device.createCaptureSession(sessionCfg)
    }

    private fun currentRotationDegrees(sensorOrientation: Int): Int {
        if (config.rotationDeg >= 0) return config.rotationDeg
        val dm = getSystemService(Context.DISPLAY_SERVICE) as DisplayManager
        val dispRot = dm.getDisplay(Display.DEFAULT_DISPLAY)?.rotation ?: Surface.ROTATION_90
        val dispDeg = when (dispRot) {
            Surface.ROTATION_0 -> 0
            Surface.ROTATION_90 -> 90
            Surface.ROTATION_180 -> 180
            Surface.ROTATION_270 -> 270
            else -> 90
        }
        return (sensorOrientation - dispDeg + 360) % 360
    }

    private fun onFrameAvailable(reader: ImageReader, isMain: Boolean) {
        val img = reader.acquireLatestImage() ?: return
        val busyFlag = if (isMain) mainBusy else uwBusy
        if (!busyFlag.compareAndSet(false, true)) {
            img.close()
            return
        }

        if (config.computeMode == ComputeMode.PC_OFFLOAD) {
            // Skip JPEG encoding while PC is offline to keep phone cool & battery-friendly!
            if (!isPcConnected()) {
                img.close()
                netExecutor.execute {
                    try {
                        tryOutboundFallbackIfNeeded()
                    } finally {
                        busyFlag.set(false)
                    }
                }
                return
            }

            try {
                val w = img.width
                val h = img.height
                val nv21 = yuv420ToNv21(img, isMain)
                val rotDeg = currentRotationDegrees(if (isMain) mainSensorOrientation else uwSensorOrientation)
                val rotCode = ((rotDeg / 90) and 3).toByte()
                val roleByte: Byte = if (isMain) 1 else 0
                val mountByte: Byte = if (config.mountMode == MountMode.DESK) 1 else 0
                val flagsByte: Byte = ((if (config.swapHandedness) 1 else 0) or (if (config.flipHorizontal) 2 else 0)).toByte()
                val fov = (if (isMain) mainFovDiagDeg else uwFovDiagDeg).toFloat()
                val phoneTsLow32 = (SystemClock.elapsedRealtime() and 0xFFFFFFFFL).toInt()
                img.close()

                netExecutor.execute {
                    try {
                        val baos = ByteArrayOutputStream(24576)
                        YuvImage(nv21, ImageFormat.NV21, w, h, null)
                            .compressToJpeg(Rect(0, 0, w, h), config.jpegQuality.coerceIn(35, 90), baos)
                        val jpeg = baos.toByteArray()
                        val sub = ByteBuffer.allocate(16 + jpeg.size).order(ByteOrder.LITTLE_ENDIAN).apply {
                            put(roleByte)
                            put(mountByte)
                            put(rotCode)
                            put(flagsByte)
                            putFloat(fov)
                            putInt(videoSeq.incrementAndGet().toInt())
                            putInt(phoneTsLow32)
                            put(jpeg)
                        }.array()
                        if (sendFramed(MSG_VIDEO_JPEG, sub)) {
                            recordFrameTick(hands = -1, poseOk = null)
                        }
                    } finally {
                        busyFlag.set(false)
                    }
                }
                return
            } catch (e: Exception) {
                img.close()
                busyFlag.set(false)
                return
            }
        }

        // ComputeMode.PHONE_EDGE: run strict single model for this role (HMD = Hand ONLY, DESK = Pose ONLY)
        try {
            val bitmap = yuvToReusableRgbBitmap(img, isMain)
            val mpImg = BitmapImageBuilder(bitmap).build()
            val rot = currentRotationDegrees(if (isMain) mainSensorOrientation else uwSensorOrientation)
            val procOpts = ImageProcessingOptions.builder().setRotationDegrees(rot).build()

            val tsAtom = if (isMain) mainLastTs else uwLastTs
            val now = SystemClock.uptimeMillis()
            val ts = tsAtom.updateAndGet { prev -> if (now > prev) now else prev + 1L }

            if (config.mountMode == MountMode.DESK) {
                val pDet = poseLandmarkerUw
                if (pDet == null) {
                    busyFlag.set(false)
                } else {
                    pDet.detectAsync(mpImg, procOpts, ts)
                }
            } else {
                val hDet = if (isMain) (handLandmarkerMain ?: handLandmarkerUw) else handLandmarkerUw
                if (hDet == null) {
                    busyFlag.set(false)
                } else {
                    hDet.detectAsync(mpImg, procOpts, ts)
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "Frame dispatch error", e)
            busyFlag.set(false)
        } finally {
            img.close()
        }
    }

    private fun yuv420ToNv21(image: Image, isMain: Boolean): ByteArray {
        val w = image.width
        val h = image.height
        val ySize = w * h
        val total = ySize + (ySize / 2)
        var nv21 = if (isMain) mainNv21 else uwNv21
        if (nv21 == null || nv21.size != total) {
            nv21 = ByteArray(total)
            if (isMain) mainNv21 = nv21 else uwNv21 = nv21
        }

        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer
        val yRowStride = yPlane.rowStride
        val uvRowStride = uPlane.rowStride
        val uvPixelStride = uPlane.pixelStride

        var pos = 0
        if (yRowStride == w) {
            yBuf.rewind()
            yBuf.get(nv21, 0, ySize)
            pos = ySize
        } else {
            for (r in 0 until h) {
                yBuf.position(r * yRowStride)
                yBuf.get(nv21, pos, w)
                pos += w
            }
        }

        val halfH = h / 2
        val halfW = w / 2
        for (r in 0 until halfH) {
            val uvRow = r * uvRowStride
            for (c in 0 until halfW) {
                val idx = uvRow + c * uvPixelStride
                nv21[pos++] = vBuf.get(idx)
                nv21[pos++] = uBuf.get(idx)
            }
        }
        return nv21
    }

    private fun yuvToReusableRgbBitmap(image: Image, isMain: Boolean): Bitmap {
        val w = image.width
        val h = image.height
        val size = w * h

        var pixels = if (isMain) mainPixels else uwPixels
        var bmp = if (isMain) mainBitmap else uwBitmap
        if (pixels == null || pixels.size != size || bmp == null || bmp.width != w || bmp.height != h) {
            pixels = IntArray(size)
            bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            if (isMain) {
                mainPixels = pixels
                mainBitmap = bmp
            } else {
                uwPixels = pixels
                uwBitmap = bmp
            }
        }

        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer
        val yRowStride = yPlane.rowStride
        val uvRowStride = uPlane.rowStride
        val uvPixelStride = uPlane.pixelStride

        var outIdx = 0
        for (row in 0 until h) {
            val yRow = row * yRowStride
            val uvRow = (row shr 1) * uvRowStride
            for (col in 0 until w) {
                val y = (yBuf.get(yRow + col).toInt() and 0xFF)
                val uvIdx = uvRow + (col shr 1) * uvPixelStride
                val u = (uBuf.get(uvIdx).toInt() and 0xFF) - 128
                val v = (vBuf.get(uvIdx).toInt() and 0xFF) - 128

                val r = (y + ((359 * v) shr 8)).coerceIn(0, 255)
                val g = (y - ((88 * u + 183 * v) shr 8)).coerceIn(0, 255)
                val b = (y + ((454 * u) shr 8)).coerceIn(0, 255)
                pixels[outIdx++] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        bmp.setPixels(pixels, 0, w, 0, 0, w, h)
        return bmp
    }

    private fun recordFrameTick(hands: Int, poseOk: Boolean?) {
        if (hands >= 0) currentHands = hands
        if (poseOk != null) currentPoseDetected = poseOk
        frameCountWindow++
        val now = SystemClock.uptimeMillis()
        if (now - fpsWindowStart >= 1000L) {
            currentFps = ((frameCountWindow * 1000L) / max(1L, now - fpsWindowStart)).toInt()
            frameCountWindow = 0
            fpsWindowStart = now
            refreshOverlayVisuals()
        }
        val total = packetCounter.incrementAndGet()
        if (total == 1L || total % 12L == 0L) {
            updateStatus {
                copy(
                    fps = currentFps,
                    detectedHands = max(0, currentHands),
                    poseDetected = currentPoseDetected,
                    packetsSent = total,
                )
            }
        }
    }

    /** DESK + PHONE_EDGE: emits full 33-point body 2D + world 3D landmarks over MPV2 TCP. */
    private fun onPoseResult(result: PoseLandmarkerResult) {
        val hasPose = result.landmarks().isNotEmpty()
        val payload = JSONObject().apply {
            put("node_id", config.nodeId)
            put("role", "desk_phone")
            put("mount", "desk")
            put("fovDiagDeg", r2(uwFovDiagDeg))
            put("fps", max(1, currentFps))
            put("phoneTsMs", SystemClock.elapsedRealtime())
        }
        if (hasPose) {
            val arr2d = JSONArray()
            for (lm in result.landmarks()[0]) {
                arr2d.put(JSONArray().apply {
                    put(r4(if (config.flipHorizontal) 1.0f - lm.x() else lm.x()))
                    put(r4(lm.y()))
                    put(r4(lm.z()))
                    put(r4(lm.visibility().orElse(0.9f)))
                })
            }
            payload.put("pose2D", arr2d)

            val wList = result.worldLandmarks()
            if (wList.isNotEmpty() && wList[0].size == 33) {
                val arr3d = JSONArray()
                for (wlm in wList[0]) {
                    arr3d.put(JSONArray().apply {
                        put(r4(if (config.flipHorizontal) -wlm.x() else wlm.x()))
                        put(r4(wlm.y()))
                        put(r4(wlm.z()))
                    })
                }
                payload.put("poseWorld3D", arr3d)
            }
        }

        val bytes = payload.toString().toByteArray(Charsets.UTF_8)
        netExecutor.execute {
            if (!isPcConnected()) {
                tryOutboundFallbackIfNeeded()
                return@execute
            }
            if (sendFramed(MSG_LANDMARKS_JSON, bytes)) {
                recordFrameTick(hands = 0, poseOk = hasPose)
            }
        }
    }

    /** HMD + PHONE_EDGE: emits ultra-low-bandwidth 21-point hand landmarks over MPV2 TCP. */
    private fun onHandResult(result: HandLandmarkerResult, isMain: Boolean) {
        val handCount = result.landmarks().size
        val payload = JSONObject().apply {
            put("node_id", config.nodeId)
            put("role", if (isMain) "phone_main" else "phone_ultrawide")
            put("mount", config.mountMode.wireValue)
            put("fovDiagDeg", r2(if (isMain) mainFovDiagDeg else uwFovDiagDeg))
            put("fps", max(1, currentFps))
            put("phoneTsMs", SystemClock.elapsedRealtime())
        }

        val worldList = result.worldLandmarks()
        for (i in 0 until handCount) {
            val rawCat = result.handednesses().getOrNull(i)?.firstOrNull()?.categoryName() ?: "Right"
            var isLeft = rawCat.equals("Right", ignoreCase = true)
            val flipH = config.flipHorizontal
            if (flipH) isLeft = !isLeft
            if (config.swapHandedness) isLeft = !isLeft

            val arr2d = JSONArray()
            for (lm in result.landmarks()[i]) {
                val u = if (flipH) 1.0f - lm.x() else lm.x()
                arr2d.put(JSONArray().apply {
                    put(r4(u))
                    put(r4(lm.y()))
                    put(r4(lm.z()))
                })
            }
            payload.put(if (isLeft) "leftHand2D" else "rightHand2D", arr2d)

            if (i < worldList.size && worldList[i].size == 21) {
                val arr3d = JSONArray()
                for (wlm in worldList[i]) {
                    val wx = if (flipH) -wlm.x() else wlm.x()
                    arr3d.put(JSONArray().apply {
                        put(r4(wx))
                        put(r4(wlm.y()))
                        put(r4(wlm.z()))
                    })
                }
                payload.put(if (isLeft) "leftHandWorld3D" else "rightHandWorld3D", arr3d)
            }
        }

        val bytes = payload.toString().toByteArray(Charsets.UTF_8)
        netExecutor.execute {
            if (!isPcConnected()) {
                tryOutboundFallbackIfNeeded()
                return@execute
            }
            if (sendFramed(MSG_LANDMARKS_JSON, bytes)) {
                recordFrameTick(hands = handCount, poseOk = null)
            }
        }
    }

    private fun r4(v: Float): Double = kotlin.math.round(v.toDouble() * 10000.0) / 10000.0
    private fun r2(v: Double): Double = kotlin.math.round(v * 100.0) / 100.0

    // -------------------- Floating Overlay --------------------

    @SuppressLint("ClickableViewAccessibility")
    private fun attachFloatingOverlayIfAllowed() {
        removeFloatingOverlay()
        if (config.overlayMode == OverlayMode.NONE) return
        if (!Settings.canDrawOverlays(this)) return

        val wm = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        windowManager = wm
        val density = resources.displayMetrics.density
        val container = FrameLayout(this)

        val tv = TextureView(this).apply {
            alpha = 0.02f
            surfaceTextureListener = object : TextureView.SurfaceTextureListener {
                override fun onSurfaceTextureAvailable(st: SurfaceTexture, width: Int, height: Int) {
                    st.setDefaultBufferSize(160, 120)
                    keepaliveSurface = Surface(st)
                }
                override fun onSurfaceTextureSizeChanged(st: SurfaceTexture, width: Int, height: Int) {}
                override fun onSurfaceTextureDestroyed(st: SurfaceTexture): Boolean {
                    keepaliveSurface?.release()
                    keepaliveSurface = null
                    return true
                }
                override fun onSurfaceTextureUpdated(st: SurfaceTexture) {}
            }
        }
        keepaliveTexture = tv
        container.addView(tv, FrameLayout.LayoutParams(1, 1))

        val pill = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            val padH = if (config.overlayMode == OverlayMode.MINI_HUD) (8 * density).toInt() else (4 * density).toInt()
            val padV = (4 * density).toInt()
            setPadding(padH, padV, padH, padV)
            background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = 20 * density
                setColor(Color.argb(145, 15, 23, 42))
            }
        }

        val dotSize = (10 * density).toInt()
        val dot = View(this).apply {
            background = GradientDrawable().apply {
                shape = GradientDrawable.OVAL
                setColor(Color.parseColor("#F59E0B"))
            }
        }
        overlayDot = dot
        pill.addView(dot, LinearLayout.LayoutParams(dotSize, dotSize))

        if (config.overlayMode == OverlayMode.MINI_HUD) {
            val label = TextView(this).apply {
                text = " VR 手追"
                textSize = 10f
                setTextColor(Color.WHITE)
            }
            overlayLabel = label
            pill.addView(label)
        }
        container.addView(pill)

        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = (12 * density).toInt()
            y = (12 * density).toInt()
        }

        var startX = 0
        var startY = 0
        var touchX = 0f
        var touchY = 0f
        var lastTapMs = 0L
        container.setOnTouchListener { _, ev ->
            when (ev.action) {
                MotionEvent.ACTION_DOWN -> {
                    startX = params.x; startY = params.y; touchX = ev.rawX; touchY = ev.rawY; true
                }
                MotionEvent.ACTION_MOVE -> {
                    params.x = startX + (ev.rawX - touchX).toInt()
                    params.y = startY + (ev.rawY - touchY).toInt()
                    try { wm.updateViewLayout(container, params) } catch (_: Exception) {}
                    true
                }
                MotionEvent.ACTION_UP -> {
                    if (hypot((ev.rawX - touchX).toDouble(), (ev.rawY - touchY).toDouble()) < 12 * density) {
                        val now = SystemClock.uptimeMillis()
                        if (now - lastTapMs < 350L) {
                            startActivity(Intent(this, DualCamMediaPipeActivity::class.java).apply {
                                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                            })
                        }
                        lastTapMs = now
                    }
                    true
                }
                else -> false
            }
        }

        try {
            wm.addView(container, params)
            overlayRoot = container
        } catch (e: Exception) {
            Log.w(TAG, "Overlay error: ${e.message}")
        }
    }

    private fun refreshOverlayVisuals() {
        mainHandler.post {
            val dotBg = overlayDot?.background as? GradientDrawable
            val now = SystemClock.uptimeMillis()
            val isOffload = config.computeMode == ComputeMode.PC_OFFLOAD
            val colorHex = when {
                now < flashUntilMs && !flashColorOverride.isNullOrBlank() -> flashColorOverride!!
                latestStatus.lastError != null -> "#EF4444"
                !isPcConnected() -> "#F59E0B"
                isOffload && currentFps > 0 -> "#38BDF8"
                currentHands > 0 || currentPoseDetected -> "#10B981"
                else -> "#14B8A6"
            }
            try {
                dotBg?.setColor(Color.parseColor(colorHex))
            } catch (_: Exception) {}
            overlayLabel?.text = when {
                !isPcConnected() -> " 等電腦連入"
                isOffload -> " 電腦算 ${currentFps}fps"
                config.mountMode == MountMode.DESK -> " 桌面 ${currentFps}fps"
                else -> " 手追 ${currentFps}fps·${currentHands}手"
            }
        }
    }

    private fun removeFloatingOverlay() {
        overlayRoot?.let { try { windowManager?.removeView(it) } catch (_: Exception) {} }
        overlayRoot = null; overlayDot = null; overlayLabel = null
        keepaliveTexture = null
        keepaliveSurface?.release(); keepaliveSurface = null
    }

    // -------------------- Notification & Cleanup --------------------

    private fun ensureNotificationChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val ch = NotificationChannel(CHANNEL_ID, "MediaPipe VR 節點追蹤", NotificationManager.IMPORTANCE_LOW).apply {
            setSound(null, null)
            enableVibration(false)
        }
        nm.createNotificationChannel(ch)
    }

    private fun buildNotification(text: String): Notification {
        val openPi = PendingIntent.getActivity(
            this, 0, Intent(this, DualCamMediaPipeActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val stopPi = PendingIntent.getService(
            this, 1, Intent(this, HeadsetTrackerService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setContentTitle("MediaPipe VR v${BuildConfig.VERSION_NAME} [${config.nodeId}]")
            .setContentText(text)
            .setOngoing(true)
            .setContentIntent(openPi)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "停止追蹤", stopPi)
            .build()
    }

    private fun updateNotification(text: String) {
        (getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager).notify(NOTIF_ID, buildNotification(text))
    }

    private fun closeLandmarkers() {
        try { handLandmarkerUw?.close() } catch (_: Exception) {}
        try { handLandmarkerMain?.close() } catch (_: Exception) {}
        try { poseLandmarkerUw?.close() } catch (_: Exception) {}
        handLandmarkerUw = null; handLandmarkerMain = null; poseLandmarkerUw = null
    }

    private fun teardownCameraAndModels() {
        try { captureSession?.close() } catch (_: Exception) {}
        try { cameraDevice?.close() } catch (_: Exception) {}
        try { uwReader?.close() } catch (_: Exception) {}
        try { mainReader?.close() } catch (_: Exception) {}
        captureSession = null; cameraDevice = null; uwReader = null; mainReader = null
        closeLandmarkers()
        cameraThread?.quitSafely()
        cameraThread = null; cameraHandler = null
        uwBusy.set(false); mainBusy.set(false)
    }

    override fun onDestroy() {
        isStopping = true
        try { ctrlUdpSocket?.close() } catch (_: Exception) {}
        ctrlUdpSocket = null
        try { serverSocket?.close() } catch (_: Exception) {}
        serverSocket = null
        synchronized(connLock) { closeActiveSocketLocked() }
        teardownCameraAndModels()
        removeFloatingOverlay()
        try { tts?.stop(); tts?.shutdown() } catch (_: Exception) {}
        tts = null; ttsReady = false
        try { toneGen?.release() } catch (_: Exception) {}
        toneGen = null
        try { if (wakeLock?.isHeld == true) wakeLock?.release() } catch (_: Exception) {}
        wakeLock = null
        netExecutor.shutdownNow()
        ctrlExecutor.shutdownNow()
        updateStatus {
            copy(
                running = false,
                pcConnected = false,
                connectedPcIp = null,
                activeModeDesc = "已停止",
                connectionDesc = "未連線",
                fps = 0,
                detectedHands = 0,
                poseDetected = false,
            )
        }
        super.onDestroy()
    }

    companion object {
        private const val TAG = "MPVRHeadsetSvc"
        private const val CHANNEL_ID = "mpvr_tracker_ch"
        private const val NOTIF_ID = 4201
        const val CTRL_UDP_PORT = 8769
        private const val MPV2_HEADER_SIZE = 12
        private const val MSG_HELLO_JSON = 1
        private const val MSG_LANDMARKS_JSON = 2
        private const val MSG_VIDEO_JPEG = 3
        private const val MSG_CONTROL_JSON = 4
        private const val MSG_PONG_JSON = 5

        const val ACTION_START = "com.mediapipevr.dualcam.START"
        const val ACTION_STOP = "com.mediapipevr.dualcam.STOP"
        const val ACTION_TEST_FEEDBACK = "com.mediapipevr.dualcam.TEST_FEEDBACK"

        @Volatile
        var latestStatus: TrackerStatus = TrackerStatus()
            private set

        @Volatile
        var onStatusChanged: ((TrackerStatus) -> Unit)? = null

        private fun updateStatus(transform: TrackerStatus.() -> TrackerStatus) {
            val next = latestStatus.transform()
            latestStatus = next
            onStatusChanged?.invoke(next)
        }

        fun getLocalLanIps(): List<String> {
            val out = mutableListOf<String>()
            try {
                val ifaces = NetworkInterface.getNetworkInterfaces() ?: return out
                for (ni in ifaces) {
                    if (!ni.isUp || ni.isLoopback) continue
                    val n = ni.name.lowercase(Locale.US)
                    if (n.startsWith("rmnet") || n.startsWith("ccmni") || n.startsWith("pdp") || n.startsWith("tun") || n.startsWith("dummy")) continue
                    for (ia in ni.interfaceAddresses) {
                        val addr = ia.address
                        if (addr is Inet4Address && !addr.isLoopbackAddress) {
                            val ip = addr.hostAddress ?: continue
                            if (ip.startsWith("192.168.") || ip.startsWith("10.") || ip.startsWith("172.")) {
                                out.add("$ip (${ni.name})")
                            }
                        }
                    }
                }
            } catch (_: Exception) {
            }
            return out
        }

        fun getDirectedBroadcasts(): List<InetAddress> {
            val targets = linkedSetOf<InetAddress>()
            try {
                val ifaces = NetworkInterface.getNetworkInterfaces() ?: return targets.toList()
                for (ni in ifaces) {
                    if (!ni.isUp || ni.isLoopback) continue
                    val n = ni.name.lowercase(Locale.US)
                    if (n.startsWith("rmnet") || n.startsWith("ccmni") || n.startsWith("pdp") || n.startsWith("tun")) continue
                    for (ia in ni.interfaceAddresses) {
                        val addr = ia.address
                        val bcast = ia.broadcast
                        if (addr is Inet4Address && !addr.isLoopbackAddress && bcast != null) {
                            targets.add(bcast)
                        }
                    }
                }
            } catch (_: Exception) {
            }
            try {
                targets.add(InetAddress.getByName("255.255.255.255"))
            } catch (_: Exception) {
            }
            return targets.toList()
        }
    }
}
