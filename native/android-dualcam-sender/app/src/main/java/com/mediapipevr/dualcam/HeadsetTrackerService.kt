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
import android.media.Image
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.provider.Settings
import android.util.Log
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
import java.io.ByteArrayOutputStream
import java.io.OutputStream
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.Socket
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.atan
import kotlin.math.hypot
import kotlin.math.max

/**
 * Dual-mode background Camera2 tracker designed to run cleanly behind Trinus VR:
 *   - ComputeMode.PC_OFFLOAD : encodes camera frames to fast JPEG (`MPVF` header + JPEG) and
 *                              streams over TCP :8768 to MediaPipeVRStudio.exe (keeps phone cool).
 *   - ComputeMode.PHONE_EDGE : runs MediaPipe Hand/Pose Landmarker on-device and sends compact
 *                              2D+3D landmarks over UDP :8767.
 *   - Listens on UDP :8769 for live remote mode switch commands from the Windows Desktop App.
 */
class HeadsetTrackerService : Service() {

    private var config: TrackerConfig = TrackerConfig()
    private val mainHandler = Handler(Looper.getMainLooper())

    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null
    private val netExecutor = Executors.newSingleThreadExecutor()
    private val ctrlExecutor = Executors.newSingleThreadExecutor()
    private var udpSocket: DatagramSocket? = null
    private var ctrlSocket: DatagramSocket? = null
    private var cachedTargetAddr: InetAddress? = null
    private var tcpSocket: Socket? = null
    private var tcpOut: OutputStream? = null
    private var lastTcpRetryMs: Long = 0L

    private var wakeLock: PowerManager.WakeLock? = null

    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var uwReader: ImageReader? = null
    private var mainReader: ImageReader? = null

    // Reusable per-stream buffers (avoid per-frame allocations)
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
    private var uwFovDiagDeg = 118.0
    private var mainFovDiagDeg = 78.0

    private var handLandmarkerUw: HandLandmarker? = null
    private var handLandmarkerMain: HandLandmarker? = null
    private var poseLandmarkerUw: PoseLandmarker? = null

    @Volatile
    private var latestPose2D: JSONArray? = null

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
    private var isStopping = false
    private var activeSingleFallback = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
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
        attachFloatingOverlayIfAllowed()
        startRemoteControlListener()
        startTrackingPipeline()

        return START_NOT_STICKY
    }

    private fun acquireWakeLock() {
        if (wakeLock?.isHeld == true) return
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "MediaPipeVR:HeadsetTracker")
            .apply { acquire(6 * 60 * 60 * 1000L) }
    }

    /** Listens on UDP :8769 so Windows Desktop App can flip PC_OFFLOAD <-> PHONE_EDGE live. */
    private fun startRemoteControlListener() {
        if (ctrlSocket != null) return
        ctrlExecutor.execute {
            try {
                val sock = DatagramSocket(CTRL_UDP_PORT)
                sock.soTimeout = 1000
                ctrlSocket = sock
                val buf = ByteArray(128)
                while (!isStopping) {
                    try {
                        val pkt = DatagramPacket(buf, buf.size)
                        sock.receive(pkt)
                        val msg = String(pkt.data, 0, pkt.length, Charsets.UTF_8).trim()
                        if (msg.startsWith("SET_MODE:")) {
                            val wanted = ComputeMode.fromWireOrName(msg.removePrefix("SET_MODE:"))
                            if (wanted != config.computeMode) {
                                config = config.copy(computeMode = wanted)
                                config.save(this)
                                mainHandler.post {
                                    if (!isStopping) startTrackingPipeline()
                                }
                            }
                        }
                    } catch (_: Exception) {
                    }
                }
            } catch (e: Exception) {
                Log.w(TAG, "Control UDP listener bind failed: ${e.message}")
            }
        }
    }

    private fun startTrackingPipeline() {
        teardownCameraAndModels()

        cameraThread = HandlerThread("MPVR-Camera").apply { start() }
        cameraHandler = Handler(cameraThread!!.looper)
        udpSocket = DatagramSocket()
        cachedTargetAddr = null
        netExecutor.execute {
            closeTcpLocked()
            cachedTargetAddr = try {
                InetAddress.getByName(config.pcIp.trim())
            } catch (_: Exception) {
                null
            }
        }

        val modeShort = if (config.computeMode == ComputeMode.PC_OFFLOAD) "電腦算 (傳影像)" else "手機算 (傳座標)"
        updateStatus {
            copy(
                running = true,
                computeModeLabel = modeShort,
                activeModeDesc = if (config.computeMode == ComputeMode.PC_OFFLOAD) "啟動影像串流..." else "載入 MediaPipe 模型...",
                delegateName = if (config.computeMode == ComputeMode.PC_OFFLOAD) "PC 端算" else "-",
                lastError = null,
            )
        }

        cameraHandler?.post {
            try {
                if (config.computeMode == ComputeMode.PHONE_EDGE) {
                    initLandmarkers()
                }
                openCameras(allowDual = config.cameraMode == CameraMode.AUTO_DUAL)
            } catch (e: Throwable) {
                Log.e(TAG, "Pipeline init failed", e)
                updateStatus {
                    copy(running = false, lastError = "啟動失敗: ${e.message}")
                }
                mainHandler.post { stopSelf() }
            }
        }
    }

    private fun initLandmarkers() {
        val tryDelegates = if (config.useGpu) listOf(Delegate.GPU, Delegate.CPU) else listOf(Delegate.CPU)
        var lastErr: Throwable? = null

        for (delegate in tryDelegates) {
            try {
                handLandmarkerUw = buildHandLandmarker(delegate, isMain = false)
                if (config.cameraMode == CameraMode.AUTO_DUAL) {
                    handLandmarkerMain = buildHandLandmarker(delegate, isMain = true)
                }
                if (config.mountMode == MountMode.DESK) {
                    poseLandmarkerUw = buildPoseLandmarker(delegate)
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
            .setMinPoseDetectionConfidence(0.5f)
            .setMinPosePresenceConfidence(0.5f)
            .setMinTrackingConfidence(0.5f)
            .setResultListener { result, _ -> onPoseResult(result) }
            .setErrorListener { e -> Log.w(TAG, "PoseLandmarker error: ${e.message}") }
            .build()
        return PoseLandmarker.createFromOptions(this, opts)
    }

    private data class RearCameraPlan(
        val openCameraId: String,
        val uwPhysicalId: String?,
        val mainPhysicalId: String?,
        val singleRoleIsMain: Boolean,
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
                    val uwFov = computeDiagFov(uwC, 118.0)
                    val mainFov = computeDiagFov(mainC, 78.0)
                    return RearCameraPlan(
                        openCameraId = camId,
                        uwPhysicalId = uwId,
                        mainPhysicalId = mainId,
                        singleRoleIsMain = false,
                        uwOrientation = uwC.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90,
                        mainOrientation = mainC.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90,
                        uwFovDiag = uwFov,
                        mainFovDiag = mainFov,
                        description = String.format(Locale.US, "雙後鏡同開 (UW %.0f° + Main %.0f°)", uwFov, mainFov),
                    )
                }
            }
        }

        data class BackCam(val id: String, val focal: Float, val fov: Double, val orient: Int)
        val backCams = manager.cameraIdList.mapNotNull { id ->
            try {
                val c = manager.getCameraCharacteristics(id)
                if (c.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_BACK) return@mapNotNull null
                val f = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 4.0f
                val fov = computeDiagFov(c, 85.0)
                val orient = c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
                BackCam(id, f, fov, orient)
            } catch (_: Exception) {
                null
            }
        }.sortedBy { it.focal }

        if (backCams.isEmpty()) throw IllegalStateException("找不到任何後置鏡頭")

        val preferMain = config.cameraMode == CameraMode.SINGLE_MAIN
        val chosen = if (preferMain) backCams.getOrElse(1) { backCams.first() } else backCams.first()
        val isMain = preferMain || (chosen.fov < 95.0 && backCams.size == 1)
        val fallbackTag = if (activeSingleFallback) "自動降級單鏡" else "單後鏡"
        return RearCameraPlan(
            openCameraId = chosen.id,
            uwPhysicalId = null,
            mainPhysicalId = null,
            singleRoleIsMain = isMain,
            uwOrientation = chosen.orient,
            mainOrientation = chosen.orient,
            uwFovDiag = chosen.fov,
            mainFovDiag = chosen.fov,
            description = String.format(Locale.US, "%s (%s %.0f°)", fallbackTag, if (isMain) "主鏡" else "超廣角", chosen.fov),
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

    @SuppressLint("MissingPermission")
    private fun openCameras(allowDual: Boolean) {
        if (isStopping) return
        val manager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val plan = chooseCameraPlan(manager, allowDual)

        uwSensorOrientation = plan.uwOrientation
        mainSensorOrientation = plan.mainOrientation
        uwFovDiagDeg = plan.uwFovDiag
        mainFovDiagDeg = plan.mainFovDiag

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

        val portHint = if (config.computeMode == ComputeMode.PC_OFFLOAD) "TCP ${config.pcVideoPort}" else "UDP ${config.pcUdpPort}"
        updateStatus { copy(running = true, activeModeDesc = plan.description, lastError = null) }
        updateNotification("${plan.description} | ${config.pcIp} ($portHint)")

        manager.openCamera(plan.openCameraId, object : CameraDevice.StateCallback() {
            override fun onOpened(device: CameraDevice) {
                if (isStopping) {
                    device.close()
                    return
                }
                cameraDevice = device
                createSession(device, plan)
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

    private fun createSession(device: CameraDevice, plan: RearCameraPlan) {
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
                        val req = device.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                            targets.forEach { addTarget(it) }
                            set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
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
                        updateStatus { copy(lastError = "此手機不支援雙後鏡同開，已自動降級為單後鏡") }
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
            // Mode B: fast YUV -> NV21 -> JPEG -> TCP :8768 to PC (zero MediaPipe load on phone!)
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
                img.close()

                netExecutor.execute {
                    try {
                        val baos = ByteArrayOutputStream(24576)
                        YuvImage(nv21, ImageFormat.NV21, w, h, null)
                            .compressToJpeg(Rect(0, 0, w, h), config.jpegQuality.coerceIn(35, 90), baos)
                        val jpeg = baos.toByteArray()
                        sendTcpVideoFrame(roleByte, mountByte, rotCode, flagsByte, fov, jpeg)
                        recordFrameTick(hands = -1)
                    } catch (e: Exception) {
                        closeTcpLocked()
                        updateStatus { copy(lastError = "連線電腦影像埠 ${config.pcIp}:${config.pcVideoPort} 中...") }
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

        // Mode A: On-device MediaPipe inference -> compact UDP landmarks :8767
        try {
            val detector = if (isMain) (handLandmarkerMain ?: handLandmarkerUw) else handLandmarkerUw
            if (detector == null) {
                busyFlag.set(false)
                return
            }
            val bitmap = yuvToReusableRgbBitmap(img, isMain)
            val mpImg = BitmapImageBuilder(bitmap).build()
            val rot = currentRotationDegrees(if (isMain) mainSensorOrientation else uwSensorOrientation)
            val procOpts = ImageProcessingOptions.builder().setRotationDegrees(rot).build()

            val tsAtom = if (isMain) mainLastTs else uwLastTs
            val now = SystemClock.uptimeMillis()
            val ts = tsAtom.updateAndGet { prev -> if (now > prev) now else prev + 1L }

            detector.detectAsync(mpImg, procOpts, ts)
            if (!isMain && config.mountMode == MountMode.DESK) {
                poseLandmarkerUw?.detectAsync(mpImg, procOpts, ts)
            }
        } catch (e: Exception) {
            Log.w(TAG, "Frame dispatch error", e)
            busyFlag.set(false)
        } finally {
            img.close()
        }
    }

    private fun ensureTcpLocked(): OutputStream? {
        tcpOut?.let { return it }
        val now = SystemClock.uptimeMillis()
        if (now - lastTcpRetryMs < 1200L) return null
        lastTcpRetryMs = now
        val sock = Socket()
        sock.tcpNoDelay = true
        sock.connect(InetSocketAddress(config.pcIp.trim(), config.pcVideoPort), 1500)
        tcpSocket = sock
        tcpOut = sock.getOutputStream()
        updateStatus { copy(lastError = null) }
        return tcpOut
    }

    private fun closeTcpLocked() {
        try { tcpOut?.close() } catch (_: Exception) {}
        try { tcpSocket?.close() } catch (_: Exception) {}
        tcpOut = null
        tcpSocket = null
    }

    private fun sendTcpVideoFrame(
        roleByte: Byte,
        mountByte: Byte,
        rotCode: Byte,
        flagsByte: Byte,
        fovDiag: Float,
        jpeg: ByteArray,
    ) {
        val out = ensureTcpLocked() ?: return
        val hdr = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN).apply {
            put('M'.code.toByte())
            put('P'.code.toByte())
            put('V'.code.toByte())
            put('F'.code.toByte())
            put(roleByte)
            put(mountByte)
            put(rotCode)
            put(flagsByte)
            putFloat(fovDiag)
            putInt(videoSeq.incrementAndGet().toInt())
            putInt(jpeg.size)
        }.array()
        out.write(hdr)
        out.write(jpeg)
        out.flush()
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

    private fun recordFrameTick(hands: Int) {
        if (hands >= 0) currentHands = hands
        frameCountWindow++
        val now = SystemClock.uptimeMillis()
        if (now - fpsWindowStart >= 1000L) {
            currentFps = ((frameCountWindow * 1000L) / max(1L, now - fpsWindowStart)).toInt()
            frameCountWindow = 0
            fpsWindowStart = now
            refreshOverlayVisuals()
        }
        val total = packetCounter.incrementAndGet()
        if (total % 15L == 0L) {
            updateStatus { copy(fps = currentFps, detectedHands = max(0, currentHands), packetsSent = total) }
        }
    }

    private fun onPoseResult(result: PoseLandmarkerResult) {
        if (result.landmarks().isEmpty()) {
            latestPose2D = null
            return
        }
        val arr = JSONArray()
        for (lm in result.landmarks()[0]) {
            arr.put(JSONArray().apply {
                put(r4(if (config.flipHorizontal) 1.0f - lm.x() else lm.x()))
                put(r4(lm.y()))
                put(r4(lm.z()))
                put(r4(lm.visibility().orElse(0.9f)))
            })
        }
        latestPose2D = arr
    }

    private fun onHandResult(result: HandLandmarkerResult, isMain: Boolean) {
        val handCount = result.landmarks().size
        val payload = JSONObject().apply {
            put("role", if (isMain) "phone_main" else "phone_ultrawide")
            put("mount", config.mountMode.wireValue)
            put("fovDiagDeg", r2(if (isMain) mainFovDiagDeg else uwFovDiagDeg))
            put("fps", max(1, currentFps))
        }
        if (!isMain && config.mountMode == MountMode.DESK) {
            latestPose2D?.let { payload.put("pose2D", it) }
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
            try {
                val addr = cachedTargetAddr ?: InetAddress.getByName(config.pcIp.trim()).also { cachedTargetAddr = it }
                udpSocket?.send(DatagramPacket(bytes, bytes.size, addr, config.pcUdpPort))
                recordFrameTick(hands = handCount)
            } catch (e: Exception) {
                if (packetCounter.get() == 0L) {
                    updateStatus { copy(lastError = "UDP 傳送失敗: ${e.message}") }
                }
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
            val isOffload = config.computeMode == ComputeMode.PC_OFFLOAD
            val colorHex = when {
                latestStatus.lastError != null -> "#EF4444"
                isOffload && currentFps > 0 -> "#38BDF8"
                currentHands > 0 -> "#10B981"
                else -> "#F59E0B"
            }
            dotBg?.setColor(Color.parseColor(colorHex))
            overlayLabel?.text = if (isOffload) " 電腦算 ${currentFps}fps" else " 手機算 ${currentFps}fps·${currentHands}手"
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
        val ch = NotificationChannel(CHANNEL_ID, "MediaPipe VR 背景手部追蹤", NotificationManager.IMPORTANCE_LOW).apply {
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
            .setContentTitle("MediaPipe VR v${BuildConfig.VERSION_NAME}")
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
        try { udpSocket?.close() } catch (_: Exception) {}
        udpSocket = null
        cameraThread?.quitSafely()
        cameraThread = null; cameraHandler = null
        uwBusy.set(false); mainBusy.set(false)
    }

    override fun onDestroy() {
        isStopping = true
        try { ctrlSocket?.close() } catch (_: Exception) {}
        ctrlSocket = null
        netExecutor.execute { closeTcpLocked() }
        teardownCameraAndModels()
        removeFloatingOverlay()
        try { if (wakeLock?.isHeld == true) wakeLock?.release() } catch (_: Exception) {}
        wakeLock = null
        netExecutor.shutdownNow()
        ctrlExecutor.shutdownNow()
        updateStatus { copy(running = false, activeModeDesc = "已停止", fps = 0, detectedHands = 0) }
        super.onDestroy()
    }

    companion object {
        private const val TAG = "MPVRHeadsetSvc"
        private const val CHANNEL_ID = "mpvr_tracker_ch"
        private const val NOTIF_ID = 4201
        private const val CTRL_UDP_PORT = 8769
        const val ACTION_START = "com.mediapipevr.dualcam.START"
        const val ACTION_STOP = "com.mediapipevr.dualcam.STOP"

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
    }
}
