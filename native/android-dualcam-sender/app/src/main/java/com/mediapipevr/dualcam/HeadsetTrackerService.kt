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
import android.graphics.SurfaceTexture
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
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.atan
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Background Camera2 + MediaPipe Hand/Pose Tracker designed to keep running while Trinus VR
 * occupies the foreground on the phone (phone-as-VR-headset).
 *
 * Uses two layered Android mechanisms so OEM ROMs do not suspend camera capture:
 *  1. Foreground Service with `foregroundServiceType="camera"` + PARTIAL_WAKE_LOCK.
 *  2. Optional tiny draggable `TYPE_APPLICATION_OVERLAY` floating dot with an unobtrusive 1x1
 *     TextureView surface so the process stays at visible/overlay priority over Trinus VR.
 */
class HeadsetTrackerService : Service() {

    private var config: TrackerConfig = TrackerConfig()
    private val mainHandler = Handler(Looper.getMainLooper())

    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null
    private val udpExecutor = Executors.newSingleThreadExecutor()
    private var udpSocket: DatagramSocket? = null
    private var cachedTargetAddr: InetAddress? = null
    private var wakeLock: PowerManager.WakeLock? = null

    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var uwReader: ImageReader? = null
    private var mainReader: ImageReader? = null

    // Per-stream reusable RGB conversion buffers (no per-frame GC churn)
    private var uwPixels: IntArray? = null
    private var uwBitmap: Bitmap? = null
    private var mainPixels: IntArray? = null
    private var mainBitmap: Bitmap? = null

    private val uwBusy = AtomicBoolean(false)
    private val mainBusy = AtomicBoolean(false)
    private val uwLastTs = AtomicLong(0L)
    private val mainLastTs = AtomicLong(0L)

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

    // FPS & telemetry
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

        // Must enter foreground immediately (Android 14+ enforces camera FGS on start)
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
        startTrackingPipeline()

        return START_NOT_STICKY
    }

    private fun acquireWakeLock() {
        if (wakeLock?.isHeld == true) return
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "MediaPipeVR:HeadsetTracker")
            .apply { acquire(6 * 60 * 60 * 1000L) }
    }

    private fun startTrackingPipeline() {
        teardownCameraAndModels()

        cameraThread = HandlerThread("MPVR-Camera").apply { start() }
        cameraHandler = Handler(cameraThread!!.looper)
        udpSocket = DatagramSocket()
        udpExecutor.execute {
            cachedTargetAddr = try {
                InetAddress.getByName(config.pcIp.trim())
            } catch (_: Exception) {
                null
            }
        }

        updateStatus {
            copy(
                running = true,
                activeModeDesc = "載入 MediaPipe 模型...",
                lastError = null,
            )
        }

        cameraHandler?.post {
            try {
                initLandmarkers()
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
        val uwPhysicalId: String?, // non-null => simultaneous dual physical streams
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
        // 1. Try logical multi-camera with >= 2 rear physical sensors (UW + Main)
        if (allowDual) {
            for (camId in manager.cameraIdList) {
                val chars = manager.getCameraCharacteristics(camId)
                if (chars.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_BACK) {
                    continue
                }
                val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: intArrayOf()
                val isLogical = caps.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA)
                if (!isLogical) continue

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
                        description = String.format(
                            Locale.US,
                            "雙後鏡同開 (UW %.0f° + Main %.0f°)",
                            uwFov,
                            mainFov
                        ),
                    )
                }
            }
        }

        // 2. Single rear camera (either user selected single or device lacks dual logical streams)
        data class BackCam(val id: String, val focal: Float, val fov: Double, val orient: Int)
        val backCams = manager.cameraIdList.mapNotNull { id ->
            try {
                val c = manager.getCameraCharacteristics(id)
                if (c.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_BACK) {
                    return@mapNotNull null
                }
                val f = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 4.0f
                val fov = computeDiagFov(c, 85.0)
                val orient = c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
                BackCam(id, f, fov, orient)
            } catch (_: Exception) {
                null
            }
        }.sortedBy { it.focal }

        if (backCams.isEmpty()) {
            throw IllegalStateException("找不到任何後置鏡頭")
        }

        val preferMain = config.cameraMode == CameraMode.SINGLE_MAIN
        val chosen = if (preferMain) {
            // Main wide is typically ~24-28mm eq (second widest if UW exists, otherwise first)
            backCams.getOrElse(1) { backCams.first() }
        } else {
            // Widest available rear lens (best hand-tracking FOV on headset)
            backCams.first()
        }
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
            description = String.format(
                Locale.US,
                "%s (%s %.0f°)",
                fallbackTag,
                if (isMain) "主鏡" else "超廣角",
                chosen.fov
            ),
        )
    }

    private fun pickYuvSize(manager: CameraManager, camId: String): Size {
        val map = manager.getCameraCharacteristics(camId)
            .get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        val sizes = map?.getOutputSizes(ImageFormat.YUV_420_888) ?: return Size(640, 480)
        // MediaPipe hand detector runs internally at 192/224px; 640x360..640x480 is fast & cool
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

        updateStatus { copy(running = true, activeModeDesc = plan.description, lastError = null) }
        updateNotification("${plan.description} | 目標 ${config.pcIp}:${config.pcUdpPort}")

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
                Log.e(TAG, "CameraDevice error=$error (isDual=$isDual)")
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
            // Attach tiny 1x1 overlay preview surface on single-camera mode (PRIV+YUV guaranteed on all devices)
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
                    Log.w(TAG, "Camera session configure failed (isDual=$isDual)")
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

        try {
            val detector = if (isMain) (handLandmarkerMain ?: handLandmarkerUw) else handLandmarkerUw
            if (detector == null) {
                busyFlag.set(false)
                return
            }

            val bitmap = yuvToReusableRgbBitmap(img, isMain)
            val mpImg = BitmapImageBuilder(bitmap).build()

            val rot = currentRotationDegrees(if (isMain) mainSensorOrientation else uwSensorOrientation)
            val procOpts = ImageProcessingOptions.builder()
                .setRotationDegrees(rot)
                .build()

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

                // Integer BT.601 YUV -> RGB
                val r = (y + ((359 * v) shr 8)).coerceIn(0, 255)
                val g = (y - ((88 * u + 183 * v) shr 8)).coerceIn(0, 255)
                val b = (y + ((454 * u) shr 8)).coerceIn(0, 255)
                pixels[outIdx++] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }

        bmp.setPixels(pixels, 0, w, 0, 0, w, h)
        return bmp
    }

    private fun onPoseResult(result: PoseLandmarkerResult) {
        if (result.landmarks().isEmpty()) {
            latestPose2D = null
            return
        }
        val arr = JSONArray()
        for (lm in result.landmarks()[0]) {
            arr.put(
                JSONArray().apply {
                    put(r4(lm.x()))
                    put(r4(lm.y()))
                    put(r4(lm.z()))
                    put(r4(lm.visibility().orElse(0.9f)))
                }
            )
        }
        latestPose2D = arr
    }

    private fun onHandResult(result: HandLandmarkerResult, isMain: Boolean) {
        frameCountWindow++
        val now = SystemClock.uptimeMillis()
        if (now - fpsWindowStart >= 1000L) {
            currentFps = ((frameCountWindow * 1000L) / max(1L, now - fpsWindowStart)).toInt()
            frameCountWindow = 0
            fpsWindowStart = now
            refreshOverlayVisuals()
        }

        val handCount = result.landmarks().size
        currentHands = handCount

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
            // Unmirrored rear camera (SO(3) proper rotation) has opposite handedness from MediaPipe's selfie assumption
            var isLeft = rawCat.equals("Right", ignoreCase = true)
            if (config.swapHandedness) isLeft = !isLeft

            val arr2d = JSONArray()
            for (lm in result.landmarks()[i]) {
                arr2d.put(
                    JSONArray().apply {
                        put(r4(lm.x()))
                        put(r4(lm.y()))
                        put(r4(lm.z()))
                    }
                )
            }
            payload.put(if (isLeft) "leftHand2D" else "rightHand2D", arr2d)

            if (i < worldList.size && worldList[i].size == 21) {
                val arr3d = JSONArray()
                for (wlm in worldList[i]) {
                    arr3d.put(
                        JSONArray().apply {
                            put(r4(wlm.x()))
                            put(r4(wlm.y()))
                            put(r4(wlm.z()))
                        }
                    )
                }
                payload.put(if (isLeft) "leftHandWorld3D" else "rightHandWorld3D", arr3d)
            }
        }

        val bytes = payload.toString().toByteArray(Charsets.UTF_8)
        udpExecutor.execute {
            try {
                val addr = cachedTargetAddr ?: InetAddress.getByName(config.pcIp.trim()).also {
                    cachedTargetAddr = it
                }
                val pkt = DatagramPacket(bytes, bytes.size, addr, config.pcUdpPort)
                udpSocket?.send(pkt)
                val total = packetCounter.incrementAndGet()
                if (total % 15L == 0L) {
                    updateStatus {
                        copy(fps = currentFps, detectedHands = handCount, packetsSent = total)
                    }
                }
            } catch (e: Exception) {
                if (packetCounter.get() == 0L) {
                    updateStatus { copy(lastError = "UDP 傳送失敗: ${e.message}") }
                }
            }
        }
    }

    private fun r4(v: Float): Double = kotlin.math.round(v.toDouble() * 10000.0) / 10000.0
    private fun r2(v: Double): Double = kotlin.math.round(v * 100.0) / 100.0

    // -------------------- Floating Overlay (Anti-Background-Kill) --------------------

    @SuppressLint("ClickableViewAccessibility")
    private fun attachFloatingOverlayIfAllowed() {
        removeFloatingOverlay()
        if (config.overlayMode == OverlayMode.NONE) return
        if (!Settings.canDrawOverlays(this)) return

        val wm = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        windowManager = wm

        val density = resources.displayMetrics.density
        val container = FrameLayout(this)

        // 1x1 nearly-invisible TextureView keeps OEM camera power-managers thinking camera is active on screen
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

        // Draggable floating dot; double-tap re-opens the control Activity
        var startX = 0
        var startY = 0
        var touchX = 0f
        var touchY = 0f
        var lastTapMs = 0L
        container.setOnTouchListener { _, ev ->
            when (ev.action) {
                MotionEvent.ACTION_DOWN -> {
                    startX = params.x
                    startY = params.y
                    touchX = ev.rawX
                    touchY = ev.rawY
                    true
                }

                MotionEvent.ACTION_MOVE -> {
                    params.x = startX + (ev.rawX - touchX).toInt()
                    params.y = startY + (ev.rawY - touchY).toInt()
                    try {
                        wm.updateViewLayout(container, params)
                    } catch (_: Exception) {
                    }
                    true
                }

                MotionEvent.ACTION_UP -> {
                    val moved = hypot((ev.rawX - touchX).toDouble(), (ev.rawY - touchY).toDouble())
                    if (moved < 12 * density) {
                        val now = SystemClock.uptimeMillis()
                        if (now - lastTapMs < 350L) {
                            val i = Intent(this, DualCamMediaPipeActivity::class.java).apply {
                                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                            }
                            startActivity(i)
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
            Log.w(TAG, "Unable to add floating overlay: ${e.message}")
        }
    }

    private fun refreshOverlayVisuals() {
        mainHandler.post {
            val dotBg = overlayDot?.background as? GradientDrawable
            val colorHex = when {
                latestStatus.lastError != null -> "#EF4444"
                currentHands > 0 -> "#10B981"
                else -> "#F59E0B"
            }
            dotBg?.setColor(Color.parseColor(colorHex))
            overlayLabel?.text = " ${currentFps}fps · ${currentHands}手"
        }
    }

    private fun removeFloatingOverlay() {
        overlayRoot?.let { v ->
            try {
                windowManager?.removeView(v)
            } catch (_: Exception) {
            }
        }
        overlayRoot = null
        overlayDot = null
        overlayLabel = null
        keepaliveTexture = null
        keepaliveSurface?.release()
        keepaliveSurface = null
    }

    // -------------------- Notification --------------------

    private fun ensureNotificationChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val ch = NotificationChannel(
            CHANNEL_ID,
            "MediaPipe VR 背景手部追蹤",
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = "維持 Trinus VR 前台運作時的後置鏡頭手部追蹤"
            setSound(null, null)
            enableVibration(false)
        }
        nm.createNotificationChannel(ch)
    }

    private fun buildNotification(text: String): Notification {
        val openPi = PendingIntent.getActivity(
            this,
            0,
            Intent(this, DualCamMediaPipeActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val stopPi = PendingIntent.getService(
            this,
            1,
            Intent(this, HeadsetTrackerService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setContentTitle("MediaPipe VR 頭顯手追運行中")
            .setContentText(text)
            .setOngoing(true)
            .setContentIntent(openPi)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "停止追蹤", stopPi)
            .build()
    }

    private fun updateNotification(text: String) {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.notify(NOTIF_ID, buildNotification(text))
    }

    // -------------------- Cleanup --------------------

    private fun closeLandmarkers() {
        try { handLandmarkerUw?.close() } catch (_: Exception) {}
        try { handLandmarkerMain?.close() } catch (_: Exception) {}
        try { poseLandmarkerUw?.close() } catch (_: Exception) {}
        handLandmarkerUw = null
        handLandmarkerMain = null
        poseLandmarkerUw = null
    }

    private fun teardownCameraAndModels() {
        try { captureSession?.close() } catch (_: Exception) {}
        try { cameraDevice?.close() } catch (_: Exception) {}
        try { uwReader?.close() } catch (_: Exception) {}
        try { mainReader?.close() } catch (_: Exception) {}
        captureSession = null
        cameraDevice = null
        uwReader = null
        mainReader = null
        closeLandmarkers()
        try { udpSocket?.close() } catch (_: Exception) {}
        udpSocket = null
        cameraThread?.quitSafely()
        cameraThread = null
        cameraHandler = null
        uwBusy.set(false)
        mainBusy.set(false)
    }

    override fun onDestroy() {
        isStopping = true
        teardownCameraAndModels()
        removeFloatingOverlay()
        try {
            if (wakeLock?.isHeld == true) wakeLock?.release()
        } catch (_: Exception) {}
        wakeLock = null
        udpExecutor.shutdownNow()
        updateStatus { copy(running = false, activeModeDesc = "已停止", fps = 0, detectedHands = 0) }
        super.onDestroy()
    }

    companion object {
        private const val TAG = "MPVRHeadsetSvc"
        private const val CHANNEL_ID = "mpvr_tracker_ch"
        private const val NOTIF_ID = 4201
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
