package com.mediapipevr.dualcam

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.hardware.camera2.*
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.Image
import android.media.ImageReader
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.core.app.ActivityCompat
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import org.json.JSONArray
import org.json.JSONObject
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.util.concurrent.Executors

/**
 * Android Camera2 Logical Multi-Camera Dual-Stream Edge Tracker
 * -------------------------------------------------------------
 * Simultaneously opens TWO physical rear cameras inside a single SessionConfiguration:
 *   1. Physical Ultra-Wide (~120° FOV) -> PoseLandmarker + HandLandmarker -> role = "phone_ultrawide"
 *   2. Physical Main Wide  (~78° FOV)  -> High-PPD Foveated HandLandmarker -> role = "phone_main"
 *
 * Streams <1.5 KB UDP packets at 60Hz to PC Local Relay (:8767) -> Google AI Studio Web App.
 */
class DualCamMediaPipeActivity : ComponentActivity() {

    private var pcHostIp: String = "192.168.1.100" // Set via UI or USB tethering gateway
    private val pcUdpPort: Int = 8767

    private lateinit var cameraThread: HandlerThread
    private lateinit var cameraHandler: Handler
    private val udpExecutor = Executors.newSingleThreadExecutor()
    private var udpSocket: DatagramSocket? = null

    private var cameraDevice: CameraDevice? = null
    private var uwReader: ImageReader? = null
    private var mainReader: ImageReader? = null

    private var poseLandmarkerUw: PoseLandmarker? = null
    private var handLandmarkerUw: HandLandmarker? = null
    private var handLandmarkerMain: HandLandmarker? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        intent?.getStringExtra("PC_IP")?.let { pcHostIp = it }

        cameraThread = HandlerThread("DualCamEdgeThread").apply { start() }
        cameraHandler = Handler(cameraThread.looper)
        udpSocket = DatagramSocket()

        initMediaPipeLandmarkers()

        if (ActivityCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            != PackageManager.PERMISSION_GRANTED
        ) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), 1001)
        } else {
            openLogicalDualRearCameras()
        }
    }

    private fun initMediaPipeLandmarkers() {
        val poseOpts = PoseLandmarker.PoseLandmarkerOptions.builder()
            .setBaseOptions(
                BaseOptions.builder()
                    .setModelAssetPath("pose_landmarker_lite.task")
                    .setDelegate(Delegate.GPU)
                    .build()
            )
            .setRunningMode(RunningMode.VIDEO)
            .setNumPoses(1)
            .build()
        poseLandmarkerUw = PoseLandmarker.createFromOptions(this, poseOpts)

        val buildHandOpts = {
            HandLandmarker.HandLandmarkerOptions.builder()
                .setBaseOptions(
                    BaseOptions.builder()
                        .setModelAssetPath("hand_landmarker.task")
                        .setDelegate(Delegate.GPU)
                        .build()
                )
                .setRunningMode(RunningMode.VIDEO)
                .setNumHands(2)
                .build()
        }
        handLandmarkerUw = HandLandmarker.createFromOptions(this, buildHandOpts())
        handLandmarkerMain = HandLandmarker.createFromOptions(this, buildHandOpts())
    }

    @SuppressLint("MissingPermission")
    private fun openLogicalDualRearCameras() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.P) {
            Log.e(TAG, "Logical Multi-Camera API requires Android 9 (API 28)+")
            return
        }

        val manager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        var logicalId: String? = null
        var uwPhysicalId: String? = null
        var mainPhysicalId: String? = null

        for (camId in manager.cameraIdList) {
            val chars = manager.getCameraCharacteristics(camId)
            val facing = chars.get(CameraCharacteristics.LENS_FACING)
            val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: intArrayOf()
            val isLogical = caps.contains(
                CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA
            )

            if (facing == CameraCharacteristics.LENS_FACING_BACK && isLogical) {
                val physIds = chars.physicalCameraIds.toList()
                if (physIds.size >= 2) {
                    // Sort physical sub-cameras by focal length: shortest = Ultra-Wide, medium = Main Wide
                    val sortedByFocal = physIds.sortedBy { pid ->
                        val pChars = manager.getCameraCharacteristics(pid)
                        pChars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
                            ?: 99f
                    }
                    logicalId = camId
                    uwPhysicalId = sortedByFocal[0]
                    mainPhysicalId = sortedByFocal[1]
                    break
                }
            }
        }

        if (logicalId == null || uwPhysicalId == null || mainPhysicalId == null) {
            Log.e(TAG, "Device does not expose rear LOGICAL_MULTI_CAMERA with >=2 physical sensors")
            return
        }

        Log.i(TAG, "Opening Logical=$logicalId => UltraWide=$uwPhysicalId + Main=$mainPhysicalId")

        uwReader = ImageReader.newInstance(1280, 720, ImageFormat.YUV_420_888, 2).apply {
            setOnImageAvailableListener({ reader ->
                reader.acquireLatestImage()?.use { img ->
                    processStreamFrame(img, isMainFoveated = false)
                }
            }, cameraHandler)
        }

        mainReader = ImageReader.newInstance(1280, 720, ImageFormat.YUV_420_888, 2).apply {
            setOnImageAvailableListener({ reader ->
                reader.acquireLatestImage()?.use { img ->
                    processStreamFrame(img, isMainFoveated = true)
                }
            }, cameraHandler)
        }

        manager.openCamera(logicalId, object : CameraDevice.StateCallback() {
            override fun onOpened(device: CameraDevice) {
                cameraDevice = device
                val uwOut = OutputConfiguration(uwReader!!.surface).apply {
                    setPhysicalCameraId(uwPhysicalId)
                }
                val mainOut = OutputConfiguration(mainReader!!.surface).apply {
                    setPhysicalCameraId(mainPhysicalId)
                }

                val sessionCfg = SessionConfiguration(
                    SessionConfiguration.SESSION_REGULAR,
                    listOf(uwOut, mainOut),
                    Executors.newSingleThreadExecutor(),
                    object : CameraCaptureSession.StateCallback() {
                        override fun onConfigured(session: CameraCaptureSession) {
                            val req = device.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                                addTarget(uwReader!!.surface)
                                addTarget(mainReader!!.surface)
                            }
                            session.setRepeatingRequest(req.build(), null, cameraHandler)
                        }

                        override fun onConfigureFailed(session: CameraCaptureSession) {
                            Log.e(TAG, "Dual physical stream configuration failed on this SoC ISP")
                        }
                    }
                )
                device.createCaptureSession(sessionCfg)
            }

            override fun onDisconnected(device: CameraDevice) = device.close()
            override fun onError(device: CameraDevice, error: Int) = device.close()
        }, cameraHandler)
    }

    private fun processStreamFrame(image: Image, isMainFoveated: Boolean) {
        val tsMs = SystemClock.uptimeMillis()
        val bitmap = yuv420ToSoftwareBitmap(image)
        val mpImg = BitmapImageBuilder(bitmap).build()

        val payload = JSONObject().apply {
            put("role", if (isMainFoveated) "phone_main" else "phone_ultrawide")
            put("fps", 60)
        }

        if (!isMainFoveated) {
            poseLandmarkerUw?.detectForVideo(mpImg, tsMs)?.let { poseRes ->
                if (poseRes.landmarks().isNotEmpty()) {
                    val arr = JSONArray()
                    for (lm in poseRes.landmarks()[0]) {
                        arr.put(JSONObject().apply {
                            put("u", lm.x())
                            put("v", lm.y())
                            put("zRel", lm.z())
                            put("visibility", lm.visibility().orElse(0.9f))
                        })
                    }
                    payload.put("pose2D", arr)
                }
            }
        }

        val handDetector = if (isMainFoveated) handLandmarkerMain else handLandmarkerUw
        handDetector?.detectForVideo(mpImg, tsMs)?.let { handRes ->
            for (i in handRes.landmarks().indices) {
                val cat = handRes.handednesses()[i].firstOrNull()?.categoryName() ?: "Right"
                val key = if (cat.equals("Right", ignoreCase = true)) "leftHand2D" else "rightHand2D"
                val arr = JSONArray()
                for (lm in handRes.landmarks()[i]) {
                    arr.put(JSONObject().apply {
                        put("u", lm.x())
                        put("v", lm.y())
                        put("zRel", lm.z())
                        put("visibility", 0.96)
                    })
                }
                payload.put(key, arr)
            }
        }

        val bytes = payload.toString().toByteArray(Charsets.UTF_8)
        udpExecutor.execute {
            try {
                val addr = InetAddress.getByName(pcHostIp)
                val pkt = DatagramPacket(bytes, bytes.size, addr, pcUdpPort)
                udpSocket?.send(pkt)
            } catch (_: Exception) {
            }
        }
    }

    private fun yuv420ToSoftwareBitmap(image: Image): Bitmap {
        // Lightweight Y-plane luminance grayscale conversion for fast low-latency MediaPipe inference
        val w = image.width
        val h = image.height
        val yPlane = image.planes[0]
        val yBuf = yPlane.buffer
        val rowStride = yPlane.rowStride
        val pixels = IntArray(w * h)

        for (r in 0 until h) {
            val rowStart = r * rowStride
            for (c in 0 until w) {
                val y = yBuf.get(rowStart + c).toInt() and 0xFF
                pixels[r * w + c] = (0xFF shl 24) or (y shl 16) or (y shl 8) or y
            }
        }
        return Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888)
    }

    override fun onDestroy() {
        cameraDevice?.close()
        uwReader?.close()
        mainReader?.close()
        poseLandmarkerUw?.close()
        handLandmarkerUw?.close()
        handLandmarkerMain?.close()
        udpSocket?.close()
        cameraThread.quitSafely()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "DualCamMediaPipe"
    }
}
