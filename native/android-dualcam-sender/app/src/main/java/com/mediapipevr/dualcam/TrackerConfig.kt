package com.mediapipevr.dualcam

import android.content.Context
import android.os.Build
import java.util.Locale
import java.util.UUID

enum class ComputeMode(val wireValue: String, val label: String) {
    PHONE_EDGE("phone_edge", "手機端算（推薦 S20 FE：省頻寬、不搶 Trinus）"),
    PC_OFFLOAD("pc_offload", "傳畫面給電腦算（推薦 A54：手機低溫、電腦看鏡頭）");

    companion object {
        fun fromWireOrName(v: String?): ComputeMode =
            entries.firstOrNull { it.wireValue == v || it.name == v } ?: PC_OFFLOAD
    }
}

enum class MountMode(val wireValue: String, val label: String) {
    HEADSET("headset", "頭顯手追節點 HMD（推薦 S20 FE：專追雙手 60fps）"),
    DESK("desk", "桌面全身基地台 Desk（推薦 A54：開熱點＋拍全身 30fps）");

    companion object {
        fun fromName(name: String?): MountMode =
            entries.firstOrNull { it.name.equals(name, ignoreCase = true) || it.wireValue.equals(name, ignoreCase = true) }
                ?: HEADSET
    }
}

enum class CameraMode(val label: String) {
    SINGLE_ULTRAWIDE("僅 0.5x 超廣角 123°（推薦：最大視野、最低延遲、最省電）"),
    SINGLE_MAIN("僅 1.0x 主鏡頭（高解析度）"),
    AUTO_DUAL("雙後鏡同開（超廣角＋主鏡，三星 One UI 通常自動降級單鏡）");

    companion object {
        fun fromName(name: String?): CameraMode =
            entries.firstOrNull { it.name == name } ?: SINGLE_ULTRAWIDE
    }
}

enum class OverlayMode(val label: String) {
    DOT_KEEPALIVE("極小懸浮點（推薦頭顯模式：防 Trinus 切前景後停鏡頭）"),
    MINI_HUD("迷你狀態條（顯示模式與 FPS）"),
    NONE("僅前景通知欄（推薦桌面 A54 模式）");

    companion object {
        fun fromName(name: String?): OverlayMode =
            entries.firstOrNull { it.name == name } ?: DOT_KEEPALIVE
    }
}

data class TrackerConfig(
    val nodeId: String = "",
    val pcIp: String = "",
    val pcUdpPort: Int = 8767,
    val pcVideoPort: Int = 8768,
    val nodeServerPort: Int = 8770,
    val computeMode: ComputeMode = ComputeMode.PHONE_EDGE,
    val mountMode: MountMode = MountMode.HEADSET,
    val cameraMode: CameraMode = CameraMode.SINGLE_ULTRAWIDE,
    val overlayMode: OverlayMode = OverlayMode.DOT_KEEPALIVE,
    val rotationDeg: Int = -1, // -1 = Auto from display + sensor
    val jpegQuality: Int = 65,
    val flipHorizontal: Boolean = false,
    val swapHandedness: Boolean = false,
    val useGpu: Boolean = true,
    val feedbackSound: Boolean = true,
    val feedbackVibrate: Boolean = true,
    val deskKeepScreenDim: Boolean = true,
) {
    fun save(ctx: Context) {
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putBoolean("v2_initialized", true)
            .putString("nodeId", nodeId)
            .putString("pcIp", pcIp.trim())
            .putInt("pcUdpPort", pcUdpPort)
            .putInt("pcVideoPort", pcVideoPort)
            .putInt("nodeServerPort", nodeServerPort)
            .putString("computeMode", computeMode.wireValue)
            .putString("mountMode", mountMode.name)
            .putString("cameraMode", cameraMode.name)
            .putString("overlayMode", overlayMode.name)
            .putInt("rotationDeg", rotationDeg)
            .putInt("jpegQuality", jpegQuality)
            .putBoolean("flipHorizontal", flipHorizontal)
            .putBoolean("swapHandedness", swapHandedness)
            .putBoolean("useGpu", useGpu)
            .putBoolean("feedbackSound", feedbackSound)
            .putBoolean("feedbackVibrate", feedbackVibrate)
            .putBoolean("deskKeepScreenDim", deskKeepScreenDim)
            .apply()
    }

    companion object {
        private const val PREFS = "mpvr_headset_prefs"

        fun friendlyModelName(): String {
            val raw = (Build.MODEL ?: "Android").trim()
            val up = raw.uppercase(Locale.US)
            return when {
                up.contains("G780") || up.contains("G781") || up.contains("S20") -> "S20FE ($raw)"
                up.contains("A546") || up.contains("A54") -> "A54 ($raw)"
                else -> raw
            }
        }

        private fun generateNodeId(): String {
            val up = (Build.MODEL ?: "NODE").uppercase(Locale.US)
            val prefix = when {
                up.contains("G780") || up.contains("G781") || up.contains("S20") -> "S20FE"
                up.contains("A546") || up.contains("A54") -> "A54"
                else -> up.replace(Regex("[^A-Z0-9]"), "").take(6).ifEmpty { "PHONE" }
            }
            val suffix = UUID.randomUUID().toString().replace("-", "").take(4).uppercase(Locale.US)
            return "$prefix-$suffix"
        }

        fun load(ctx: Context): TrackerConfig {
            val p = ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            var nodeId = p.getString("nodeId", null)?.trim().orEmpty()
            if (nodeId.isEmpty()) {
                nodeId = generateNodeId()
                p.edit().putString("nodeId", nodeId).apply()
            }

            val v2Init = p.getBoolean("v2_initialized", false)
            if (!v2Init) {
                // Hardware-aware defaults for Galaxy S20 FE (HMD) & Galaxy A54 (Desk Base Station)
                val up = (Build.MODEL ?: "").uppercase(Locale.US)
                val isA54 = up.contains("A546") || up.contains("A54")
                val isS20Fe = up.contains("G780") || up.contains("G781") || up.contains("S20")
                val defMount = if (isA54) MountMode.DESK else MountMode.HEADSET
                val defCompute = when {
                    isS20Fe -> ComputeMode.PHONE_EDGE
                    isA54 -> ComputeMode.PC_OFFLOAD
                    else -> ComputeMode.PC_OFFLOAD
                }
                val defOverlay = if (isA54) OverlayMode.NONE else OverlayMode.DOT_KEEPALIVE
                val oldIp = p.getString("pcIp", "")?.trim().orEmpty()
                val cleanedIp = if (oldIp == "192.168.42.129") "" else oldIp
                val cfg = TrackerConfig(
                    nodeId = nodeId,
                    pcIp = cleanedIp,
                    pcUdpPort = p.getInt("pcUdpPort", 8767),
                    pcVideoPort = p.getInt("pcVideoPort", 8768),
                    nodeServerPort = 8770,
                    computeMode = defCompute,
                    mountMode = defMount,
                    cameraMode = CameraMode.SINGLE_ULTRAWIDE,
                    overlayMode = defOverlay,
                    rotationDeg = p.getInt("rotationDeg", -1),
                    jpegQuality = p.getInt("jpegQuality", 65),
                    flipHorizontal = p.getBoolean("flipHorizontal", false),
                    swapHandedness = p.getBoolean("swapHandedness", false),
                    useGpu = p.getBoolean("useGpu", true),
                    feedbackSound = true,
                    feedbackVibrate = true,
                    deskKeepScreenDim = true,
                )
                cfg.save(ctx)
                return cfg
            }

            return TrackerConfig(
                nodeId = nodeId,
                pcIp = p.getString("pcIp", "") ?: "",
                pcUdpPort = p.getInt("pcUdpPort", 8767),
                pcVideoPort = p.getInt("pcVideoPort", 8768),
                nodeServerPort = p.getInt("nodeServerPort", 8770),
                computeMode = ComputeMode.fromWireOrName(p.getString("computeMode", null)),
                mountMode = MountMode.fromName(p.getString("mountMode", null)),
                cameraMode = CameraMode.fromName(p.getString("cameraMode", null)),
                overlayMode = OverlayMode.fromName(p.getString("overlayMode", null)),
                rotationDeg = p.getInt("rotationDeg", -1),
                jpegQuality = p.getInt("jpegQuality", 65),
                flipHorizontal = p.getBoolean("flipHorizontal", false),
                swapHandedness = p.getBoolean("swapHandedness", false),
                useGpu = p.getBoolean("useGpu", true),
                feedbackSound = p.getBoolean("feedbackSound", true),
                feedbackVibrate = p.getBoolean("feedbackVibrate", true),
                deskKeepScreenDim = p.getBoolean("deskKeepScreenDim", true),
            )
        }
    }
}

data class TrackerStatus(
    val running: Boolean = false,
    val nodeId: String = "",
    val mountLabel: String = "頭顯 HMD",
    val computeModeLabel: String = "手機端算",
    val activeModeDesc: String = "未啟動",
    val delegateName: String = "-",
    val fps: Int = 0,
    val detectedHands: Int = 0,
    val poseDetected: Boolean = false,
    val packetsSent: Long = 0,
    val pcConnected: Boolean = false,
    val connectedPcIp: String? = null,
    val connectionDesc: String = "未連線",
    val localIps: String = "",
    val lastFeedback: String? = null,
    val lastError: String? = null,
)
