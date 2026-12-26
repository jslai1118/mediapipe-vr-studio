package com.mediapipevr.dualcam

import android.content.Context

enum class ComputeMode(val wireValue: String, val label: String) {
    PC_OFFLOAD("pc_offload", "傳畫面給電腦算（推薦：手機低溫省電、電腦可看鏡頭）"),
    PHONE_EDGE("phone_edge", "手機算完傳座標（最省 Wi-Fi 頻寬）");

    companion object {
        fun fromWireOrName(v: String?): ComputeMode =
            entries.firstOrNull { it.wireValue == v || it.name == v } ?: PC_OFFLOAD
    }
}

enum class MountMode(val wireValue: String, val label: String) {
    HEADSET("headset", "頭顯模式（手機戴在臉上，僅追雙手省電）"),
    DESK("desk", "桌面副鏡模式（架在桌上，全身＋雙手）");

    companion object {
        fun fromName(name: String?): MountMode =
            entries.firstOrNull { it.name == name } ?: HEADSET
    }
}

enum class CameraMode(val label: String) {
    AUTO_DUAL("自動雙鏡（超廣角＋主鏡，不支援自動降級）"),
    SINGLE_ULTRAWIDE("僅超廣角（最大手追視野，最省電）"),
    SINGLE_MAIN("僅主鏡頭（最高解析度）");

    companion object {
        fun fromName(name: String?): CameraMode =
            entries.firstOrNull { it.name == name } ?: AUTO_DUAL
    }
}

enum class OverlayMode(val label: String) {
    DOT_KEEPALIVE("極小懸浮點（推薦，放頭顯邊角防後台停鏡頭）"),
    MINI_HUD("迷你狀態條（顯示模式與 FPS）"),
    NONE("僅前景通知欄（不顯示懸浮點）");

    companion object {
        fun fromName(name: String?): OverlayMode =
            entries.firstOrNull { it.name == name } ?: DOT_KEEPALIVE
    }
}

data class TrackerConfig(
    val pcIp: String = "192.168.42.129",
    val pcUdpPort: Int = 8767,
    val pcVideoPort: Int = 8768,
    val computeMode: ComputeMode = ComputeMode.PC_OFFLOAD,
    val mountMode: MountMode = MountMode.HEADSET,
    val cameraMode: CameraMode = CameraMode.AUTO_DUAL,
    val overlayMode: OverlayMode = OverlayMode.DOT_KEEPALIVE,
    val rotationDeg: Int = -1, // -1 = Auto from display + sensor
    val jpegQuality: Int = 65,
    val flipHorizontal: Boolean = false,
    val swapHandedness: Boolean = false,
    val useGpu: Boolean = true,
) {
    fun save(ctx: Context) {
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putString("pcIp", pcIp.trim())
            .putInt("pcUdpPort", pcUdpPort)
            .putInt("pcVideoPort", pcVideoPort)
            .putString("computeMode", computeMode.wireValue)
            .putString("mountMode", mountMode.name)
            .putString("cameraMode", cameraMode.name)
            .putString("overlayMode", overlayMode.name)
            .putInt("rotationDeg", rotationDeg)
            .putInt("jpegQuality", jpegQuality)
            .putBoolean("flipHorizontal", flipHorizontal)
            .putBoolean("swapHandedness", swapHandedness)
            .putBoolean("useGpu", useGpu)
            .apply()
    }

    companion object {
        private const val PREFS = "mpvr_headset_prefs"

        fun load(ctx: Context): TrackerConfig {
            val p = ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            return TrackerConfig(
                pcIp = p.getString("pcIp", "192.168.42.129") ?: "192.168.42.129",
                pcUdpPort = p.getInt("pcUdpPort", 8767),
                pcVideoPort = p.getInt("pcVideoPort", 8768),
                computeMode = ComputeMode.fromWireOrName(p.getString("computeMode", null)),
                mountMode = MountMode.fromName(p.getString("mountMode", null)),
                cameraMode = CameraMode.fromName(p.getString("cameraMode", null)),
                overlayMode = OverlayMode.fromName(p.getString("overlayMode", null)),
                rotationDeg = p.getInt("rotationDeg", -1),
                jpegQuality = p.getInt("jpegQuality", 65),
                flipHorizontal = p.getBoolean("flipHorizontal", false),
                swapHandedness = p.getBoolean("swapHandedness", false),
                useGpu = p.getBoolean("useGpu", true),
            )
        }
    }
}

data class TrackerStatus(
    val running: Boolean = false,
    val computeModeLabel: String = "傳畫面給電腦算",
    val activeModeDesc: String = "未啟動",
    val delegateName: String = "-",
    val fps: Int = 0,
    val detectedHands: Int = 0,
    val packetsSent: Long = 0,
    val lastError: String? = null,
)
