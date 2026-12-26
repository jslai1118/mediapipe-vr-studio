import java.io.File

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val versionFile = rootProject.file("../../VERSION")
val baseVersion = if (versionFile.exists()) versionFile.readText().trim().ifEmpty { "1.2.0" } else "1.2.0"
val buildNum = System.getenv("ANDROID_BUILD_NUM") ?: "local"
val resolvedVersionCode = (System.getenv("ANDROID_VERSION_CODE")?.toIntOrNull() ?: 10002)

android {
    namespace = "com.mediapipevr.dualcam"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.mediapipevr.dualcam"
        minSdk = 28 // Android 9+ for Camera2 LOGICAL_MULTI_CAMERA
        targetSdk = 35
        versionCode = resolvedVersionCode
        versionName = if (buildNum == "local") "$baseVersion-local" else "$baseVersion (b$buildNum)"
    }

    buildFeatures {
        buildConfig = true
    }

    signingConfigs {
        create("release") {
            val ksPath = System.getenv("ANDROID_KEYSTORE_PATH")
            if (!ksPath.isNullOrBlank() && File(ksPath).exists()) {
                storeFile = File(ksPath)
                storePassword = System.getenv("ANDROID_KEYSTORE_PASS")
                keyAlias = System.getenv("ANDROID_KEY_ALIAS")
                keyPassword = System.getenv("ANDROID_KEY_PASS")
            }
        }
    }

    buildTypes {
        release {
            val ksPath = System.getenv("ANDROID_KEYSTORE_PATH")
            signingConfig = if (!ksPath.isNullOrBlank() && File(ksPath).exists()) {
                signingConfigs.getByName("release")
            } else {
                signingConfigs.getByName("debug")
            }
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    androidResources {
        noCompress += listOf("task", "tflite")
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.activity:activity-ktx:1.9.3")
    implementation("com.google.mediapipe:tasks-vision:0.10.20")
}
