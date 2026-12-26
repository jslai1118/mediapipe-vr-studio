plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.mediapipevr.dualcam"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.mediapipevr.dualcam"
        minSdk = 28 // Android 9+ for Camera2 LOGICAL_MULTI_CAMERA
        targetSdk = 35
        versionCode = 2
        versionName = "1.1.0"
    }

    buildTypes {
        release {
            // Signed with debug config by default so GitHub Actions APKs can be sideloaded directly
            signingConfig = signingConfigs.getByName("debug")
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
        // Keep MediaPipe .task models uncompressed so AssetManager memory-maps them fast
        noCompress += listOf("task", "tflite")
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.activity:activity-ktx:1.9.3")
    implementation("com.google.mediapipe:tasks-vision:0.10.20")
}
