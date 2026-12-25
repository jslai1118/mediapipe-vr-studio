plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.mediapipevr.dualcam"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.mediapipevr.dualcam"
        minSdk = 28 // Android 9+ required for LOGICAL_MULTI_CAMERA physical streams
        targetSdk = 35
        versionCode = 1
        versionName = "1.0.0"
    }
}

dependencies {
    implementation("androidx.activity:activity-ktx:1.9.3")
    implementation("com.google.mediapipe:tasks-vision:0.10.20")
}
