plugins {
    alias(libs.plugins.android.application)
}

// The minimal app: photo -> on-device scene -> live wallpaper, plus the renderer
// benchmark activity. Splits into :app and a :wallpaper library with the Compose UI
// (PLAN.md §6-7).
android {
    namespace = "dev.spatialwallpaper.wallpaper"
    compileSdk = 36

    defaultConfig {
        applicationId = "dev.spatialwallpaper.wallpaper"
        minSdk = 35
        targetSdk = 36
        versionCode = 1
        versionName = "0.1"
        ndk { abiFilters += "arm64-v8a" }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }
}

dependencies {
    implementation(project(":render"))
    implementation(project(":generation"))
}
