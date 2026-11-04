plugins {
    alias(libs.plugins.android.application)
}

// Phase 0b spike: the live wallpaper plus an activity that benchmarks the same
// renderer. Becomes a library under :app in Phase 1 (PLAN.md §7).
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
}
