plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
}

// The minimal app: photo -> on-device scene -> live wallpaper, plus the renderer
// benchmark activity. Splits into :app and a :wallpaper library with the Compose UI
// (PLAN.md §6-7).
android {
    namespace = "dev.spatialwallpaper.wallpaper"
    compileSdk = 37

    defaultConfig {
        applicationId = "dev.spatialwallpaper.wallpaper"
        minSdk = 35
        targetSdk = 36
        versionCode = 1
        versionName = "1.0.0"
        ndk { abiFilters += "arm64-v8a" }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }
}

android {
    buildFeatures { compose = true }
}

dependencies {
    implementation(project(":render"))
    implementation(project(":generation"))
    implementation(platform(libs.compose.bom))
    implementation(libs.compose.material3)
    implementation(libs.compose.ui)
    implementation(libs.compose.foundation)
    implementation(libs.activity.compose)
    // Installs the Baseline Profile (src/main/baseline-prof.txt plus the libraries' own) on
    // sideloaded release builds, so the library and editor start AOT-compiled.
    implementation(libs.profileinstaller)
    implementation(libs.material.components)
    implementation(libs.mlkit.subject.segmentation)
    testImplementation("junit:junit:4.13.2")
}
