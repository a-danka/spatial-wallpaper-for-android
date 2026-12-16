import java.util.Properties

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
}

// The minimal app: photo -> on-device scene -> live wallpaper, plus the renderer
// benchmark activity. Splits into :app and a :wallpaper library with the Compose UI
// (PLAN.md §6-7).
android {
    // Models in assets are memory-mapped from the APK: keep them uncompressed.
    androidResources { noCompress += "tflite" }
    namespace = "dev.spatialwallpaper.wallpaper"
    compileSdk = 37

    defaultConfig {
        applicationId = "dev.spatialwallpaper.wallpaper"
        minSdk = 35
        targetSdk = 36
        versionCode = 2
        versionName = "1.1.0"
        ndk { abiFilters += "arm64-v8a" }
    }

    // Release signing from local.properties (git-ignored), so the key and its passwords
    // never enter the repository:
    //   release.storeFile=C:/Users/<you>/keys/spatial-wallpaper.jks
    //   release.storePassword=...
    //   release.keyAlias=release
    //   release.keyPassword=...
    // Without them, release builds are signed with the debug key (fine for your own phone,
    // not for sharing: see README).
    val local = Properties().apply {
        val f = rootProject.file("local.properties")
        if (f.isFile) f.reader().use { load(it) }
    }
    // -PdebugKey: sign with the debug key anyway, to update a phone that has a debug-signed install.
    val releaseStore = local.getProperty("release.storeFile")?.let(::file)?.takeIf { it.isFile && !project.hasProperty("debugKey") }
    signingConfigs {
        if (releaseStore != null) create("release") {
            storeFile = releaseStore
            storePassword = local.getProperty("release.storePassword")
            keyAlias = local.getProperty("release.keyAlias", "release")
            keyPassword = local.getProperty("release.keyPassword") ?: local.getProperty("release.storePassword")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.findByName("release") ?: signingConfigs.getByName("debug")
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
