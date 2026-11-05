plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "dev.spatialwallpaper.benchmark"
    compileSdk = 36

    defaultConfig {
        applicationId = "dev.spatialwallpaper.benchmark"
        minSdk = 35
        targetSdk = 36
        versionCode = 1
        versionName = "0.1"
        ndk { abiFilters += "arm64-v8a" }
    }

    buildTypes {
        // Measure release-like code; signed with the debug key so it can be sideloaded.
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    packaging {
        jniLibs.useLegacyPackaging = false
    }
}

dependencies {
    implementation(project(":generation"))
    implementation(libs.litert)
    implementation(libs.litert.gpu)
}
