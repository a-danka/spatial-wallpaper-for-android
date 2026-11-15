plugins {
    alias(libs.plugins.android.library)
}

// On-device SHARP generation (PLAN.md §4): photo -> staged LiteRT pipeline -> .spscene.
android {
    namespace = "dev.spatialwallpaper.generation"
    compileSdk = 36

    defaultConfig {
        minSdk = 35
        ndk { abiFilters += "arm64-v8a" }
    }
}

dependencies {
    api(libs.litert)
    implementation(libs.litert.gpu)
    testImplementation("junit:junit:4.13.2")
}
