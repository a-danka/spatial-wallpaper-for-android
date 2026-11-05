package dev.spatialwallpaper.wallpaper

import android.content.Context
import java.io.File

/**
 * Where scenes, photos and the model bundle live, which scene the wallpaper shows, and
 * the library of generated scenes. All in the app's external files dir, so adb can
 * push models and pull scenes.
 *
 * Choosing a scene is two-step, so cancelling the system preview changes nothing:
 * [setPending] marks the scene the preview should show; the engine the system creates
 * once the user confirms (a non-preview engine) calls [commitPending], which makes it
 * the wallpaper scene.
 */
object Scenes {
    const val BUNDLE = "sharp-fp16-gpu"
    private const val PREFS = "spatial"
    private const val KEY_WALLPAPER = "wallpaper_scene"
    private const val KEY_PENDING = "pending_scene"
    private const val KEY_PENDING_AT = "pending_at"
    private const val PENDING_MAX_AGE_MS = 10 * 60 * 1000L
    private const val GENERATED_PREFIX = "photo-"

    /** The stage files SharpGenerator loads. */
    val STAGES = listOf("patch_vit", "image_vit", "depth_decoder", "depth_tail", "gaussian_decoder", "compose")

    fun scenesDir(context: Context): File = context.getExternalFilesDir("scenes")!!
    fun photosDir(context: Context): File = context.getExternalFilesDir("photos")!!
    fun bundleDir(context: Context): File = File(context.getExternalFilesDir("models"), BUNDLE).apply { mkdirs() }
    fun gpuCache(context: Context): File = File(context.filesDir, "gpu_cache")

    /** Stage files missing from the bundle (empty when generation can run). */
    fun missingStages(context: Context): List<String> =
        STAGES.filter { !File(bundleDir(context), "$it.tflite").isFile }

    /**
     * The scene the wallpaper draws: the one committed in the app, else the spike's
     * wallpaper.spscene / ref.spscene pushed by adb.
     */
    fun wallpaperScene(context: Context): File {
        val dir = scenesDir(context)
        val chosen = prefs(context).getString(KEY_WALLPAPER, null)?.let(::File)
        return listOfNotNull(chosen, File(dir, "wallpaper.spscene"), File(dir, "ref.spscene"))
            .firstOrNull { it.isFile } ?: File(dir, "ref.spscene")
    }

    /** The committed scene if one was chosen in the app (null for the adb fallbacks). */
    fun chosenScene(context: Context): File? =
        prefs(context).getString(KEY_WALLPAPER, null)?.let(::File)?.takeIf { it.isFile }

    /** What the system's live-wallpaper preview shows: a pending choice, else the wallpaper. */
    fun previewScene(context: Context): File = pending(context) ?: wallpaperScene(context)

    fun setPending(context: Context, scene: File) {
        prefs(context).edit()
            .putString(KEY_PENDING, scene.path)
            .putLong(KEY_PENDING_AT, System.currentTimeMillis())
            .commit()
    }

    /** Makes a recent pending choice the wallpaper scene; true if there was one. */
    fun commitPending(context: Context): Boolean {
        val scene = pending(context) ?: return false
        prefs(context).edit()
            .putString(KEY_WALLPAPER, scene.path)
            .remove(KEY_PENDING)
            .remove(KEY_PENDING_AT)
            .commit()
        return true
    }

    private fun pending(context: Context): File? {
        val p = prefs(context)
        val at = p.getLong(KEY_PENDING_AT, 0L)
        if (System.currentTimeMillis() - at > PENDING_MAX_AGE_MS) return null
        return p.getString(KEY_PENDING, null)?.let(::File)?.takeIf { it.isFile }
    }

    /** Generated scenes, newest first (the fitted ones; not the .full copies). */
    fun library(context: Context): List<File> =
        scenesDir(context).listFiles { f ->
            f.name.startsWith(GENERATED_PREFIX) && f.name.endsWith(".spscene") && !f.name.contains(".full") &&
                !f.name.contains(".fit")
        }.orEmpty().sortedByDescending { it.lastModified() }

    /** The photo a scene was generated from. */
    fun photoOf(context: Context, scene: File): File? {
        val base = scene.name.removeSuffix(".spscene")
        return photosDir(context).listFiles { f -> f.nameWithoutExtension == base }?.firstOrNull()
    }

    /** Fraction of SHARP's motion budget reached at full tilt (TiltCamera). */
    const val DEFAULT_INTENSITY = 0.5f
    val INTENSITY_RANGE = 0.25f..1f

    /** Per-scene choices, kept in <scene>.json next to it. */
    data class Settings(val intensity: Float = DEFAULT_INTENSITY)

    fun settings(context: Context, scene: File): Settings {
        val file = settingsFile(context, scene)
        if (!file.isFile) return Settings()
        return runCatching {
            val json = org.json.JSONObject(file.readText())
            Settings(intensity = json.optDouble("intensity", DEFAULT_INTENSITY.toDouble()).toFloat()
                .coerceIn(INTENSITY_RANGE))
        }.getOrDefault(Settings())
    }

    fun saveSettings(context: Context, scene: File, settings: Settings) {
        settingsFile(context, scene).writeText(org.json.JSONObject().put("intensity", settings.intensity.toDouble()).toString(2))
    }

    private fun settingsFile(context: Context, scene: File) =
        File(scenesDir(context), scene.name.removeSuffix(".spscene") + ".json")

    /** The unpruned scene a fitted one was cut from (needed to refit it). */
    fun fullOf(context: Context, scene: File): File? =
        File(scenesDir(context), scene.name.removeSuffix(".spscene") + ".full.spscene").takeIf { it.isFile }

    /**
     * Refits `scene` from its unpruned copy for a new depth intensity (its framing and
     * reachable eyes change, so pruning and crop must too) and saves the setting.
     */
    fun refit(context: Context, scene: File, intensity: Float, screenWidth: Int, screenHeight: Int) {
        val full = fullOf(context, scene) ?: error("no unpruned copy of ${scene.name}")
        ScenePrep.prepare(full, scene, screenWidth, screenHeight, intensity = intensity)
        saveSettings(context, scene, Settings(intensity))
    }

    /** Deletes a scene with its unpruned copy and its photo. */
    fun delete(context: Context, scene: File) {
        val base = scene.name.removeSuffix(".spscene")
        scenesDir(context).listFiles { f -> f.name.startsWith("$base.") }?.forEach { it.delete() }
        photoOf(context, scene)?.delete()
    }

    /** App-wide wallpaper options. */
    data class Options(
        /** Motion frames at the detail-based reduced scale (less battery, softer while moving). */
        val batterySaver: Boolean = false,
        /** A larger wake threshold, so hand tremor alone doesn't start rendering. */
        val steadyHands: Boolean = false,
    )

    fun options(context: Context): Options {
        val p = prefs(context)
        return Options(p.getBoolean("battery_saver", false), p.getBoolean("steady_hands", false))
    }

    fun setOptions(context: Context, options: Options) {
        prefs(context).edit()
            .putBoolean("battery_saver", options.batterySaver)
            .putBoolean("steady_hands", options.steadyHands)
            .commit()
    }

    private fun prefs(context: Context) = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
}
