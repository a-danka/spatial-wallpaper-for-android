package dev.spatialwallpaper.wallpaper

import android.content.Context
import java.io.File

/**
 * Where scenes, photos and the model bundle live, and which scene the wallpaper shows.
 * All in the app's external files dir, so adb can push models and pull scenes.
 */
object Scenes {
    const val BUNDLE = "sharp-fp16-gpu"
    private const val PREFS = "spatial"
    private const val KEY_WALLPAPER = "wallpaper_scene"
    private const val KEY_LAST = "last_scene"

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
     * The scene the wallpaper draws: the one chosen in the app, else the spike's
     * wallpaper.spscene / ref.spscene pushed by adb.
     */
    fun wallpaperScene(context: Context): File {
        val dir = scenesDir(context)
        val chosen = prefs(context).getString(KEY_WALLPAPER, null)?.let(::File)
        return listOfNotNull(chosen, File(dir, "wallpaper.spscene"), File(dir, "ref.spscene"))
            .firstOrNull { it.isFile } ?: File(dir, "ref.spscene")
    }

    fun setWallpaperScene(context: Context, scene: File) {
        prefs(context).edit().putString(KEY_WALLPAPER, scene.path).commit()
    }

    /** The most recently generated scene, if it still exists. */
    fun lastScene(context: Context): File? =
        prefs(context).getString(KEY_LAST, null)?.let(::File)?.takeIf { it.isFile }

    fun setLastScene(context: Context, scene: File) {
        prefs(context).edit().putString(KEY_LAST, scene.path).commit()
    }

    private fun prefs(context: Context) = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
}
