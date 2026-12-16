package dev.spatialwallpaper.wallpaper

import android.app.WallpaperManager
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
    private const val KEY_WALLPAPER = "wallpaper_scene"  // home screen (and lock, unless KEY_LOCK)
    private const val KEY_LOCK = "lock_scene"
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
    fun wallpaperScene(context: Context, lock: Boolean = false): File {
        val dir = scenesDir(context)
        return listOfNotNull(chosenScene(context, lock), File(dir, "wallpaper.spscene"), File(dir, "ref.spscene"))
            .firstOrNull { it.isFile } ?: File(dir, "ref.spscene")
    }

    /**
     * The committed scene of the home screen, or of the lock screen (which falls back to
     * the home one), if chosen in the app; null for the adb fallbacks.
     */
    fun chosenScene(context: Context, lock: Boolean = false): File? {
        val p = prefs(context)
        val home = p.getString(KEY_WALLPAPER, null)?.let(::File)?.takeIf { it.isFile }
        if (!lock) return home
        return p.getString(KEY_LOCK, null)?.let(::File)?.takeIf { it.isFile } ?: home
    }

    /**
     * What the system's live-wallpaper preview shows: a pending choice, else the instance's
     * described scene, else the wallpaper of the screen it previews (`lock`: the lock
     * screen's, which falls back to the home one).
     */
    fun previewScene(context: Context, described: File? = null, lock: Boolean = false): File =
        pending(context) ?: described ?: wallpaperScene(context, lock)

    fun setPending(context: Context, scene: File) {
        prefs(context).edit()
            .putString(KEY_PENDING, scene.path)
            .putLong(KEY_PENDING_AT, System.currentTimeMillis())
            .commit()
    }

    /**
     * Makes a recent pending choice the scene of the screens in `which`
     * (WallpaperManager.FLAG_SYSTEM / FLAG_LOCK; 0 = home); true if there was one.
     */
    fun commitPending(context: Context, which: Int): Boolean = commitPendingScene(context, which) != null

    /** [commitPending], returning the committed scene (null if there was no pending choice). */
    fun commitPendingScene(context: Context, which: Int): File? {
        val scene = pending(context) ?: return null
        val home = which == 0 || which and WallpaperManager.FLAG_SYSTEM != 0
        val lock = which and WallpaperManager.FLAG_LOCK != 0
        prefs(context).edit().apply {
            if (home) putString(KEY_WALLPAPER, scene.path)
            if (lock) putString(KEY_LOCK, scene.path)
            if (home && !lock) {
                // Home only: keep the lock screen on what it showed before.
                val previous = prefs(context).getString(KEY_WALLPAPER, null)
                if (!prefs(context).contains(KEY_LOCK) && previous != null) putString(KEY_LOCK, previous)
            }
            remove(KEY_PENDING)
            remove(KEY_PENDING_AT)
        }.commit()
        return scene
    }

    /**
     * Makes `scene` the chosen scene of the home and/or lock screen directly, for screens
     * whose engine is already this app's (it follows the choice when next shown).
     */
    fun setChosen(context: Context, scene: File, home: Boolean, lock: Boolean) {
        val p = prefs(context)
        val previousHome = p.getString(KEY_WALLPAPER, null)
        p.edit().apply {
            if (home) putString(KEY_WALLPAPER, scene.path)
            if (lock) putString(KEY_LOCK, scene.path)
            // Home only: keep the lock screen on what it showed before.
            if (home && !lock && !p.contains(KEY_LOCK) && previousHome != null) putString(KEY_LOCK, previousHome)
        }.commit()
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
            // Only the fitted scene itself: one dot (not .full, .fit or .v<w>x<h> companions).
            f.name.startsWith(GENERATED_PREFIX) && f.name.endsWith(".spscene") && f.name.count { it == '.' } == 1
        }.orEmpty().sortedByDescending { it.lastModified() }

    /** The photo a scene was generated from. */
    fun photoOf(context: Context, scene: File): File? {
        val base = scene.name.removeSuffix(".spscene")
        return photosDir(context).listFiles { f -> f.nameWithoutExtension == base }?.firstOrNull()
    }

    /**
     * True if the scene's photo is Display P3. SHARP is fed the photo's raw values, so the
     * scene's colours then have P3 primaries. Any of a scene's files (fitted, .full, variants).
     */
    fun isDisplayP3(context: Context, scene: File): Boolean {
        val base = scene.name.substringBefore('.')
        val photo = photosDir(context).listFiles { f -> f.nameWithoutExtension == base }?.firstOrNull() ?: return false
        val options = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
        android.graphics.BitmapFactory.decodeFile(photo.path, options)
        return options.outColorSpace == android.graphics.ColorSpace.get(android.graphics.ColorSpace.Named.DISPLAY_P3)
    }

    /** Private scenes: their library thumbnails are blurred (base names). */
    fun privateScenes(context: Context): Set<String> =
        prefs(context).getStringSet("private_scenes", emptySet()).orEmpty()

    fun setPrivate(context: Context, scenes: Collection<File>, private: Boolean) {
        val bases = scenes.map { it.name.substringBefore('.') }
        val now = privateScenes(context).toMutableSet()
        if (private) now.addAll(bases) else now.removeAll(bases.toSet())
        prefs(context).edit().putStringSet("private_scenes", now).apply()
    }

    fun isPrivate(scene: File, privateScenes: Set<String>) = scene.name.substringBefore('.') in privateScenes

    /** The editor's Frame view for a scene (FrameView name), remembered per scene. */
    fun frameView(context: Context, scene: File): String =
        prefs(context).getString("frame_view:${scene.name.substringBefore('.')}", "LOCK") ?: "LOCK"

    fun setFrameView(context: Context, scene: File, view: String) {
        prefs(context).edit().putString("frame_view:${scene.name.substringBefore('.')}", view).apply()
    }

    /** Fraction of SHARP's motion budget reached at full tilt (TiltCamera). */
    const val DEFAULT_INTENSITY = 0.3f
    /** Tilt (radians) for full motion, and the Motion tool's range (about 11 to 34 degrees). */
    const val DEFAULT_FULL_TILT = 0.35f
    val FULL_TILT_RANGE = 0.2f..0.6f
    val INTENSITY_RANGE = 0.25f..1f

    /** Per-scene choices, kept in <scene>.json next to it. focus null = SHARP's default. */
    data class Settings(
        val intensity: Float = DEFAULT_INTENSITY,
        val focus: Float? = null,
        /** Tilt (radians) for full motion: smaller = the scene moves with less tilt (Motion tool). */
        val fullTilt: Float = DEFAULT_FULL_TILT,
        /** Framing: the view's centre offset from the photo's centre (source px). */
        val frameX: Float = 0f,
        val frameY: Float = 0f,
        /** Screen size (px, portrait) the scene file was fitted for; 0 = unknown (older scenes). */
        val fitW: Int = 0,
        val fitH: Int = 0,
        /**
         * Automatic depth (AutoDepth): the Depth chosen from the scene's holes, the holes
         * measured at AutoDepth.SAMPLES, and the focus and framing they were measured for
         * ([autoKey]). Kept next to the chosen intensity to calibrate AutoDepth.HOLE_LIMIT.
         */
        val autoIntensity: Float? = null,
        val holes: List<Float>? = null,
        val autoKey: String? = null,
        /** Reframing: the resting viewpoint (Reframe). */
        val view: Reframe.View = Reframe.View(),
        /** The fitted scene has a [Backdrop] (made for reframed views). */
        val backdrop: Boolean = false,
    )

    /** The focus and framing an automatic depth was measured for. */
    fun autoKey(settings: Settings): String =
        java.util.Locale.ROOT.let { "%.4f %.1f %.1f".format(it, settings.focus ?: 0f, settings.frameX, settings.frameY) }

    /**
     * The scene's automatic Depth, measured now (about 3 s, on this thread) unless known for
     * its current focus and framing. Null for scenes without an unpruned copy.
     */
    fun autoDepth(context: Context, scene: File, screenWidth: Int, screenHeight: Int): Float? {
        val settings = settings(context, scene)
        if (settings.autoIntensity != null && settings.autoKey == autoKey(settings)) return settings.autoIntensity
        val full = fullOf(context, scene) ?: return null
        val measured = withAutoDepth(full, settings, screenWidth, screenHeight, apply = false)
        // Re-read: the user may have changed something meanwhile.
        val latest = settings(context, scene)
        if (autoKey(latest) == autoKey(settings)) {
            saveSettings(context, scene, latest.copy(
                autoIntensity = measured.autoIntensity, holes = measured.holes, autoKey = measured.autoKey,
            ))
        }
        return measured.autoIntensity
    }

    /** True while the scene's Depth is the automatic one (the user hasn't set another). */
    fun followsAuto(settings: Settings): Boolean =
        settings.autoIntensity != null && kotlin.math.abs(settings.intensity - settings.autoIntensity) < 0.01f

    /**
     * `settings` with the automatic Depth measured for its focus and framing (about 3 s);
     * with [apply], also used as the Depth.
     */
    fun withAutoDepth(full: File, settings: Settings, screenWidth: Int, screenHeight: Int, apply: Boolean): Settings {
        val m = AutoDepth.measure(full, screenWidth, screenHeight, settings.focus, settings.frameX, settings.frameY)
        val measured = settings.copy(autoIntensity = m.depth, holes = m.holes.toList(), autoKey = autoKey(settings))
        return if (apply) measured.copy(intensity = m.depth) else measured
    }

    fun settings(context: Context, scene: File): Settings {
        val file = settingsFile(context, scene)
        if (!file.isFile) return Settings()
        return runCatching {
            val json = org.json.JSONObject(file.readText())
            Settings(
                intensity = json.optDouble("intensity", DEFAULT_INTENSITY.toDouble()).toFloat().coerceIn(INTENSITY_RANGE),
                focus = if (json.has("focus")) json.getDouble("focus").toFloat() else null,
                fullTilt = json.optDouble("full_tilt", DEFAULT_FULL_TILT.toDouble()).toFloat().coerceIn(FULL_TILT_RANGE),
                frameX = json.optDouble("frame_x", 0.0).toFloat(),
                frameY = json.optDouble("frame_y", 0.0).toFloat(),
                fitW = json.optInt("fit_w", 0),
                fitH = json.optInt("fit_h", 0),
                autoIntensity = if (json.has("auto_intensity")) json.getDouble("auto_intensity").toFloat() else null,
                holes = json.optJSONArray("holes")?.let { a -> List(a.length()) { a.getDouble(it).toFloat() } },
                autoKey = json.optString("auto_key").ifEmpty { null },
                view = Reframe.View(
                    json.optDouble("view_yaw", 0.0).toFloat(), json.optDouble("view_pitch", 0.0).toFloat(),
                    json.optDouble("view_dolly", 0.0).toFloat(),
                ),
                backdrop = json.optBoolean("backdrop", false),
            )
        }.getOrDefault(Settings())
    }

    fun saveSettings(context: Context, scene: File, settings: Settings) {
        val json = org.json.JSONObject().put("intensity", settings.intensity.toDouble())
        settings.focus?.let { json.put("focus", it.toDouble()) }
        json.put("frame_x", settings.frameX.toDouble()).put("frame_y", settings.frameY.toDouble())
        json.put("full_tilt", settings.fullTilt.toDouble())
        json.put("fit_w", settings.fitW).put("fit_h", settings.fitH)
        settings.autoIntensity?.let { json.put("auto_intensity", it.toDouble()) }
        settings.holes?.let { h -> json.put("holes", org.json.JSONArray(h.map { it.toDouble() })) }
        settings.autoKey?.let { json.put("auto_key", it) }
        if (settings.backdrop) json.put("backdrop", true)
        if (!settings.view.isCentre) {
            json.put("view_yaw", settings.view.yaw.toDouble()).put("view_pitch", settings.view.pitch.toDouble())
                .put("view_dolly", settings.view.dolly.toDouble())
        }
        settingsFile(context, scene).writeText(json.toString(2))
    }

    /** "photo-123" for photo-123.spscene and all its companions (.full, .v<w>x<h>, .json). */
    fun baseName(scene: File): String = scene.name.substringBefore('.')

    private fun settingsFile(context: Context, scene: File) = File(scenesDir(context), baseName(scene) + ".json")

    /** The unpruned scene a fitted one was cut from (needed to refit it). */
    fun fullOf(context: Context, scene: File): File? =
        File(scenesDir(context), baseName(scene) + ".full.spscene").takeIf { it.isFile }

    /**
     * The scene fitted for another screen shape (an unfolded foldable, a tablet, another
     * display size): pruning and crop depend on the screen, so each shape gets its own
     * fit, made from the unpruned copy when the wallpaper first meets that shape.
     */
    fun variantFile(context: Context, scene: File, width: Int, height: Int): File =
        File(scenesDir(context), "${baseName(scene)}.v${width}x$height.spscene")

    /**
     * Refits `scene` from its unpruned copy for new settings (depth intensity and focus
     * change the framing and the reachable eyes, so pruning and crop must too) and saves them.
     */
    fun refit(context: Context, scene: File, settings: Settings, screenWidth: Int, screenHeight: Int) {
        val full = fullOf(context, scene) ?: error("no unpruned copy of ${scene.name}")
        val backdrop = backdropPhoto(context, scene, settings)
        ScenePrep.prepare(
            full, scene, screenWidth, screenHeight,
            intensity = settings.intensity, focus = settings.focus, offsetX = settings.frameX, offsetY = settings.frameY,
            view = settings.view, backdrop = backdrop, context = context,
        )
        saveSettings(context, scene, settings.copy(fitW = screenWidth, fitH = screenHeight, backdrop = backdrop != null))
        // Fits for other screen shapes used the old settings: drop them (refitted on demand).
        scenesDir(context).listFiles { f -> f.name.startsWith(baseName(scene) + ".v") }?.forEach { it.delete() }
    }

    /** The photo to make a [Backdrop] from: reframed scenes only. */
    fun backdropPhoto(context: Context, scene: File, settings: Settings): File? =
        if (settings.view.isCentre) null else photoOf(context, scene)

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
        /** Left-right motion flipped (some prefer the scene to move with the tilt). */
        val reverseX: Boolean = false,
        /** How fast the scene settles back to centre where the phone is held: 0 quick, 1 normal, 2 slow. */
        val recentre: Int = 1,
        /** Scene shuffle on the lock screen ([SceneShuffle.OFF], EACH_LOCK, HOURLY, DAILY). */
        val shuffle: Int = SceneShuffle.OFF,
        /** The scene keeps still while Battery Saver is on (ScenePlayer.powerSave). */
        val stillInBatterySaver: Boolean = true,
    ) {
        /** Seconds for the camera's reference attitude to follow the phone. */
        val recentreSeconds: Float get() = when (recentre) { 0 -> 1.5f; 2 -> 6f; else -> 3f }
    }

    fun options(context: Context): Options {
        val p = prefs(context)
        return Options(
            p.getBoolean("battery_saver", false), p.getBoolean("steady_hands", false), p.getBoolean("reverse_x", false),
            p.getInt("recentre", 1).coerceIn(0, 2),
            p.getInt("shuffle", SceneShuffle.OFF).coerceIn(SceneShuffle.OFF, SceneShuffle.DAILY),
            p.getBoolean("still_in_battery_saver", true),
        )
    }

    /**
     * "Steadier depth" (SHARP_IMPROVEMENTS.md A2, PLAN.md section 8): average SHARP's depth with
     * the mirrored photo's, a second depth pass of about 21 s. On by default since
     * 2026-11-18 (the user preferred its scenes); Settings > Creating scenes turns it off.
     */
    fun steadierDepth(context: Context): Boolean = prefs(context).getBoolean("steadier_depth", true)

    /** Experimental: the editor's Reframe tool (still in development, off by default). */
    fun experimentalReframe(context: Context): Boolean = prefs(context).getBoolean("experimental_reframe", false)

    fun setExperimentalReframe(context: Context, on: Boolean) {
        prefs(context).edit().putBoolean("experimental_reframe", on).apply()
    }

    fun setSteadierDepth(context: Context, on: Boolean) {
        prefs(context).edit().putBoolean("steadier_depth", on).remove("lab_depth_tta").commit()
    }

    fun setOptions(context: Context, options: Options) {
        prefs(context).edit()
            .putBoolean("battery_saver", options.batterySaver)
            .putBoolean("steady_hands", options.steadyHands)
            .putBoolean("reverse_x", options.reverseX)
            .putInt("recentre", options.recentre)
            .putInt("shuffle", options.shuffle)
            .putBoolean("still_in_battery_saver", options.stillInBatterySaver)
            .commit()
    }

    /**
     * Scene shuffle: if due, makes the next library scene the lock screen's, and the home
     * screen's too when `homeToo` (one engine draws both). Returns the new scene, or null.
     */
    fun shuffleIfDue(context: Context, homeToo: Boolean, now: Long = System.currentTimeMillis()): File? {
        val p = prefs(context)
        val mode = options(context).shuffle
        if (!SceneShuffle.isDue(mode, p.getLong("shuffle_at", 0L), now)) return null
        val excluded = shuffleExcluded(context)
        val library = library(context).filter { baseName(it) !in excluded }
        val current = chosenScene(context, lock = !homeToo)?.let(::baseName)
        val deck = p.getStringSet("shuffle_deck", emptySet()).orEmpty()
        val (pick, left) = SceneShuffle.next(library.map(::baseName), current, deck) ?: return null
        val scene = library.first { baseName(it) == pick }
        p.edit().putLong("shuffle_at", now).putStringSet("shuffle_deck", left).commit()
        setChosen(context, scene, home = homeToo, lock = true)
        return scene
    }

    /**
     * Scenes left out of the shuffle (base names). Kept as the ones left out, not the ones
     * in, so new scenes join the shuffle by themselves.
     */
    fun shuffleExcluded(context: Context): Set<String> =
        prefs(context).getStringSet("shuffle_excluded", emptySet()).orEmpty()

    fun setShuffleExcluded(context: Context, excluded: Set<String>) {
        prefs(context).edit().putStringSet("shuffle_excluded", excluded.toSet()).commit()
    }

    /** The first-run screen has been seen. */
    fun isOnboarded(context: Context) = prefs(context).getBoolean("onboarded", false)

    fun setOnboarded(context: Context) {
        prefs(context).edit().putBoolean("onboarded", true).apply()
    }

    private fun prefs(context: Context) = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
}
