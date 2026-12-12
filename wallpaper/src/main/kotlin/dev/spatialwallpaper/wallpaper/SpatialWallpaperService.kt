package dev.spatialwallpaper.wallpaper

import android.app.KeyguardManager
import android.app.WallpaperColors
import android.app.WallpaperManager
import android.app.wallpaper.WallpaperDescription
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.hardware.SensorManager
import android.os.Build
import android.os.PowerManager
import android.service.wallpaper.WallpaperService
import android.util.Log
import android.view.SurfaceHolder
import java.io.File
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.sqrt

/**
 * Spatial wallpaper (PLAN.md §5): draws the scene chosen in [MainActivity] (see
 * [Scenes.wallpaperScene]) and moves the eye with
 * the phone's tilt (§5.3), the launcher's page offset and its zoom (as a dolly back).
 * The focal length is overscanned so no reachable eye shows the scene's edge. Renders
 * only while the eye moves; logs GPU time per frame under "SpatialWallpaper".
 */
class SpatialWallpaperService : WallpaperService() {
    override fun onCreateEngine(): Engine = SpatialEngine(null)

    /**
     * API 36+: the engine of a wallpaper instance whose description this app returned
     * from [Engine.onApplyWallpaper] (see [sceneDescription]): the system keeps one per
     * instance (home, lock, its recent-wallpapers list) and passes it back here.
     */
    @androidx.annotation.RequiresApi(Build.VERSION_CODES.BAKLAVA)
    override fun onCreateEngine(description: WallpaperDescription): Engine {
        val scene = description.content?.getString(KEY_SCENE)?.let(::File)?.takeIf { it.isFile }
        EventLog.add(this, "engine created with description id=${description.id} scene=${scene?.name}")
        return SpatialEngine(scene)
    }

    /**
     * @param described the scene named by this instance's system-kept description, if any.
     * A normal engine follows the app's current choice (which "Set wallpaper" can change
     * directly, without the system updating the description); the description decides
     * only in the system's preview, e.g. when the user re-applies a recent wallpaper.
     */
    inner class SpatialEngine(private val described: File?) : Engine() {
        // Scene, framing, tilt camera and render loop (shared with the app's preview).
        private val player = ScenePlayer(this@SpatialWallpaperService, TAG)
        @Volatile private var colors: WallpaperColors? = null
        // adb shell setprop log.tag.SpatialWallpaper VERBOSE (read once per engine)
        private val verbose = Log.isLoggable(TAG, Log.VERBOSE)

        /**
         * The system preview shows a pending choice; the real wallpaper the committed one.
         * A preview without either (Settings showing the current lock screen, whose
         * description can come without a scene) shows the lock screen's scene when it
         * previews the lock screen, or when this app is only the lock screen's wallpaper:
         * the home choice there is empty or stale, and the demo scene showed instead.
         */
        private fun chosenScene(): File = if (isPreview) {
            Scenes.previewScene(this@SpatialWallpaperService, described, lock = isLockOnly() || !isHomeOurs())
        } else {
            Scenes.wallpaperScene(this@SpatialWallpaperService, lock = isLockOnly())
        }

        /** The home screen's wallpaper is this app. */
        private fun isHomeOurs(): Boolean =
            WallpaperManager.getInstance(this@SpatialWallpaperService).getWallpaperInfo(WallpaperManager.FLAG_SYSTEM)
                ?.component == android.content.ComponentName(this@SpatialWallpaperService, SpatialWallpaperService::class.java)

        /** This engine draws the lock screen only (home has its own wallpaper or engine). */
        private fun isLockOnly(): Boolean {
            val flags = wallpaperFlags
            return flags and WallpaperManager.FLAG_LOCK != 0 && flags and WallpaperManager.FLAG_SYSTEM == 0
        }

        override fun onCreate(surfaceHolder: SurfaceHolder) {
            super.onCreate(surfaceHolder)
            setOffsetNotificationsEnabled(true)
            // API 35: the system creates a non-preview engine when the user confirms in its
            // preview, with flags for the chosen screens. (API 36+ commits in onApplyWallpaper.)
            if (!isPreview && Scenes.commitPending(this@SpatialWallpaperService, wallpaperFlags)) {
                Log.i(TAG, "pending scene committed for flags $wallpaperFlags")
            }
            player.onFraming = { scene, file, width, height -> updateColors(scene, file, width, height) }
            registerReceiver(lockEvents, IntentFilter().apply {
                addAction(Intent.ACTION_SCREEN_ON)
                addAction(Intent.ACTION_SCREEN_OFF)
                addAction(Intent.ACTION_USER_PRESENT)
                addAction(PowerManager.ACTION_POWER_SAVE_MODE_CHANGED)
            })
            updatePowerSave()
            event("created (flags $wallpaperFlags${if (isPreview) ", preview" else ""})")
            val scene = chosenScene()
            if (isPreview) {
                EventLog.add(this@SpatialWallpaperService, "preview engine: flags $wallpaperFlags, described ${described?.name}, shows ${scene.name}")
            }
            player.setScene(scene, null)
        }

        /** Switches to the app's chosen scene if it changed (or was refitted) meanwhile. */
        private fun followChosenScene() {
            val chosen = chosenScene()
            if (player.isStale(chosen)) player.setScene(chosen, surfaceHolder.surface)
        }

        override fun onSurfaceCreated(holder: SurfaceHolder) {
            event("surface created")
            player.surfaceCreated(holder.surface)
        }

        override fun onSurfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) =
            player.surfaceChanged(holder.surface, width, height)

        override fun onSurfaceRedrawNeeded(holder: SurfaceHolder) = player.redraw()

        // What the system says, and what we act on. A lock-screen-only engine has been seen
        // told "visible" while the phone was unlocked and an app was in front (its window
        // marked visible but its surface not shown), e.g. while a generation loaded its
        // models; it then rendered unseen, costing battery and stuttering the app's preview.
        // So such an engine also needs the keyguard up, re-checked on screen and unlock events.
        private var systemVisible = false
        private var shown = false
        private val keyguard = getSystemService(KeyguardManager::class.java)
        private val power = getSystemService(PowerManager::class.java)
        private val lockEvents = object : BroadcastReceiver() {
            override fun onReceive(context: Context, intent: Intent) {
                if (intent.action == Intent.ACTION_SCREEN_OFF) shuffle()
                if (intent.action == PowerManager.ACTION_POWER_SAVE_MODE_CHANGED) return updatePowerSave()
                updateShown("${intent.action?.substringAfterLast('.')}")
            }
        }

        /** Keeps the scene still while Battery Saver is on, unless the user turned that off. */
        private fun updatePowerSave() {
            val on = power.isPowerSaveMode && Scenes.options(this@SpatialWallpaperService).stillInBatterySaver
            if (on != player.powerSave) event("Battery Saver: ${if (on) "scene kept still" else "motion back"}")
            player.setPowerSave(on)
        }

        /**
         * Scene shuffle (SceneShuffle), when the screen turns off: the engine that draws the
         * lock screen moves on to the next scene and draws it now, unseen, so the lock
         * screen shows it as soon as the screen comes back on. The renderer is freed again
         * a few seconds later, as after any redraw while hidden.
         */
        private fun shuffle() {
            if (isPreview || wallpaperFlags and WallpaperManager.FLAG_LOCK == 0) return
            val scene = runCatching { Scenes.shuffleIfDue(this@SpatialWallpaperService, homeToo = !isLockOnly()) }
                .onFailure { Log.e(TAG, "shuffle failed", it) }.getOrNull() ?: return
            event("shuffled to ${scene.name}")
            followChosenScene()
        }

        private fun updateShown(reason: String) {
            val locked = keyguard.isKeyguardLocked
            val interactive = power.isInteractive
            val show = systemVisible && (isPreview || !isLockOnly() || (locked && interactive))
            if (reason == "SCREEN_ON" || reason == "visibility") scheduleRechecks()
            if (show == shown) return
            event("${if (show) "rendering" else "not rendering"} ($reason: visible $systemVisible, " +
                "keyguard ${if (locked) "locked" else "unlocked"}, ${if (interactive) "interactive" else "not interactive"})")
            shown = show
            if (show) {
                followChosenScene()
                updatePowerSave()  // the option may have changed while hidden
            }
            player.setVisible(show)
        }

        private fun id() = System.identityHashCode(this).toString(16)

        /** Logs an engine event, also to the persistent [EventLog] (not for previews). */
        private fun event(text: String) {
            Log.i(TAG, "engine ${id()}: $text")
            if (!isPreview) EventLog.add(this@SpatialWallpaperService, "engine ${id()}: $text")
        }

        // The keyguard's state can lag a screen or visibility event: check again shortly.
        private val main = android.os.Handler(android.os.Looper.getMainLooper())
        private val recheck = Runnable { updateShown("recheck") }

        private fun scheduleRechecks() {
            main.removeCallbacks(recheck)
            main.postDelayed(recheck, 400)
            main.postDelayed({ updateShown("recheck") }, 1500)
        }

        override fun onVisibilityChanged(visible: Boolean) {
            event("visible $visible (flags $wallpaperFlags${if (isPreview) ", preview" else ""})")
            systemVisible = visible
            updateShown("visibility")
        }

        /** Home-screen paging: xOffset runs 0..1 across the launcher's pages. */
        override fun onOffsetsChanged(xOffset: Float, yOffset: Float, xStep: Float, yStep: Float, xPixels: Int, yPixels: Int) {
            if (verbose) Log.v(TAG, "offsets x=$xOffset step=$xStep")
            if (!player.motionEnabled || xStep <= 0f || xStep >= 1f) return  // single page: nothing to do
            if (player.camera.setPage(2f * xOffset - 1f)) player.requestFrames()
        }

        /** The launcher zooms out (0 none, 1 full) when opening apps or the shade. */
        override fun onZoomChanged(zoom: Float) {
            if (verbose) Log.v(TAG, "zoom $zoom")
            if (player.motionEnabled && player.camera.setZoomOut(zoom)) player.requestFrames()
        }

        override fun onComputeColors(): WallpaperColors? = colors

        /** API 36+: the preview is about to be applied to `which` (home and/or lock). */
        @androidx.annotation.RequiresApi(Build.VERSION_CODES.BAKLAVA)
        override fun onApplyWallpaper(which: Int): WallpaperDescription? {
            val context = this@SpatialWallpaperService
            // What this preview shows is what gets applied: the app's pending choice; else
            // the scene this preview was described with (a recent wallpaper re-applied from
            // the system's picker); else the scene it showed (picked from the system's
            // live-wallpaper list). The last two become the app's choice for `which`.
            val scene = Scenes.commitPendingScene(context, which)?.also { event("pending scene ${it.name} applied to $which") }
                ?: (described ?: player.baseFile)?.takeIf { it.isFile }?.also {
                    Scenes.setChosen(
                        context, it,
                        home = which == 0 || which and WallpaperManager.FLAG_SYSTEM != 0,
                        lock = which and WallpaperManager.FLAG_LOCK != 0,
                    )
                    event("${if (described != null) "described" else "previewed"} scene ${it.name} applied to $which")
                }
                ?: return super.onApplyWallpaper(which).also { event("applied to $which without a scene") }
            return sceneDescription(scene)
        }

        /** Home / lock assignment changed (e.g. the other screen got another wallpaper). */
        override fun onWallpaperFlagsChanged(which: Int) {
            super.onWallpaperFlagsChanged(which)
            if (shown) followChosenScene()
            updateShown("flags")  // home + lock now, or lock only
        }

        override fun onSurfaceDestroyed(holder: SurfaceHolder) {
            event("surface destroyed")
            player.surfaceDestroyed()
        }

        override fun onDestroy() {
            event("destroyed")
            main.removeCallbacksAndMessages(null)
            runCatching { unregisterReceiver(lockEvents) }
            player.quit()
            super.onDestroy()
        }

        /** Material You colours for the screen's crop of the scene. */
        private fun updateColors(scene: SceneGeometry, file: File, width: Int, height: Int) {
            val aspect = width / height.toFloat()
            Thread {
                runCatching {
                    val settings = Scenes.settings(this@SpatialWallpaperService, file)
                    val thumbnail = sceneThumbnail(file, scene, aspect, offsetX = settings.frameX, offsetY = settings.frameY)
                    colors = WallpaperColors.fromBitmap(thumbnail)
                    thumbnail.recycle()
                    notifyColorsChanged()
                }.onFailure { Log.e(TAG, "colours failed", it) }
            }.start()
        }
    }

    /**
     * What the system keeps for a wallpaper instance showing `scene`: its id, a title and
     * the scene's date for the system's wallpaper UI, and the scene's file as content.
     */
    @androidx.annotation.RequiresApi(Build.VERSION_CODES.BAKLAVA)
    private fun sceneDescription(scene: File): WallpaperDescription {
        val date = java.text.DateFormat.getDateInstance(java.text.DateFormat.MEDIUM).format(java.util.Date(scene.lastModified()))
        return WallpaperDescription.Builder()
            .setId(scene.name.substringBefore('.'))
            .setTitle(getString(R.string.app_name))
            .setDescription(listOf<CharSequence>("Spatial scene", date))
            .setContent(android.os.PersistableBundle().apply { putString(KEY_SCENE, scene.path) })
            .build()
    }

    companion object {
        const val TAG = "SpatialWallpaper"
        private const val KEY_SCENE = "scene"  // WallpaperDescription content: the scene's file
    }
}

/** What the render loop should do this vsync ([TiltCamera.step]). */
enum class FrameAction {
    /** The eye is moving but hasn't moved far enough on screen since the last frame. */
    SKIP,
    /** Draw at the motion render scale. */
    MOTION,
    /** The eye has settled: draw one full-resolution frame and stop. */
    FINAL,
    /** Nothing changed: stop without drawing. */
    IDLE,
}

/**
 * Maps device tilt to an eye offset. Tilt is measured against a reference attitude
 * that slowly follows the phone (high-pass), so the scene settles wherever the user
 * holds it; the eye follows its target with a critically damped spring.
 *
 * Rendering is gated by what moves on screen, not by raw tilt (PLAN.md §5.2, power):
 * [configure] gives the scene's pixels per metre of eye motion, a sensor event only
 * asks for frames once the target is [WAKE_PX] from the last drawn view, a frame is only
 * drawn once the eye has moved [STEP_PX] since the last one, and the camera settles
 * (one sharp frame, then nothing) when the remaining motion is below [SETTLE_PX].
 */
class TiltCamera(
    /** Fraction of SHARP's maximum lateral offset reached at full tilt (per scene, Scenes.Settings). */
    var intensity: Float = Scenes.DEFAULT_INTENSITY,
    /** Extra lateral offset (same units) at the first / last launcher page. */
    private val pageAmount: Float = 0.25f,
    /** Fraction of SHARP's maximum medial offset the eye moves back at full launcher zoom. */
    private val dollyAmount: Float = 0.25f,
    /** Tilt (radians) that maps to full offset (per scene: Scenes.Settings.fullTilt). */
    var fullTilt: Float = Scenes.DEFAULT_FULL_TILT,
    /** Seconds for the reference attitude to catch up with the phone (app option). */
    var recentreSeconds: Float = 3f,
    /** Spring angular frequency (1/s). */
    private val stiffness: Float = 12f,
) {
    // Attitudes as unit quaternions (w, x, y, z), device -> world. The reference follows
    // the phone slowly; tilt is the rotation from it to the phone about the phone's own
    // axes. Euler angles (getOrientation) were used before: near upright their roll is
    // ill-defined and flipped by up to 180 degrees, so the eye jumped end to end.
    private val now = FloatArray(4)
    private val ref = FloatArray(4)
    private var hasRef = false
    // On wake the view continues from where it was (in tilt units) and eases back to the
    // centre as the reference would, instead of jumping (see recentre).
    private var holdX = 0f
    private var holdY = 0f
    private var holdPending = false
    /** Flip left-right motion (user option). */
    var reverseX = false
    private var tiltX = 0f
    private var tiltY = 0f
    private var lastSensorNs = 0L
    var eyeX = 0f
        private set
    var eyeY = 0f
        private set
    var eyeZ = 0f
        private set
    private var velX = 0f
    private var velY = 0f
    private var page = 0f
    private var zoomOut = 0f

    // Scene scale (configure): metres of eye offset, and screen px per metre.
    private var maxLateral = 0f
    private var maxMedial = 0f
    private var pxPerMetre = 0f
    private var pxPerMetreZ = 0f

    // The last drawn view; NaN = nothing valid on screen (forces a frame).
    private var drawnX = Float.NaN
    private var drawnY = 0f
    private var drawnZ = 0f
    private var sharpShown = false

    /** Target distance from the drawn view (px) that starts rendering ([WAKE_PX] by default). */
    var wakePx = WAKE_PX

    /** Largest eye offsets reachable, as fractions of SHARP's lateral budget (for overscan). */
    val maxEyeXFraction get() = intensity + pageAmount
    val maxEyeYFraction get() = intensity

    /** Largest dolly back, as a fraction of SHARP's medial budget (for overscan). */
    val maxDollyFraction get() = dollyAmount

    /**
     * Scene and framing: SHARP's motion budget (m) and how far content moves on screen
     * per metre of eye motion, sideways (f * parallax) and in depth (half diagonal / near).
     */
    fun configure(maxLateral: Float, maxMedial: Float, pxPerMetre: Float, pxPerMetreZ: Float) {
        this.maxLateral = maxLateral
        this.maxMedial = maxMedial
        this.pxPerMetre = pxPerMetre
        this.pxPerMetreZ = pxPerMetreZ
    }

    /** The current view must be drawn again (new surface, scene, or visibility). */
    fun invalidate() {
        drawnX = Float.NaN
        sharpShown = false
    }

    /**
     * Restarts the reference at the phone's current attitude (on wake). The view keeps
     * where it was and eases back to the centre, rather than jumping.
     */
    fun recentre() {
        hasRef = false
        holdPending = true
    }

    /**
     * Motion off (Battery Saver, "Remove animations"): the target goes to the centre view,
     * with no tilt, page or zoom left in it; the eye eases there on the next frames.
     */
    fun centre() {
        tiltX = 0f; tiltY = 0f
        holdX = 0f; holdY = 0f; holdPending = false
        manualX = 0f; manualY = 0f
        page = 0f
        zoomOut = 0f
        hasRef = false
    }

    /** Launcher page position, -1 (first) to 1 (last); returns true if frames are needed. */
    fun setPage(position: Float): Boolean {
        page = position.coerceIn(-1f, 1f)
        return targetMoved()
    }

    /** Launcher zoom-out, 0 to 1; returns true if frames are needed. */
    fun setZoomOut(amount: Float): Boolean {
        zoomOut = amount.coerceIn(0f, 1f)
        return targetMoved()
    }

    /** Returns true if the target moved far enough on screen to need frames. */
    fun onRotationVector(values: FloatArray): Boolean {
        SensorManager.getQuaternionFromVector(now, values)
        val t = System.nanoTime()
        val dt = if (lastSensorNs == 0L) 0f else ((t - lastSensorNs) / 1e9f).coerceIn(0f, 0.2f)
        lastSensorNs = t
        val k = 1f - exp(-dt / recentreSeconds)
        if (!hasRef) {
            now.copyInto(ref)
            hasRef = true
            if (holdPending) {
                // Keep the current view: express the eye's offset in tilt units.
                holdPending = false
                val scale = intensity * maxLateral
                holdX = if (scale > 0f) ((eyeX / maxLateral.coerceAtLeast(1e-6f) - page * pageAmount) / intensity) else 0f
                holdY = if (scale > 0f) eyeY / scale else 0f
            }
        } else {
            // The reference drifts towards the phone (normalised lerp, same hemisphere).
            val sign = if (dot(ref, now) < 0f) -1f else 1f
            for (i in 0 until 4) ref[i] += (sign * now[i] - ref[i]) * k
            normalise(ref)
        }
        holdX *= 1f - k
        holdY *= 1f - k
        // rel = conj(ref) * now: the rotation from the reference to the phone, in the
        // phone's frame; for the small tilts used here, its vector part times 2 is the
        // rotation vector (x: about the screen's horizontal axis, y: its vertical axis).
        val rw = ref[0]; val rx = -ref[1]; val ry = -ref[2]; val rz = -ref[3]
        val nw = now[0]; val nx = now[1]; val ny = now[2]; val nz = now[3]
        var w = rw * nw - rx * nx - ry * ny - rz * nz
        var x = rw * nx + rx * nw + ry * nz - rz * ny
        var y = rw * ny - rx * nz + ry * nw + rz * nx
        if (w < 0f) { w = -w; x = -x; y = -y }
        val half = 2f * atan2(sqrt(x * x + y * y), w) / sqrt(x * x + y * y).coerceAtLeast(1e-9f)
        val omegaX = x * half  // rotation about the screen's horizontal axis (rad)
        val omegaY = y * half  // rotation about the screen's vertical axis (rad)
        // Same directions as the Euler version had where it worked (flat: roll = wy,
        // pitch = -wx).
        val raw = omegaY / fullTilt * (if (reverseX) -1f else 1f)
        tiltX = (raw + holdX).coerceIn(-1f, 1f)
        tiltY = (-omegaX / fullTilt + holdY).coerceIn(-1f, 1f)
        return targetMoved()
    }

    private fun dot(a: FloatArray, b: FloatArray) = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]

    private fun normalise(q: FloatArray) {
        val n = sqrt(dot(q, q)).coerceAtLeast(1e-9f)
        for (i in 0 until 4) q[i] /= n
    }

    // Tilt added by hand (the editor's drag-to-tilt and its reveal sweep), in tilt units.
    private var manualX = 0f
    private var manualY = 0f

    /** Adds a tilt by hand (-1..1 per axis, like the phone's); returns true if frames are needed. */
    fun setManual(x: Float, y: Float): Boolean {
        manualX = x
        manualY = y
        return targetMoved()
    }

    private fun targetX() = ((tiltX + manualX).coerceIn(-1f, 1f) * intensity + page * pageAmount) * maxLateral
    private fun targetY() = (tiltY + manualY).coerceIn(-1f, 1f) * intensity * maxLateral
    // The launcher already animates its zoom, so the dolly follows it directly.
    private fun targetZ() = -zoomOut * dollyAmount * maxMedial

    /** On-screen distance (px) between two eye positions. */
    private fun px(ax: Float, ay: Float, az: Float, bx: Float, by: Float, bz: Float) =
        hypot(ax - bx, ay - by) * pxPerMetre + abs(az - bz) * pxPerMetreZ

    private fun targetMoved(): Boolean =
        drawnX.isNaN() || px(targetX(), targetY(), targetZ(), drawnX, drawnY, drawnZ) >= wakePx

    /** Advances the spring by dt seconds and says what to draw. */
    fun step(dt: Float): FrameAction {
        val tx = targetX()
        val ty = targetY()
        eyeZ = targetZ()
        // Critically damped spring (semi-implicit Euler), in substeps of at most 1/240 s:
        // one step per frame diverges once stiffness * dt nears 1 (a slow frame, 80+ ms at
        // stiffness 12), and the eye swung metres back and forth after a slow wake.
        val steps = ceil(dt / MAX_STEP_S).toInt().coerceAtLeast(1)
        val h = dt / steps
        repeat(steps) {
            velX += (stiffness * stiffness * (tx - eyeX) - 2f * stiffness * velX) * h
            velY += (stiffness * stiffness * (ty - eyeY) - 2f * stiffness * velY) * h
            eyeX += velX * h
            eyeY += velY * h
        }
        val remaining = px(tx, ty, eyeZ, eyeX, eyeY, eyeZ)
        val speed = hypot(velX, velY) * pxPerMetre  // px/s
        if (remaining < SETTLE_PX && speed < SETTLE_SPEED) {
            eyeX = tx
            eyeY = ty
            velX = 0f
            velY = 0f
            val stale = drawnX.isNaN() || px(eyeX, eyeY, eyeZ, drawnX, drawnY, drawnZ) > 0f
            return if (stale || !sharpShown) FrameAction.FINAL else FrameAction.IDLE
        }
        val moved = drawnX.isNaN() || px(eyeX, eyeY, eyeZ, drawnX, drawnY, drawnZ) >= STEP_PX
        return if (moved) FrameAction.MOTION else FrameAction.SKIP
    }

    /** Records the view just drawn (sharp = full resolution). */
    fun markDrawn(sharp: Boolean) {
        drawnX = eyeX
        drawnY = eyeY
        drawnZ = eyeZ
        sharpShown = sharp
    }

    companion object {
        /** Target distance from the drawn view (px) that starts rendering. */
        const val WAKE_PX = 1.0f
        /** Eye motion since the last frame (px) worth a new frame. */
        const val STEP_PX = 0.5f
        /** Remaining motion (px) and speed (px/s) below which the camera settles. */
        const val SETTLE_PX = 0.25f
        const val SETTLE_SPEED = 3f
        /** Longest integration step of the eye's spring (s). */
        const val MAX_STEP_S = 1f / 240f
    }
}
