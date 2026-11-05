package dev.spatialwallpaper.wallpaper

import android.app.WallpaperColors
import android.app.WallpaperManager
import android.app.wallpaper.WallpaperDescription
import android.hardware.SensorManager
import android.service.wallpaper.WallpaperService
import android.util.Log
import android.view.SurfaceHolder
import java.io.File
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot

/**
 * Spatial wallpaper (PLAN.md §5): draws the scene chosen in [MainActivity] (see
 * [Scenes.wallpaperScene]) and moves the eye with
 * the phone's tilt (§5.3), the launcher's page offset and its zoom (as a dolly back).
 * The focal length is overscanned so no reachable eye shows the scene's edge. Renders
 * only while the eye moves; logs GPU time per frame under "SpatialWallpaper".
 */
class SpatialWallpaperService : WallpaperService() {
    override fun onCreateEngine(): Engine = SpatialEngine()

    inner class SpatialEngine : Engine() {
        // Scene, framing, tilt camera and render loop (shared with the app's preview).
        private val player = ScenePlayer(this@SpatialWallpaperService, TAG)
        @Volatile private var colors: WallpaperColors? = null
        // adb shell setprop log.tag.SpatialWallpaper VERBOSE (read once per engine)
        private val verbose = Log.isLoggable(TAG, Log.VERBOSE)

        /** The system preview shows a pending choice; the real wallpaper the committed one. */
        private fun chosenScene(): File = if (isPreview) {
            Scenes.previewScene(this@SpatialWallpaperService)
        } else {
            Scenes.wallpaperScene(this@SpatialWallpaperService, lock = isLockOnly())
        }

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
            player.setScene(chosenScene(), null)
        }

        /** Switches to the app's chosen scene if it changed (or was refitted) meanwhile. */
        private fun followChosenScene() {
            val chosen = chosenScene()
            if (player.isStale(chosen)) player.setScene(chosen, surfaceHolder.surface)
        }

        override fun onSurfaceCreated(holder: SurfaceHolder) = player.surfaceCreated(holder.surface)

        override fun onSurfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) =
            player.surfaceChanged(holder.surface, width, height)

        override fun onSurfaceRedrawNeeded(holder: SurfaceHolder) = player.redraw()

        override fun onVisibilityChanged(visible: Boolean) {
            if (visible) followChosenScene()
            player.setVisible(visible)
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
        override fun onApplyWallpaper(which: Int): WallpaperDescription? {
            if (Scenes.commitPending(this@SpatialWallpaperService, which)) Log.i(TAG, "pending scene applied to $which")
            return super.onApplyWallpaper(which)
        }

        /** Home / lock assignment changed (e.g. the other screen got another wallpaper). */
        override fun onWallpaperFlagsChanged(which: Int) {
            super.onWallpaperFlagsChanged(which)
            if (isVisible) followChosenScene()
        }

        override fun onSurfaceDestroyed(holder: SurfaceHolder) = player.surfaceDestroyed()

        override fun onDestroy() {
            player.quit()
            super.onDestroy()
        }

        /** Material You colours for the screen's crop of the scene. */
        private fun updateColors(scene: SceneGeometry, file: File, width: Int, height: Int) {
            val aspect = width / height.toFloat()
            Thread {
                runCatching {
                    val thumbnail = sceneThumbnail(file, scene, aspect)
                    colors = WallpaperColors.fromBitmap(thumbnail)
                    thumbnail.recycle()
                    notifyColorsChanged()
                }.onFailure { Log.e(TAG, "colours failed", it) }
            }.start()
        }
    }

    companion object {
        const val TAG = "SpatialWallpaper"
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
    /** Tilt (radians) that maps to full offset. */
    private val fullTilt: Float = 0.35f,
    /** Seconds for the reference attitude to catch up with the phone. */
    private val recentreSeconds: Float = 3f,
    /** Spring angular frequency (1/s). */
    private val stiffness: Float = 12f,
) {
    private val matrix = FloatArray(9)
    private val angles = FloatArray(3)
    private var refPitch = Float.NaN
    private var refRoll = 0f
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

    fun recentre() {
        refPitch = Float.NaN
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
        SensorManager.getRotationMatrixFromVector(matrix, values)
        SensorManager.getOrientation(matrix, angles)
        val pitch = angles[1]
        val roll = angles[2]
        val now = System.nanoTime()
        if (refPitch.isNaN()) {
            refPitch = pitch
            refRoll = roll
        } else {
            val dt = ((now - lastSensorNs) / 1e9f).coerceIn(0f, 0.2f)
            val k = 1f - exp(-dt / recentreSeconds)
            refPitch += (pitch - refPitch) * k
            refRoll += (roll - refRoll) * k
        }
        lastSensorNs = now
        tiltX = ((roll - refRoll) / fullTilt).coerceIn(-1f, 1f)
        tiltY = ((pitch - refPitch) / fullTilt).coerceIn(-1f, 1f)
        return targetMoved()
    }

    private fun targetX() = (tiltX * intensity + page * pageAmount) * maxLateral
    private fun targetY() = tiltY * intensity * maxLateral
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
        // Critically damped spring (semi-implicit Euler).
        velX += (stiffness * stiffness * (tx - eyeX) - 2f * stiffness * velX) * dt
        velY += (stiffness * stiffness * (ty - eyeY) - 2f * stiffness * velY) * dt
        eyeX += velX * dt
        eyeY += velY * dt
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
    }
}
