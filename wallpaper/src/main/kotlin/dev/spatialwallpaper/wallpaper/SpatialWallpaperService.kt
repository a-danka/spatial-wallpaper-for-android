package dev.spatialwallpaper.wallpaper

import android.app.WallpaperColors
import android.app.WallpaperManager
import android.app.wallpaper.WallpaperDescription
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.SystemClock
import android.provider.Settings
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

    inner class SpatialEngine : Engine(), SensorEventListener {
        private val sensors = getSystemService(SensorManager::class.java)
        private val rotation = sensors.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
        // The scene chosen in the app (Scenes); re-read whenever the wallpaper is shown.
        // The system preview shows a pending choice; the real wallpaper the committed one.
        private lateinit var sceneFile: File
        private var sceneStamp = 0L  // its mtime: a refit rewrites the file in place
        private var surfaceWidth = 0
        private var surfaceHeight = 0
        private val camera = TiltCamera()
        private val gpuMs = ArrayList<Double>()
        private var lastFrameNs = 0L
        private var geometry: SceneGeometry? = null
        private var edges: EdgeDepths? = null
        @Volatile private var colors: WallpaperColors? = null
        @Volatile private var zoom = 1f
        // Render scale while the eye moves; the frame where it settles renders at 1.0.
        // Full resolution in motion too: at the detail-based scale (0.41 on a 12 MP photo)
        // the user saw distracting artefacts while tilting, and prefers quality to battery.
        @Volatile private var motionScale = MOTION_SCALE
        private var detailScale = MOTION_SCALE  // renderScaleFor: the battery saver's motion scale
        // adb shell setprop log.tag.SpatialWallpaper VERBOSE (read once per engine)
        private val verbose = Log.isLoggable(TAG, Log.VERBOSE)

        // "Remove animations" (animator duration scale 0): keep the scene still.
        private val motionEnabled
            get() = Settings.Global.getFloat(contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) > 0f

        // Duty cycle while visible (logged when hidden): what the battery pays for.
        private var visibleSinceMs = 0L
        private var motionFrames = 0
        private var finalFrames = 0
        private var lastDrawNs = 0L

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

        private val render = RenderThread(
            scenePath = "",  // set in onCreate, once isPreview is known
            onFrame = { renderer, frameTimeNanos ->
                val dt = if (lastFrameNs == 0L) 1f / 60f else ((frameTimeNanos - lastFrameNs) / 1e9f).coerceIn(0f, 0.1f)
                lastFrameNs = frameTimeNanos
                when (camera.step(dt)) {
                    FrameAction.MOTION -> {
                        // Motion frames at most 30 per second, whatever the display rate.
                        if (frameTimeNanos - lastDrawNs >= MIN_MOTION_FRAME_NS) {
                            renderer.setRenderScale(motionScale)
                            renderer.draw(camera.eyeX, camera.eyeY, camera.eyeZ, zoom)
                            camera.markDrawn(sharp = false)
                            lastDrawNs = frameTimeNanos
                            motionFrames++
                            logGpu(renderer.lastGpuMs)
                        }
                        true
                    }
                    FrameAction.SKIP -> true
                    FrameAction.FINAL -> {
                        renderer.setRenderScale(1f)
                        renderer.draw(camera.eyeX, camera.eyeY, camera.eyeZ, zoom)
                        camera.markDrawn(sharp = true)
                        finalFrames++
                        lastFrameNs = 0L
                        false  // settled: render on demand
                    }
                    FrameAction.IDLE -> {
                        lastFrameNs = 0L
                        false
                    }
                }
            },
            onError = { Log.e(TAG, "render failed", it) },
        )

        override fun onCreate(surfaceHolder: SurfaceHolder) {
            super.onCreate(surfaceHolder)
            setOffsetNotificationsEnabled(true)
            // API 35: the system creates a non-preview engine when the user confirms in its
            // preview, with flags for the chosen screens. (API 36+ commits in onApplyWallpaper.)
            if (!isPreview && Scenes.commitPending(this@SpatialWallpaperService, wallpaperFlags)) {
                Log.i(TAG, "pending scene committed for flags $wallpaperFlags")
            }
            sceneFile = chosenScene()
            render.setScenePath(sceneFile.path)
            loadSceneInfo()
        }

        /** Header and border depths of [sceneFile], for framing. */
        private fun loadSceneInfo() {
            geometry = null
            edges = null
            sceneStamp = sceneFile.lastModified()
            camera.intensity = Scenes.settings(this@SpatialWallpaperService, sceneFile).intensity
            runCatching {
                val scene = readSceneGeometry(sceneFile)
                // A cropped scene has lost its border splats: use the depths stored before.
                edges = scene.storedEdges ?: edgeDepths(sceneFile, scene)
                geometry = scene
                Log.i(TAG, "scene ${sceneFile.name}: edges $edges")
            }.onFailure { Log.e(TAG, "no scene", it) }
        }

        /** Switches to the app's chosen scene if it changed while we weren't looking. */
        private fun followChosenScene() {
            val chosen = chosenScene()
            if (chosen == sceneFile && chosen.lastModified() == sceneStamp) return
            sceneFile = chosen
            loadSceneInfo()
            val surface = surfaceHolder.surface
            if (surface.isValid) render.setScene(chosen.path, surface)
            if (surfaceWidth > 0) updateFraming(surfaceWidth, surfaceHeight)
            camera.invalidate()
        }

        override fun onSurfaceCreated(holder: SurfaceHolder) {
            render.surfaceCreated(holder.surface)
            camera.invalidate()
            render.requestFrames()  // first frame
        }

        private fun logGpu(ms: Double) {
            if (ms >= 0) gpuMs.add(ms)
            if (gpuMs.size == 300) {
                val sorted = gpuMs.sorted()
                Log.i(TAG, "gpu ms/frame over 300 frames: mean %.2f p50 %.2f p95 %.2f".format(
                    gpuMs.average(), sorted[150], sorted[285]))
                gpuMs.clear()
            }
        }

        override fun onSurfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
            surfaceWidth = width
            surfaceHeight = height
            render.surfaceChanged(holder.surface)
            updateFraming(width, height)
            camera.invalidate()
            render.requestFrames()
        }

        override fun onSurfaceRedrawNeeded(holder: SurfaceHolder) {
            camera.invalidate()
            render.requestFrames()
        }

        override fun onVisibilityChanged(visible: Boolean) {
            if (visible) {
                applyOptions()
                followChosenScene()
                camera.recentre()
                if (motionEnabled) sensors.registerListener(this, rotation, SensorManager.SENSOR_DELAY_GAME)
                visibleSinceMs = SystemClock.elapsedRealtime()
                render.requestFrames()
            } else {
                sensors.unregisterListener(this)
                render.stopFrames()
                logDuty()
            }
        }

        /** Home-screen paging: xOffset runs 0..1 across the launcher's pages. */
        override fun onOffsetsChanged(xOffset: Float, yOffset: Float, xStep: Float, yStep: Float, xPixels: Int, yPixels: Int) {
            if (verbose) Log.v(TAG, "offsets x=$xOffset step=$xStep")
            if (!motionEnabled || xStep <= 0f || xStep >= 1f) return  // single page: nothing to do
            if (camera.setPage(2f * xOffset - 1f)) render.requestFrames()
        }

        /** The launcher zooms out (0 none, 1 full) when opening apps or the shade. */
        override fun onZoomChanged(zoom: Float) {
            if (verbose) Log.v(TAG, "zoom $zoom")
            if (motionEnabled && camera.setZoomOut(zoom)) render.requestFrames()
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

        /** The app's battery-saver and steady-hands options (read whenever we're shown). */
        private fun applyOptions() {
            val options = Scenes.options(this@SpatialWallpaperService)
            motionScale = if (options.batterySaver) detailScale else MOTION_SCALE
            camera.wakePx = if (options.steadyHands) STEADY_WAKE_PX else TiltCamera.WAKE_PX
        }

        private fun logDuty() {
            if (visibleSinceMs == 0L) return
            val seconds = (SystemClock.elapsedRealtime() - visibleSinceMs) / 1000.0
            visibleSinceMs = 0L
            Log.i(TAG, "duty: %d motion + %d still frames in %.1f s visible (%.1f frames/s)".format(
                motionFrames, finalFrames, seconds, (motionFrames + finalFrames) / seconds.coerceAtLeast(0.001)))
            motionFrames = 0
            finalFrames = 0
        }

        override fun onSurfaceDestroyed(holder: SurfaceHolder) {
            sensors.unregisterListener(this)
            render.surfaceDestroyed()
        }

        override fun onDestroy() {
            render.quit()
            super.onDestroy()
        }

        override fun onSensorChanged(event: SensorEvent) {
            if (camera.onRotationVector(event.values)) render.requestFrames()
        }

        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

        /** Overscan for this surface size, and Material You colours for its crop. */
        private fun updateFraming(width: Int, height: Int) {
            val scene = geometry ?: return
            val file = sceneFile
            val z = overscanZoom(
                scene, edges ?: return, width, height,
                maxEyeX = camera.maxEyeXFraction * scene.maxLateral,
                maxEyeY = camera.maxEyeYFraction * scene.maxLateral,
                maxDollyBack = camera.maxDollyFraction * scene.maxMedial,
            )
            zoom = z
            val scale = renderScaleFor(scene, width, height, z)  // what pruning evaluates at
            detailScale = scale
            applyOptions()
            // Screen px per metre of eye motion: sideways f * parallax of the nearest or
            // farthest content; in depth, the half diagonal shrinking at the near depth.
            val cover = maxOf(width / scene.width.toFloat(), height / scene.height.toFloat())
            val parallax = maxOf(1f / scene.depthNear - 1f / scene.focus, 1f / scene.focus - 1f / scene.depthFar)
            camera.configure(
                scene.maxLateral, scene.maxMedial,
                pxPerMetre = scene.focalPx * cover * z * parallax,
                pxPerMetreZ = 0.5f * hypot(width.toFloat(), height.toFloat()) / scene.depthNear,
            )
            Log.i(TAG, "surface ${width}x$height: overscan zoom %.3f, render scale %.2f".format(z, scale))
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
        /** At most 30 motion frames per second (just under 1/30 s, for vsync jitter). */
        const val MIN_MOTION_FRAME_NS = 31_000_000L
        /** Render scale while moving (1 = full resolution; see motionScale). */
        const val MOTION_SCALE = 1f
        /** Wake threshold (px) with "Ignore small hand movements". */
        const val STEADY_WAKE_PX = 4f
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
