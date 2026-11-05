package dev.spatialwallpaper.wallpaper

import android.app.WallpaperColors
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.provider.Settings
import android.service.wallpaper.WallpaperService
import android.util.Log
import android.view.SurfaceHolder
import java.io.File
import kotlin.math.abs
import kotlin.math.exp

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
        private var sceneFile = Scenes.wallpaperScene(this@SpatialWallpaperService)
        private var surfaceWidth = 0
        private var surfaceHeight = 0
        private val camera = TiltCamera()
        private val gpuMs = ArrayList<Double>()
        private var lastFrameNs = 0L
        private var geometry: SceneGeometry? = null
        private var edges: EdgeDepths? = null
        @Volatile private var colors: WallpaperColors? = null
        @Volatile private var zoom = 1f
        // Render scale while the eye moves; the frame where it settles renders at 1.0, so
        // the still wallpaper (what is on screen most of the time) is full quality.
        @Volatile private var motionScale = 1f
        // adb shell setprop log.tag.SpatialWallpaper VERBOSE (read once per engine)
        private val verbose = Log.isLoggable(TAG, Log.VERBOSE)

        // "Remove animations" (animator duration scale 0): keep the scene still.
        private val motionEnabled
            get() = Settings.Global.getFloat(contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) > 0f

        private val render = RenderThread(
            scenePath = sceneFile.path,
            onFrame = { renderer, frameTimeNanos ->
                val dt = if (lastFrameNs == 0L) 1f / 60f else ((frameTimeNanos - lastFrameNs) / 1e9f).coerceIn(0f, 0.1f)
                lastFrameNs = frameTimeNanos
                val moving = camera.step(dt, renderer.scene.maxLateral, renderer.scene.maxMedial)
                renderer.setRenderScale(if (moving) motionScale else 1f)
                renderer.draw(camera.eyeX, camera.eyeY, camera.eyeZ, zoom)
                if (renderer.lastGpuMs >= 0) gpuMs.add(renderer.lastGpuMs)
                if (gpuMs.size == 300) {
                    val sorted = gpuMs.sorted()
                    Log.i(TAG, "gpu ms/frame over 300 frames: mean %.2f p50 %.2f p95 %.2f".format(
                        gpuMs.average(), sorted[150], sorted[285]))
                    gpuMs.clear()
                }
                if (!moving) lastFrameNs = 0L
                moving  // render on demand: stop when the eye has settled
            },
            onError = { Log.e(TAG, "render failed", it) },
        )

        override fun onCreate(surfaceHolder: SurfaceHolder) {
            super.onCreate(surfaceHolder)
            setOffsetNotificationsEnabled(true)
            loadSceneInfo()
        }

        /** Header and border depths of [sceneFile], for framing. */
        private fun loadSceneInfo() {
            geometry = null
            edges = null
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
            val chosen = Scenes.wallpaperScene(this@SpatialWallpaperService)
            if (chosen == sceneFile) return
            sceneFile = chosen
            loadSceneInfo()
            val surface = surfaceHolder.surface
            if (surface.isValid) render.setScene(chosen.path, surface)
            if (surfaceWidth > 0) updateFraming(surfaceWidth, surfaceHeight)
        }

        override fun onSurfaceCreated(holder: SurfaceHolder) {
            render.surfaceCreated(holder.surface)
            render.requestFrames()  // first frame
        }

        override fun onSurfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
            surfaceWidth = width
            surfaceHeight = height
            render.surfaceChanged(holder.surface)
            updateFraming(width, height)
            render.requestFrames()
        }

        override fun onSurfaceRedrawNeeded(holder: SurfaceHolder) {
            render.requestFrames()
        }

        override fun onVisibilityChanged(visible: Boolean) {
            if (visible) {
                followChosenScene()
                camera.recentre()
                if (motionEnabled) sensors.registerListener(this, rotation, SensorManager.SENSOR_DELAY_GAME)
                render.requestFrames()
            } else {
                sensors.unregisterListener(this)
                render.stopFrames()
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
            val scale = renderScaleFor(scene, width, height, z)
            motionScale = scale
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
    }
}

/**
 * Maps device tilt to an eye offset. Tilt is measured against a reference attitude
 * that slowly follows the phone (high-pass), so the scene settles wherever the user
 * holds it; the eye follows its target with a critically damped spring.
 */
class TiltCamera(
    /** Fraction of SHARP's maximum lateral offset reached at full tilt (PLAN: 3-5% of 8%). */
    private val intensity: Float = 0.5f,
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
    private var page = 0f
    private var zoomOut = 0f

    /** Largest eye offsets reachable, as fractions of SHARP's lateral budget (for overscan). */
    val maxEyeXFraction get() = intensity + pageAmount
    val maxEyeYFraction get() = intensity

    /** Largest dolly back, as a fraction of SHARP's medial budget (for overscan). */
    val maxDollyFraction get() = dollyAmount

    /** Launcher page position, -1 (first) to 1 (last); returns true if it changed. */
    fun setPage(position: Float): Boolean {
        val p = position.coerceIn(-1f, 1f)
        val changed = abs(p - page) > 1e-4f
        page = p
        return changed
    }

    /** Launcher zoom-out, 0 to 1; returns true if it changed. */
    fun setZoomOut(amount: Float): Boolean {
        val z = amount.coerceIn(0f, 1f)
        val changed = abs(z - zoomOut) > 1e-4f
        zoomOut = z
        return changed
    }
    private var velX = 0f
    private var velY = 0f

    fun recentre() {
        refPitch = Float.NaN
    }

    /** Returns true if the target moved enough to need frames. */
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
        val newX = ((roll - refRoll) / fullTilt).coerceIn(-1f, 1f)
        val newY = ((pitch - refPitch) / fullTilt).coerceIn(-1f, 1f)
        val changed = abs(newX - tiltX) + abs(newY - tiltY) > 1e-3f
        tiltX = newX
        tiltY = newY
        return changed
    }

    /** Advances the spring by dt seconds; returns true while the eye is still moving. */
    fun step(dt: Float, maxLateral: Float, maxMedial: Float): Boolean {
        val targetX = (tiltX * intensity + page * pageAmount) * maxLateral
        val targetY = tiltY * intensity * maxLateral
        // The launcher already animates its zoom, so the dolly follows it directly.
        eyeZ = -zoomOut * dollyAmount * maxMedial
        // Critically damped spring (semi-implicit Euler).
        velX += (stiffness * stiffness * (targetX - eyeX) - 2f * stiffness * velX) * dt
        velY += (stiffness * stiffness * (targetY - eyeY) - 2f * stiffness * velY) * dt
        eyeX += velX * dt
        eyeY += velY * dt
        val settled = abs(targetX - eyeX) + abs(targetY - eyeY) < 1e-5f * maxLateral.coerceAtLeast(1e-3f) * 100f &&
            abs(velX) + abs(velY) < 1e-4f
        return !settled
    }
}
