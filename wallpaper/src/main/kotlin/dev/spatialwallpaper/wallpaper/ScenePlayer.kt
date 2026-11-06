package dev.spatialwallpaper.wallpaper

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.Settings
import android.util.Log
import android.view.Surface
import java.io.File
import kotlin.math.hypot

/**
 * A scene on a surface, moved by the phone's tilt: the part of the wallpaper engine that
 * isn't wallpaper-specific, shared by [SpatialWallpaperService] and the app's
 * [ScenePreviewActivity], so the preview is exactly what the wallpaper shows.
 *
 * Owns the scene's framing (overscan, render scale, pixels per metre of eye motion), the
 * [TiltCamera] and sensors, and the render loop: motion frames at most 30 per second, one
 * full-resolution frame when the eye settles, nothing while still (PLAN.md §5.2).
 * Call from the main thread.
 */
class ScenePlayer(private val context: Context, private val tag: String) : SensorEventListener {
    val camera = TiltCamera()
    private val sensors = context.getSystemService(SensorManager::class.java)
    private val rotation = sensors.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)

    // The scene chosen (base) and the file shown: the base, or its fit for this screen's
    // shape (Scenes.variantFile) on an unfolded foldable, a tablet or another display size.
    private var baseFile: File? = null
    private var baseStamp = 0L  // its mtime: a refit rewrites the file in place
    var sceneFile: File? = null
        private set
    private var lastSurface: Surface? = null
    @Volatile private var fitting: File? = null  // variant being fitted in the background
    private val main = Handler(Looper.getMainLooper())
    var geometry: SceneGeometry? = null
        private set
    private var edges: EdgeDepths? = null
    private var surfaceWidth = 0
    private var surfaceHeight = 0
    @Volatile private var zoom = 1f
    private var frameX = 0f  // framing offset (source px), per scene
    private var frameY = 0f
    @Volatile private var drawFrameX = 0f  // ... clamped to this screen's slack
    @Volatile private var drawFrameY = 0f
    // Render scale while the eye moves; the frame where it settles renders at 1.0.
    // Full resolution in motion too unless the battery saver is on: at the detail-based
    // scale (0.41 on a 12 MP photo) the user saw distracting artefacts while tilting.
    @Volatile private var motionScale = MOTION_SCALE
    private var detailScale = MOTION_SCALE  // renderScaleFor: the battery saver's motion scale

    /** Called after the framing changes (scene or surface), e.g. for wallpaper colours. */
    var onFraming: ((scene: SceneGeometry, file: File, width: Int, height: Int) -> Unit)? = null

    // "Remove animations" (animator duration scale 0): keep the scene still.
    val motionEnabled
        get() = Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) > 0f

    // Duty cycle while visible (logged when hidden): what the battery pays for.
    private var visibleSinceMs = 0L
    private var motionFrames = 0
    private var finalFrames = 0
    private var lastDrawNs = 0L
    private var lastFrameNs = 0L
    private val gpuMs = ArrayList<Double>()
    private var yieldLogged = false

    private fun yielding() = exclusive.let { it != null && it !== this }

    /** While on, other players in this process (the wallpaper engines) don't render. */
    fun setExclusive(on: Boolean) {
        if (on) exclusive = this else if (exclusive === this) exclusive = null
    }

    private val render = RenderThread(
        scenePath = "",
        onFrame = onFrame@{ renderer, frameTimeNanos ->
            // The app's full-screen preview is up: leave the GPU to it. (A lock-screen
            // engine was once seen rendering behind it, and both stuttered.)
            if (yielding()) {
                if (!yieldLogged) Log.w(tag, "rendering paused: the app's preview is in front")
                yieldLogged = true
                lastFrameNs = 0L
                return@onFrame false
            }
            yieldLogged = false
            val dt = if (lastFrameNs == 0L) 1f / 60f else ((frameTimeNanos - lastFrameNs) / 1e9f).coerceIn(0f, 0.1f)
            lastFrameNs = frameTimeNanos
            when (camera.step(dt)) {
                FrameAction.MOTION -> {
                    // Motion frames at most 30 per second, whatever the display rate.
                    if (frameTimeNanos - lastDrawNs >= MIN_MOTION_FRAME_NS) {
                        renderer.setRenderScale(motionScale)
                        renderer.setFrameOffset(drawFrameX, drawFrameY)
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
                    renderer.setFrameOffset(drawFrameX, drawFrameY)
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
        onError = { Log.e(tag, "render failed", it) },
    )

    /** True if `file` is not the chosen scene, or was rewritten since (a refit). */
    fun isStale(file: File) = file != baseFile || file.lastModified() != baseStamp

    /** Chooses scene `file`; renders it (or its fit for this screen's shape) on `surface` if valid. */
    fun setScene(file: File, surface: Surface?) {
        baseFile = file
        baseStamp = file.lastModified()
        if (surface != null) lastSurface = surface
        display(file, surface)
        if (surfaceWidth > 0) checkShape(surfaceWidth, surfaceHeight)
    }

    /** Loads `file` (header, border depths, per-scene settings); renders it on `surface` if valid. */
    private fun display(file: File, surface: Surface?) {
        sceneFile = file
        geometry = null
        edges = null
        val settings = Scenes.settings(context, file)
        camera.intensity = settings.intensity
        frameX = settings.frameX
        frameY = settings.frameY
        runCatching {
            val scene = readSceneGeometry(file)
            // A cropped scene has lost its border splats: use the depths stored before.
            edges = scene.storedEdges ?: edgeDepths(file, scene)
            geometry = scene
            Log.i(tag, "scene ${file.name}: edges $edges")
        }.onFailure { Log.e(tag, "no scene", it) }
        if (surface != null && surface.isValid) render.setScene(file.path, surface) else render.setScenePath(file.path)
        if (surfaceWidth > 0) updateFraming(surfaceWidth, surfaceHeight)
        camera.invalidate()
        render.requestFrames()
    }

    fun surfaceCreated(surface: Surface) {
        lastSurface = surface
        render.surfaceCreated(surface)
        camera.invalidate()
        render.requestFrames()
    }

    fun surfaceChanged(surface: Surface, width: Int, height: Int) {
        surfaceWidth = width
        surfaceHeight = height
        lastSurface = surface
        render.surfaceChanged(surface)
        updateFraming(width, height)
        camera.invalidate()
        render.requestFrames()
        checkShape(width, height)
    }

    /**
     * Each fit is pruned and cropped for one screen shape. On another one (more than 2%
     * off in aspect) show the fit for this shape, or make it from the unpruned copy in
     * the background (about 6 s) and switch to it; meanwhile the existing fit is shown.
     */
    private fun checkShape(width: Int, height: Int) {
        val base = baseFile ?: return
        val settings = Scenes.settings(context, base)
        val sameShape = settings.fitW <= 0 ||
            kotlin.math.abs((width.toFloat() / height) / (settings.fitW.toFloat() / settings.fitH) - 1f) < 0.02f
        val want = if (sameShape) base else Scenes.variantFile(context, base, width, height)
        if (want == base || (want.isFile && want.lastModified() >= base.lastModified())) {
            if (want != sceneFile) display(want, lastSurface)
            return
        }
        if (fitting == want) return
        val full = Scenes.fullOf(context, base) ?: return
        fitting = want
        Log.i(tag, "screen ${width}x$height differs from the fit (${settings.fitW}x${settings.fitH}): fitting ${want.name}")
        Thread({
            val ok = runCatching {
                ScenePrep.prepare(
                    full, want, width, height,
                    intensity = settings.intensity, focus = settings.focus,
                    offsetX = settings.frameX, offsetY = settings.frameY,
                )
            }.onFailure { Log.e(tag, "variant fit failed", it) }.isSuccess
            main.post {
                fitting = null
                if (ok && baseFile == base && surfaceWidth == width && surfaceHeight == height) display(want, lastSurface)
            }
        }, "variant-fit").start()
    }

    fun redraw() {
        camera.invalidate()
        render.requestFrames()
    }

    fun requestFrames() = render.requestFrames()

    /** Shown: options, re-centred tilt, sensors on. Hidden: sensors and frames off. */
    fun setVisible(visible: Boolean) {
        if (visible) {
            applyOptions()
            camera.recentre()
            if (motionEnabled) sensors.registerListener(this, rotation, SensorManager.SENSOR_DELAY_GAME)
            visibleSinceMs = SystemClock.elapsedRealtime()
            gpuMs.clear()  // per visible session, so a report never spans hidden time
            render.requestFrames()
        } else {
            sensors.unregisterListener(this)
            render.stopFrames()
            logDuty()
        }
    }

    fun surfaceDestroyed() {
        sensors.unregisterListener(this)
        render.surfaceDestroyed()
    }

    fun quit() = render.quit()

    override fun onSensorChanged(event: SensorEvent) {
        if (camera.onRotationVector(event.values)) render.requestFrames()
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    /** The app's battery-saver and steady-hands options. */
    private fun applyOptions() {
        val options = Scenes.options(context)
        motionScale = if (options.batterySaver) detailScale else MOTION_SCALE
        camera.wakePx = if (options.steadyHands) STEADY_WAKE_PX else TiltCamera.WAKE_PX
        camera.reverseX = options.reverseX
    }

    /** Overscan, render scale and the camera's pixels-per-metre for this surface size. */
    private fun updateFraming(width: Int, height: Int) {
        val scene = geometry ?: return
        val file = sceneFile ?: return
        val sceneEdges = edges ?: return
        val eyeX = camera.maxEyeXFraction * scene.maxLateral
        val eyeY = camera.maxEyeYFraction * scene.maxLateral
        val dolly = camera.maxDollyFraction * scene.maxMedial
        // This screen's shape may have less slack than the one the framing was chosen on.
        val (slackX, slackY) = frameSlack(scene, sceneEdges, width, height, eyeX, eyeY, dolly)
        val clampedX = frameX.coerceIn(-slackX, slackX)
        val clampedY = frameY.coerceIn(-slackY, slackY)
        val z = overscanZoom(scene, sceneEdges, width, height, eyeX, eyeY, dolly, clampedX, clampedY)
        zoom = z
        drawFrameX = clampedX
        drawFrameY = clampedY
        detailScale = renderScaleFor(scene, width, height, z)  // what pruning evaluates at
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
        Log.i(tag, "surface ${width}x$height: overscan zoom %.3f, render scale %.2f".format(z, detailScale))
        onFraming?.invoke(scene, file, width, height)
    }

    private fun logGpu(ms: Double) {
        if (ms >= 0) gpuMs.add(ms)
        if (gpuMs.size == 300) {
            val sorted = gpuMs.sorted()
            Log.i(tag, "gpu ms/frame over 300 frames: mean %.2f p50 %.2f p95 %.2f".format(
                gpuMs.average(), sorted[150], sorted[285]))
            gpuMs.clear()
        }
    }

    private fun logDuty() {
        if (visibleSinceMs == 0L) return
        val seconds = (SystemClock.elapsedRealtime() - visibleSinceMs) / 1000.0
        visibleSinceMs = 0L
        Log.i(tag, "duty: %d motion + %d still frames in %.1f s visible (%.1f frames/s)".format(
            motionFrames, finalFrames, seconds, (motionFrames + finalFrames) / seconds.coerceAtLeast(0.001)))
        motionFrames = 0
        finalFrames = 0
    }

    companion object {
        @Volatile private var exclusive: ScenePlayer? = null

        /** At most 30 motion frames per second (just under 1/30 s, for vsync jitter). */
        const val MIN_MOTION_FRAME_NS = 31_000_000L
        /** Render scale while moving (1 = full resolution; see motionScale). */
        const val MOTION_SCALE = 1f
        /** Wake threshold (px) with "Ignore small hand movements". */
        const val STEADY_WAKE_PX = 4f
    }
}
