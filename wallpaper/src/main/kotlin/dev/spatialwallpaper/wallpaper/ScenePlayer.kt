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
 * full-resolution frame when the eye settles, nothing while still (PLAN.md Â§5.2).
 * Call from the main thread.
 */
class ScenePlayer(private val context: Context, private val tag: String) : SensorEventListener {
    val camera = TiltCamera()
    private val sensors = context.getSystemService(SensorManager::class.java)
    private val rotation = sensors.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)

    // The scene chosen (base) and the file shown: the base, or its fit for this screen's
    // shape (Scenes.variantFile) on an unfolded foldable, a tablet or another display size.
    /** The chosen scene (setScene); [sceneFile] may be its fit for another screen shape. */
    var baseFile: File? = null
        private set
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
    @Volatile private var drawFocus = 0f  // look-at depth (m) for the renderer
    @Volatile private var viewEye = floatArrayOf(0f, 0f, 0f)  // reframed resting eye (m)
    private var view = Reframe.View()
    private var hasBackdrop = false  // the file shown has a Backdrop (its overscan follows that)
    /** Whether the scene shown has a [Backdrop] (the Reframe tool's range depends on it). */
    val backdropShown: Boolean get() = hasBackdrop
    // The photo's border depths, carried over when the editor swaps in its backdrop copy:
    // the backdrop's plane would otherwise count as the border and change the zoom.
    private var carriedEdges: EdgeDepths? = null
    @Volatile private var highlightDepth = 1f  // a band of light (the editor's effects)
    @Volatile private var highlightStrength = 0f
    @Volatile private var highlightColor = floatArrayOf(1f, 0.95f, 0.85f)  // linear RGB
    @Volatile private var displayP3 = false  // the scene's photo is P3 (Scenes.isDisplayP3)
    // The app's editor: settings applied live (no refit) to the unpruned scene it plays.
    @Volatile private var editing: Scenes.Settings? = null
    // Render scale while the eye moves; the frame where it settles renders at 1.0.
    // Full resolution in motion too unless the battery saver is on: at the detail-based
    // scale (0.41 on a 12 MP photo) the user saw distracting artefacts while tilting.
    @Volatile private var motionScale = MOTION_SCALE
    @Volatile private var detailScale = MOTION_SCALE  // renderScaleFor: the battery saver's motion scale

    /** Called after the framing changes (scene or surface), e.g. for wallpaper colours. */
    var onFraming: ((scene: SceneGeometry, file: File, width: Int, height: Int) -> Unit)? = null

    /**
     * Battery Saver is on and the user keeps the scene still then (set by the wallpaper
     * engine, as iOS turns spatial scenes off in Low Power Mode). The editor never sets it.
     */
    @Volatile var powerSave = false
        private set
    private var visible = false

    // "Remove animations" (animator duration scale 0) or [powerSave]: keep the scene still.
    val motionEnabled
        get() = !powerSave &&
            Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) > 0f

    /**
     * Starts or stops [powerSave]. While shown, the sensors go off (or on) at once and the
     * view eases back to the centre, where it then stays without drawing.
     */
    fun setPowerSave(on: Boolean) {
        if (on == powerSave) return
        powerSave = on
        if (!visible) return
        if (motionEnabled) {
            camera.recentre()
            sensors.registerListener(this, rotation, SensorManager.SENSOR_DELAY_GAME)
        } else {
            sensors.unregisterListener(this)
            camera.centre()
        }
        render.requestFrames()
    }

    // Duty cycle while visible (logged when hidden): what the battery pays for.
    private var visibleSinceMs = 0L
    private var motionFrames = 0
    private var finalFrames = 0
    private var lastDrawNs = 0L
    private var lastFrameNs = 0L
    private val gpuMs = ArrayList<Double>()
    private var yieldLogged = false

    /** Called on the main thread once a frame has been drawn on a new surface. */
    var onFirstFrame: (() -> Unit)? = null
    @Volatile private var awaitingFirst = false

    private fun drawn() {
        if (awaitingFirst) {
            awaitingFirst = false
            main.post { onFirstFrame?.invoke() }
        }
    }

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
                        renderer.setFocus(drawFocus)
                        renderer.setHighlight(highlightDepth, highlightStrength)
                        highlightColor.let { renderer.setHighlightColor(it[0], it[1], it[2]) }
                        renderer.setDisplayP3(displayP3)
                        viewEye.let { renderer.draw(it[0] + camera.eyeX, it[1] + camera.eyeY, it[2] + camera.eyeZ, zoom) }
                        if (!presented(renderer)) return@onFrame true
                        camera.markDrawn(sharp = false)
                        lastDrawNs = frameTimeNanos
                        motionFrames++
                        drawn()
                        logGpu(renderer.lastGpuMs)
                    }
                    true
                }
                FrameAction.SKIP -> true
                FrameAction.FINAL -> {
                    renderer.setRenderScale(1f)
                    renderer.setFrameOffset(drawFrameX, drawFrameY)
                    renderer.setFocus(drawFocus)
                    renderer.setHighlight(highlightDepth, highlightStrength)
                    highlightColor.let { renderer.setHighlightColor(it[0], it[1], it[2]) }
                    renderer.setDisplayP3(displayP3)
                    viewEye.let { renderer.draw(it[0] + camera.eyeX, it[1] + camera.eyeY, it[2] + camera.eyeZ, zoom) }
                    if (!presented(renderer)) return@onFrame true  // try again next vsync
                    camera.markDrawn(sharp = true)
                    finalFrames++
                    drawn()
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
        onEvent = { event(it) },
    )

    /** Records a lifecycle or recovery event: logcat and the persistent [EventLog]. */
    fun event(text: String) {
        Log.w(tag, text)
        EventLog.add(context, "$tag ${System.identityHashCode(this).toString(16)}: $text")
    }

    private var failedFrames = 0

    /** True if the frame just drawn reached the screen; failures are counted and logged. */
    private fun presented(renderer: dev.spatialwallpaper.render.SplatRenderer): Boolean {
        if (renderer.lastStatus == 0) {
            if (failedFrames > 0) event("drawing again after $failedFrames failed frames")
            failedFrames = 0
            return true
        }
        if (failedFrames++ == 0) event("frame not presented (status ${renderer.lastStatus}, VkResult ${renderer.lastVkResult})")
        return false
    }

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
        displayP3 = runCatching { Scenes.isDisplayP3(context, file) }.getOrDefault(false)
        val settings = editing ?: Scenes.settings(context, file)
        camera.intensity = settings.intensity
        camera.fullTilt = settings.fullTilt
        frameX = settings.frameX
        frameY = settings.frameY
        view = settings.view
        hasBackdrop = if (editing != null) file.name.endsWith(WIDE_SUFFIX) else settings.backdrop
        runCatching {
            val raw = readSceneGeometry(file)
            // A cropped scene has lost its border splats: use the depths stored before.
            edges = (if (file.name.endsWith(WIDE_SUFFIX)) carriedEdges else null) ?: raw.storedEdges ?: EdgeDepthCache.of(file, raw)
            // A fitted scene stores its focus; the editor's unpruned one takes the setting.
            val scene = if (editing != null) settings.focus?.let { raw.copy(focus = it) } ?: raw else raw
            geometry = scene
            drawFocus = scene.focus
            viewEye = Reframe.eye(view, scene.focus, scene.depthNear)
            Log.i(tag, "scene ${file.name}: edges $edges${if (displayP3) ", Display P3 colours" else ""}")
        }.onFailure { Log.e(tag, "no scene", it) }
        if (surface != null && surface.isValid) render.setScene(file.path, surface) else render.setScenePath(file.path)
        if (surfaceWidth > 0) updateFraming(surfaceWidth, surfaceHeight)
        camera.invalidate()
        render.requestFrames()
    }

    /** Calls [onFirstFrame] after the next frame drawn (e.g. on returning to the screen). */
    fun expectFirstFrame() {
        awaitingFirst = true
        redraw()
    }

    fun surfaceCreated(surface: Surface) {
        awaitingFirst = true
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
        if (editing != null) return  // the editor plays the unpruned scene, fitted for no screen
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
                    offsetX = settings.frameX, offsetY = settings.frameY, view = settings.view,
                    backdrop = Scenes.backdropPhoto(context, base, settings), context = context,
                )
            }.onFailure { Log.e(tag, "variant fit failed", it) }.isSuccess
            main.post {
                fitting = null
                if (ok && baseFile == base && surfaceWidth == width && surfaceHeight == height) display(want, lastSurface)
            }
        }, "variant-fit").start()
    }

    /**
     * The app's editor: plays `full` (the unpruned scene) with `settings` applied live, so
     * Depth, focus and framing show at once; the fitted scene is remade when editing ends.
     */
    fun startEditing(full: File, settings: Scenes.Settings, surface: Surface?) {
        editing = settings
        setScene(full, surface)
    }

    /** New editor settings (Depth, focus, framing): shown without a refit. */
    fun edit(settings: Scenes.Settings) {
        val raw = sceneFile?.let { runCatching { readSceneGeometry(it) }.getOrNull() } ?: return
        editing = settings
        camera.intensity = settings.intensity
        camera.fullTilt = settings.fullTilt
        frameX = settings.frameX
        frameY = settings.frameY
        view = settings.view
        val scene = settings.focus?.let { raw.copy(focus = it) } ?: raw
        geometry = scene
        drawFocus = scene.focus
        viewEye = Reframe.eye(view, scene.focus, scene.depthNear)
        if (surfaceWidth > 0) updateFraming(surfaceWidth, surfaceHeight)
        camera.invalidate()
        render.requestFrames()
    }

    /** Adds a tilt by hand (-1..1), e.g. a drag on the editor's preview. */
    fun setManualTilt(x: Float, y: Float) {
        if (camera.setManual(x, y)) render.requestFrames()
    }

    /**
     * Where screen point (x, y) of this surface shows the photo, as (u, v) in 0..1, at the
     * rest pose; null if it is off the photo or nothing is shown yet.
     */
    fun photoPoint(x: Float, y: Float): Pair<Float, Float>? {
        val scene = geometry ?: return null
        if (surfaceWidth <= 0) return null
        val scale = sourceScale()
        val u = (scene.width / 2f + drawFrameX + (x - surfaceWidth / 2f) / scale) / scene.width
        val v = (scene.height / 2f + drawFrameY + (y - surfaceHeight / 2f) / scale) / scene.height
        return if (u in 0f..1f && v in 0f..1f) u to v else null
    }

    /** The overscan zoom on the cover fit (1 = the photo just covers the screen). */
    val overscan: Float get() = zoom

    /** Screen px per photo px at the rest pose (cover fit times overscan). */
    fun sourceScale(): Float {
        val scene = geometry ?: return 1f
        return maxOf(surfaceWidth / scene.width.toFloat(), surfaceHeight / scene.height.toFloat()) * zoom
    }

    /** How far the framing may move from the photo's centre (photo px) at the current Depth. */
    fun frameSlackNow(): Pair<Float, Float> {
        val scene = geometry ?: return 0f to 0f
        val sceneEdges = edges ?: return 0f to 0f
        if (surfaceWidth <= 0) return 0f to 0f
        val (eyeX, eyeY, dolly) = motionReach(scene)
        return frameSlack(scene, sceneEdges, surfaceWidth, surfaceHeight, eyeX, eyeY, dolly)
    }

    /**
     * The overscan zoom [view] would need on this surface (the Reframe tool keeps it near
     * the straight-on one: more zoom enlarges the scene past its detail). 0 if unknown.
     */
    fun overscanFor(view: Reframe.View): Float {
        val scene = geometry ?: return 0f
        val sceneEdges = edges ?: return 0f
        if (surfaceWidth <= 0) return 0f
        val (eyeX, eyeY, dolly) = motionReach(scene, Reframe.eye(view, scene.focus, scene.depthNear))
        val (slackX, slackY) = frameSlack(scene, sceneEdges, surfaceWidth, surfaceHeight, eyeX, eyeY, dolly)
        return zoomFor(
            scene, sceneEdges, surfaceWidth, surfaceHeight, eyeX, eyeY, dolly,
            frameX.coerceIn(-slackX, slackX), frameY.coerceIn(-slackY, slackY), hasBackdrop && !view.isCentre,
        )
    }

    /**
     * [overscanZoom], or with a backdrop, that for its larger border at its depth, but never
     * below the straight-on zoom: the view then leaves straight on (which has no backdrop)
     * without a jump, and stepping back still shows more around the scene.
     */
    private fun zoomFor(
        scene: SceneGeometry, edges: EdgeDepths, w: Int, h: Int, eyeX: Float, eyeY: Float, dolly: Float,
        ox: Float, oy: Float, backdrop: Boolean,
    ): Float {
        if (!backdrop) return overscanZoom(scene, edges, w, h, eyeX, eyeY, dolly, ox, oy)
        val wide = Backdrop.geometry(scene).let { (g, e) -> overscanZoom(g, e, w, h, eyeX, eyeY, dolly, ox, oy) }
        val (sx, sy, sd) = motionReach(scene, FloatArray(3))
        val (slackX, slackY) = frameSlack(scene, edges, w, h, sx, sy, sd)
        return maxOf(wide, overscanZoom(scene, edges, w, h, sx, sy, sd, ox.coerceIn(-slackX, slackX), oy.coerceIn(-slackY, slackY)))
    }

    /** Plays the editor's scene from another file of it (e.g. with its [Backdrop] added). */
    fun replaceEditingFile(file: File) {
        if (editing == null) return
        carriedEdges = edges
        baseFile = file
        display(file, lastSurface)
    }

    /** The eye's reach for overscan (m): the tilt motion around the reframed viewpoint, either way. */
    private fun motionReach(scene: SceneGeometry, base: FloatArray = viewEye): Triple<Float, Float, Float> {
        return Triple(
            camera.maxEyeXFraction * scene.maxLateral + kotlin.math.abs(base[0]),
            camera.maxEyeYFraction * scene.maxLateral + kotlin.math.abs(base[1]),
            camera.maxDollyFraction * scene.maxMedial + maxOf(0f, -base[2]),
        )
    }

    /**
     * Screen px the most-moving content (nearest or farthest from the focus) slides per
     * metre of sideways eye motion: the Reframe drag uses it so a finger moves the scene the
     * same on every photo, however deep.
     */
    var pxPerMetre = 0f
        private set

    /** The look-at depth (m) being drawn. */
    val focusDepth: Float get() = drawFocus

    /** Lights a band of the scene at `depth` (m), `strength` 0 to 1; redraws. For animations. */
    /** The highlight's colour (sRGB, as a UI colour; converted to linear here). */
    fun setHighlightColor(srgb: Int) {
        fun lin(c: Int): Float {
            val v = c / 255f
            return if (v <= 0.04045f) v / 12.92f else Math.pow(((v + 0.055f) / 1.055f).toDouble(), 2.4).toFloat()
        }
        highlightColor = floatArrayOf(lin((srgb shr 16) and 0xFF), lin((srgb shr 8) and 0xFF), lin(srgb and 0xFF))
    }

    fun setHighlight(depth: Float, strength: Float) {
        highlightDepth = depth
        highlightStrength = strength
        redraw()
    }

    fun redraw() {
        camera.invalidate()
        render.requestFrames()
    }

    fun requestFrames() = render.requestFrames()

    /** Shown: options, re-centred tilt, sensors on. Hidden: sensors and frames off. */
    fun setVisible(visible: Boolean) {
        this.visible = visible
        if (visible) {
            applyOptions()
            camera.recentre()
            if (motionEnabled) sensors.registerListener(this, rotation, SensorManager.SENSOR_DELAY_GAME)
            else camera.centre()
            visibleSinceMs = SystemClock.elapsedRealtime()
            gpuMs.clear()  // per visible session, so a report never spans hidden time
            render.setActive(true)
            camera.invalidate()  // the renderer may have been freed: draw one frame at least
            render.requestFrames()
        } else {
            sensors.unregisterListener(this)
            render.stopFrames()
            render.setActive(false)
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
        camera.recentreSeconds = options.recentreSeconds
        // The scene's own "tilt needed" (the editor sets it live while editing).
        camera.fullTilt = (editing ?: baseFile?.let { Scenes.settings(context, it) })?.fullTilt ?: Scenes.DEFAULT_FULL_TILT
    }

    /** Overscan, render scale and the camera's pixels-per-metre for this surface size. */
    private fun updateFraming(width: Int, height: Int) {
        val scene = geometry ?: return
        val file = sceneFile ?: return
        val sceneEdges = edges ?: return
        val (eyeX, eyeY, dolly) = motionReach(scene)
        // This screen's shape may have less slack than the one the framing was chosen on.
        val (slackX, slackY) = frameSlack(scene, sceneEdges, width, height, eyeX, eyeY, dolly)
        val clampedX = frameX.coerceIn(-slackX, slackX)
        val clampedY = frameY.coerceIn(-slackY, slackY)
        val z = zoomFor(scene, sceneEdges, width, height, eyeX, eyeY, dolly, clampedX, clampedY, hasBackdrop && !view.isCentre)
        zoom = z
        drawFrameX = clampedX
        drawFrameY = clampedY
        detailScale = renderScaleFor(scene, width, height, z)  // what pruning evaluates at
        applyOptions()
        // Screen px per metre of eye motion: sideways f * parallax of the nearest or
        // farthest content; in depth, the half diagonal shrinking at the near depth.
        val cover = maxOf(width / scene.width.toFloat(), height / scene.height.toFloat())
        val parallax = maxOf(1f / scene.depthNear - 1f / scene.focus, 1f / scene.focus - 1f / scene.depthFar)
        pxPerMetre = scene.focalPx * cover * z * parallax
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
        // Lint StaticFieldLeak: not a leak in practice. The editor sets it while shown and
        // clears it when paused and when disposed (SceneEditor.setShown / dispose).
        @android.annotation.SuppressLint("StaticFieldLeak")
        @Volatile private var exclusive: ScenePlayer? = null

        /** At most 30 motion frames per second (just under 1/30 s, for vsync jitter). */
        const val MIN_MOTION_FRAME_NS = 31_000_000L
        /** Render scale while moving (1 = full resolution; see motionScale). */
        const val MOTION_SCALE = 1f
        /** Wake threshold (px) with "Ignore small hand movements". */
        const val STEADY_WAKE_PX = 4f

        /** The editor's copy of the unpruned scene with a [Backdrop] in front (Scenes dir). */
        const val WIDE_SUFFIX = ".wide.spscene"
    }
}
