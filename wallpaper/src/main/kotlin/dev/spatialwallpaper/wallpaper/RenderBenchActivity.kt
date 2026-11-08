package dev.spatialwallpaper.wallpaper

import android.app.Activity
import android.os.Bundle
import android.os.Process
import android.os.SystemClock
import android.util.Log
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.WindowManager
import java.io.File
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import org.json.JSONObject

/**
 * Renders the scene full screen along a fixed circular eye path and records GPU time
 * per frame, then writes files/results/render<tag>.json and exits. Same renderer as
 * the wallpaper; this is the automatable measurement (tools/bench/render_bench.sh).
 *
 *   am start -n dev.spatialwallpaper.wallpaper/.RenderBenchActivity \
 *       --es scene ref.spscene --ef intensity 0.5 --ei frames 600
 *
 * Extras: scene (file in files/scenes), intensity (fraction of SHARP's lateral motion
 * budget), period (s per orbit), frames (measured, after 60 warm-up frames), zoom, tag.
 * With --es scene init it only creates its directories and exits.
 */
class RenderBenchActivity : Activity() {
    private lateinit var render: RenderThread

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val scenes = getExternalFilesDir("scenes")!!
        val results = getExternalFilesDir("results")!!
        var scene = intent.getStringExtra("scene") ?: "ref.spscene"
        if (scene == "init") {
            // Finish first: a top activity whose process dies is relaunched with the same intent.
            finish()
            Process.killProcess(Process.myPid())
            return
        }
        // --es generate photo-123.jpg: create a scene from a photo already in the app's photo
        // folder through the app's own SceneGenerationService (as "New scene" does after the
        // picker), then exit; the service keeps running in its own process.
        intent.getStringExtra("generate")?.let { name ->
            val bounds = windowManager.maximumWindowMetrics.bounds
            SceneGenerationService.start(
                this, File(Scenes.photosDir(this), name),
                minOf(bounds.width(), bounds.height()), maxOf(bounds.width(), bounds.height()),
            )
            // Finish first: a top activity whose process dies is relaunched with the same intent.
            finish()
            Process.killProcess(Process.myPid())
            return
        }
        // --ez holes true: measure automatic depth (AutoDepth) on the unpruned copy of an
        // app scene (--es scene photo-123.spscene) with its saved focus and framing, write
        // results/holes-<base>.json and exit.
        if (intent.getBooleanExtra("holes", false)) {
            val chosen = File(scenes, scene)
            val settings = Scenes.settings(this, chosen)
            val bounds = windowManager.maximumWindowMetrics.bounds
            val m = AutoDepth.measure(
                Scenes.fullOf(this, chosen) ?: chosen,
                minOf(bounds.width(), bounds.height()), maxOf(bounds.width(), bounds.height()),
                focus = settings.focus, offsetX = settings.frameX, offsetY = settings.frameY,
            )
            File(results, "holes-${Scenes.baseName(chosen)}.json").writeText(
                JSONObject()
                    .put("depths", org.json.JSONArray(AutoDepth.SAMPLES.map { it.toDouble() }))
                    .put("holes", org.json.JSONArray(m.holes.map { it.toDouble() }))
                    .put("auto", m.depth.toDouble())
                    .put("shift_cap", m.shiftCap.toDouble())
                    .put("chosen", settings.intensity.toDouble())
                    .put("seconds", m.seconds)
                    .toString(2),
            )
            // Finish first: a top activity whose process dies is relaunched with the same intent.
            finish()
            Process.killProcess(Process.myPid())
            return
        }
        // --ez fit true: first fit the scene to this screen as the app does after
        // generation (ScenePrep: prune + crop), write <scene>.fit.spscene and render that.
        // --ef fit_threshold 8 sets the threshold in 1/255 units (file <scene>.fit8.spscene).
        if (intent.getBooleanExtra("fit", false)) {
            val bounds = windowManager.maximumWindowMetrics.bounds
            val units = intent.getFloatExtra("fit_threshold", ScenePrep.THRESHOLD * 255f)
            val suffix = (if (intent.hasExtra("fit_threshold")) units.toInt().toString() else "") +
                (if (intent.hasExtra("fit_scale")) "s" + intent.getFloatExtra("fit_scale", 1f) else "")
            val fitted = scene.removeSuffix(".spscene") + ".fit$suffix.spscene"
            val r = ScenePrep.prepare(
                File(scenes, scene), File(scenes, fitted),
                minOf(bounds.width(), bounds.height()), maxOf(bounds.width(), bounds.height()),
                threshold = units / 255f,
                evalScale = if (intent.hasExtra("fit_scale")) intent.getFloatExtra("fit_scale", 1f) else null,
            )
            File(results, "fit-${fitted.removeSuffix(".spscene")}.json").writeText(
                JSONObject().put("kept", r.kept).put("total", r.total).put("seconds", r.seconds).toString(2),
            )
            scene = fitted
        }
        val intensity = intent.getFloatExtra("intensity", 0.5f)
        val period = intent.getFloatExtra("period", 4f)
        val frames = intent.getIntExtra("frames", 600)
        val zoom = intent.getFloatExtra("zoom", 1f)
        val debugMode = intent.getIntExtra("debug", 0)
        val renderScale = intent.getFloatExtra("scale", 1f)
        // --ef cutoff 2: alpha cutoff in 1/255 units (default: the renderer's own)
        val cutoff = if (intent.hasExtra("cutoff")) intent.getFloatExtra("cutoff", 4f) / 255f else null
        val tag = intent.getStringExtra("tag").orEmpty()
        val warmup = 60
        // --ez power true: also record mean power per rail over the measured frames.
        // --ez idle true: draw one frame, then nothing, and record power over the same
        // duration (frames / 60 s): the baseline of a still wallpaper.
        val meter = if (intent.getBooleanExtra("power", false)) PowerMeter(this) else null
        val idle = intent.getBooleanExtra("idle", false)
        var powerStart: PowerMeter.Snapshot? = null

        val gpuMs = ArrayList<Double>(frames)
        val cpuMs = ArrayList<Double>(frames)
        val projectMs = ArrayList<Double>(frames)
        var visible = 0L
        var firstFrameNs = 0L
        var measureStartNs = 0L
        var frame = 0
        var loadMs = 0.0
        val createdAt = SystemClock.elapsedRealtime()

        render = RenderThread(
            scenePath = File(scenes, scene).path,
            onFrame = { renderer, frameTimeNanos ->
                if (frame == 0) {
                    renderer.setDebugMode(debugMode)
                    renderer.setRenderScale(renderScale)
                    cutoff?.let { renderer.setAlphaCutoff(it) }
                    firstFrameNs = frameTimeNanos
                    loadMs = (SystemClock.elapsedRealtime() - createdAt).toDouble()
                }
                if (idle) {
                    renderer.draw(0f, 0f, 0f, zoom)
                    measureIdle(meter, frames / 60.0, tag, results)
                    return@RenderThread false  // stop drawing; measureIdle finishes the run
                }
                val t = (frameTimeNanos - firstFrameNs) / 1e9
                val amp = intensity * renderer.scene.maxLateral
                val angle = 2.0 * PI * t / period
                renderer.draw((amp * cos(angle)).toFloat(), (0.5 * amp * sin(angle)).toFloat(), 0f, zoom)
                frame++
                if (frame == warmup) {
                    measureStartNs = frameTimeNanos
                    powerStart = meter?.snapshot()
                }
                if (frame > warmup) {
                    // lastGpuMs is the previous frame's GPU time.
                    if (renderer.lastGpuMs >= 0) gpuMs.add(renderer.lastGpuMs)
                    if (renderer.lastProjectMs >= 0) projectMs.add(renderer.lastProjectMs)
                    visible = renderer.lastVisible
                    cpuMs.add(renderer.lastCpuMs)
                }
                val done = frame >= warmup + frames
                if (done) {
                    val powerEnd = meter?.snapshot()
                    val seconds = (frameTimeNanos - measureStartNs) / 1e9
                    val result = summarize(renderer.scene.toString(), gpuMs, cpuMs, frames / seconds)
                        .put("project_ms_mean", if (projectMs.isEmpty()) -1.0 else projectMs.average())
                        .put("visible_splats", visible)
                        .put("intensity", intensity).put("zoom", zoom).put("debug", debugMode).put("render_scale", renderScale).put("tag", tag).put("alpha_cutoff_255", cutoff?.let { it * 255f } ?: "default")
                        .put("startup_to_first_frame_ms", loadMs)
                        .put("framebuffer", "${renderer.scene.framebufferWidth}x${renderer.scene.framebufferHeight}")
                    val start = powerStart
                    if (start != null && powerEnd != null) result.put("power_mw", PowerMeter.averageMilliwatts(start, powerEnd))
                    File(results, "render$tag.json").writeText(result.toString(2))
                    Log.i(TAG, "RESULT $result")
                    runOnUiThread { finish(); Process.killProcess(Process.myPid()) }
                }
                !done
            },
            onError = { e ->
                Log.e(TAG, "render failed", e)
                File(results, "render$tag.json").writeText(JSONObject().put("error", e.toString()).toString(2))
                runOnUiThread { finish(); Process.killProcess(Process.myPid()) }
            },
        )

        val view = SurfaceView(this)
        view.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) {
                render.surfaceCreated(holder.surface)
                render.requestFrames()
            }

            override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
                render.surfaceChanged(holder.surface)
            }

            override fun surfaceDestroyed(holder: SurfaceHolder) = render.surfaceDestroyed()
        })
        setContentView(view)
    }

    /** Waits 3 s for the GPU to idle, then records power over `seconds` without drawing. */
    private fun measureIdle(meter: PowerMeter?, seconds: Double, tag: String, results: File) {
        Thread {
            SystemClock.sleep(3000)
            val start = meter?.snapshot()
            SystemClock.sleep((seconds * 1000).toLong())
            val end = meter?.snapshot()
            val result = JSONObject().put("idle", true).put("seconds", seconds).put("tag", tag)
            if (start != null && end != null) result.put("power_mw", PowerMeter.averageMilliwatts(start, end))
            File(results, "render$tag.json").writeText(result.toString(2))
            Log.i(TAG, "RESULT $result")
            runOnUiThread { finish(); Process.killProcess(Process.myPid()) }
        }.start()
    }

    override fun onDestroy() {
        if (::render.isInitialized) render.quit()
        super.onDestroy()
    }

    private fun summarize(scene: String, gpu: List<Double>, cpu: List<Double>, fps: Double): JSONObject {
        fun pct(values: List<Double>, p: Double) =
            values.sorted().let { if (it.isEmpty()) -1.0 else it[((it.size - 1) * p).toInt()] }
        return JSONObject()
            .put("scene", scene)
            .put("frames", gpu.size)
            .put("gpu_ms_mean", if (gpu.isEmpty()) -1.0 else gpu.average())
            .put("gpu_ms_p50", pct(gpu, 0.5))
            .put("gpu_ms_p95", pct(gpu, 0.95))
            .put("gpu_ms_max", gpu.maxOrNull() ?: -1.0)
            .put("cpu_ms_mean", if (cpu.isEmpty()) -1.0 else cpu.average())
            .put("fps", fps)
    }

    companion object {
        const val TAG = "SpatialRenderBench"
    }
}
