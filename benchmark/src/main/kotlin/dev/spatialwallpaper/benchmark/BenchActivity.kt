package dev.spatialwallpaper.benchmark

import android.app.Activity
import android.os.Bundle
import android.os.Debug
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import android.util.Log
import android.widget.ScrollView
import android.widget.TextView
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import java.io.File
import kotlin.concurrent.thread
import kotlin.random.Random
import org.json.JSONArray
import org.json.JSONObject

/**
 * Runs one SHARP stage from the pushed model bundle and records time and memory.
 *
 * Launched once per stage by tools/bench/run_bench.sh, so every measurement starts
 * in a fresh process:
 *
 *   am start -n dev.spatialwallpaper.benchmark/.BenchActivity \
 *       --es stage depth_decoder --es accel gpu --es precision fp16 --ei runs 3
 *
 * Writes files/results/<stage>-<accel>-<precision>.json and logs it under "SpatialBench".
 */
class BenchActivity : Activity() {
    private lateinit var log: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        log = TextView(this).apply { setPadding(32, 96, 32, 32) }
        setContentView(ScrollView(this).apply { addView(log) })

        val stage = intent.getStringExtra("stage") ?: "patch_vit"
        val accel = intent.getStringExtra("accel") ?: "gpu"
        val precision = intent.getStringExtra("precision") ?: "fp16"
        val runs = intent.getIntExtra("runs", 3)
        val bundle = intent.getStringExtra("bundle") ?: "sharp-fp32-gpu"

        // The app must own these directories: ones adb's shell user creates under
        // Android/data aren't traversable by the app.
        File(getExternalFilesDir("models"), bundle).mkdirs()
        getExternalFilesDir("results")
        if (stage == "init") {
            Log.i(TAG, "INIT done")
            Process.killProcess(Process.myPid())
            return
        }

        thread(name = "bench") {
            val result = try {
                benchmark(stage, accel, precision, runs, bundle)
            } catch (t: Throwable) {
                Log.e(TAG, "benchmark failed", t)
                JSONObject().put("stage", stage).put("accel", accel).put("error", t.toString())
            }
            val out = File(getExternalFilesDir("results"), "$stage-$accel-$precision.json")
            out.writeText(result.toString(2))
            Log.i(TAG, "RESULT ${result}")
            runOnUiThread { log.append("\n${result.toString(2)}\n\nwrote $out") }
            // Exit so the next stage starts with a clean process.
            SystemClock.sleep(500)
            Process.killProcess(Process.myPid())
        }
    }

    private fun benchmark(stage: String, accel: String, precision: String, runs: Int, bundle: String): JSONObject {
        val sizes = Stages.inputs[stage] ?: error("unknown stage $stage")
        val model = File(getExternalFilesDir("models"), "$bundle/$stage.tflite")
        require(model.exists()) { "missing $model (push the bundle first)" }
        val power = getSystemService(PowerManager::class.java)
        val sampler = MemorySampler().also { it.start() }
        val result = JSONObject()
            .put("stage", stage).put("accel", accel).put("precision", precision)
            .put("model_mb", model.length() / MB)
            .put("thermal_headroom_start", power.getThermalHeadroom(0).toDouble())
            .put("memory_before", memorySnapshot())
        status("$stage: loading on $accel ($precision)")

        val env = Environment.create()
        val options = CompiledModel.Options(if (accel == "cpu") Accelerator.CPU else Accelerator.GPU)
        if (accel != "cpu") {
            options.gpuOptions = CompiledModel.GpuOptions(
                precision = if (precision == "fp32") CompiledModel.GpuOptions.Precision.FP32
                else CompiledModel.GpuOptions.Precision.FP16,
            )
        }
        var t = SystemClock.elapsedRealtimeNanos()
        val compiled = CompiledModel.create(model.absolutePath, options, env)
        val inputs = compiled.createInputBuffers()
        val outputs = compiled.createOutputBuffers()
        result.put("load_ms", ms(t)).put("memory_after_load", memorySnapshot())

        val random = Random(0)
        val filled = JSONArray()
        inputs.forEachIndexed { i, buffer ->
            val n = sizes[i]
            if (n <= Stages.MAX_FILLED_FLOATS) {
                buffer.writeFloat(FloatArray(n) { random.nextFloat() + 0.1f })
                filled.put(i)
            }
        }
        result.put("inputs_filled", filled)

        val sync = outputs[Stages.syncOutput[stage] ?: 0]
        val runMs = JSONArray()
        repeat(runs) { i ->
            status("$stage: run ${i + 1}/$runs")
            t = SystemClock.elapsedRealtimeNanos()
            compiled.run(inputs, outputs)
            sync.readFloat()
            runMs.put(ms(t))
        }
        result.put("run_ms", runMs)
        // Warm runs exclude the first, which includes kernel compilation.
        val warm = (1 until runMs.length()).map { runMs.getDouble(it) }
        val steady = if (warm.isEmpty()) runMs.getDouble(0) else warm.average()
        result.put("steady_ms", steady)
            .put("per_photo_ms", steady * (Stages.callsPerPhoto[stage] ?: 1))
            .put("memory_after_runs", memorySnapshot())
            .put("thermal_headroom_end", power.getThermalHeadroom(0).toDouble())

        inputs.forEach { it.close() }
        outputs.forEach { it.close() }
        compiled.close()
        env.close()
        sampler.stop()
        return result.put("peak", sampler.peak())
    }

    private fun status(text: String) {
        Log.i(TAG, text)
        runOnUiThread { log.append("$text\n") }
    }

    companion object {
        const val TAG = "SpatialBench"
        const val MB = 1024 * 1024

        fun ms(start: Long) = (SystemClock.elapsedRealtimeNanos() - start) / 1e6

        /** Peak RSS from the kernel, and PSS by category (graphics = GPU buffers). */
        fun memorySnapshot(): JSONObject {
            val info = Debug.MemoryInfo().also { Debug.getMemoryInfo(it) }
            val status = File("/proc/self/status").readLines().associate {
                it.substringBefore(':') to it.substringAfter(':').trim()
            }
            fun kbToMb(kb: String?) = (kb?.substringBefore(' ')?.toLongOrNull() ?: 0) / 1024
            return JSONObject()
                .put("rss_mb", kbToMb(status["VmRSS"]))
                .put("rss_peak_mb", kbToMb(status["VmHWM"]))
                .put("pss_total_mb", info.totalPss / 1024)
                .put("pss_graphics_mb", (info.getMemoryStat("summary.graphics")?.toLong() ?: 0) / 1024)
                .put("pss_native_mb", (info.getMemoryStat("summary.native-heap")?.toLong() ?: 0) / 1024)
        }
    }
}

/** Samples total and graphics PSS in the background, since run() hides its peak. */
private class MemorySampler {
    @Volatile private var running = true
    private var maxTotal = 0L
    private var maxGraphics = 0L
    private lateinit var worker: Thread

    fun start() {
        worker = thread(name = "mem-sampler", isDaemon = true) {
            val info = Debug.MemoryInfo()
            while (running) {
                Debug.getMemoryInfo(info)
                maxTotal = maxOf(maxTotal, info.totalPss.toLong())
                maxGraphics = maxOf(maxGraphics, info.getMemoryStat("summary.graphics")?.toLong() ?: 0)
                SystemClock.sleep(100)
            }
        }
    }

    fun stop() {
        running = false
        worker.join()
    }

    fun peak(): JSONObject = JSONObject()
        .put("pss_total_mb", maxTotal / 1024)
        .put("pss_graphics_mb", maxGraphics / 1024)
        .put("rss_peak_mb", BenchActivity.memorySnapshot().getLong("rss_peak_mb"))
}
