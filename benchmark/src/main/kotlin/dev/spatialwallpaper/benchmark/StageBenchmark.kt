package dev.spatialwallpaper.benchmark

import android.content.Context
import android.content.Intent
import android.os.Debug
import android.os.PerformanceHintManager
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import android.util.Log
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
 * Shared by [BenchActivity] (app on screen) and [BenchService] (foreground service,
 * screen may be off), configured by the same intent extras.
 */
class StageBenchmark(
    private val context: Context,
    private val intent: Intent,
    private val status: (String) -> Unit,
) {
    private val stage = intent.getStringExtra("stage") ?: "patch_vit"
    private val accel = intent.getStringExtra("accel") ?: "gpu"
    private val precision = intent.getStringExtra("precision") ?: "fp16"
    private val runs = intent.getIntExtra("runs", 3)
    private val bundle = intent.getStringExtra("bundle") ?: "sharp-fp32-gpu"
    private val cache = intent.getBooleanExtra("cache", false)
    private val externalTensors = intent.getBooleanExtra("external_tensors", false)
    private val internal = intent.getBooleanExtra("internal", false)
    private val tag = intent.getStringExtra("tag").orEmpty()

    /** Creates the app-owned directories; adb's shell user can't create usable ones. */
    fun init() {
        File(context.getExternalFilesDir("models"), bundle).mkdirs()
        context.getExternalFilesDir("results")
    }

    /** Runs the benchmark and writes files/results/<stage>-<accel>-<precision><tag>.json. */
    fun runAndSave(runner: String): JSONObject {
        val result = try {
            benchmark()
        } catch (t: Throwable) {
            Log.e(TAG, "benchmark failed", t)
            JSONObject().put("stage", stage).put("accel", accel).put("error", t.toString())
        }
        result.put("tag", tag).put("runner", runner)
        val out = File(context.getExternalFilesDir("results"), "$stage-$accel-$precision$tag.json")
        out.writeText(result.toString(2))
        Log.i(TAG, "RESULT $result")
        status("\n${result.toString(2)}\n\nwrote $out")
        return result
    }

    private fun benchmark(): JSONObject {
        val sizes = Stages.inputs[stage] ?: error("unknown stage $stage")
        val pushed = File(context.getExternalFilesDir("models"), "$bundle/$stage.tflite")
        require(pushed.exists()) { "missing $pushed (push the bundle first)" }
        // Android/data is served through FUSE; internal storage is plain ext4. Copying
        // once (not timed) shows whether mmap over FUSE slows the load.
        val model = if (!internal) pushed else File(context.filesDir, "models/$bundle/$stage.tflite").also {
            if (it.length() != pushed.length()) {
                status("$stage: copying model to internal storage")
                it.parentFile!!.mkdirs()
                pushed.copyTo(it, overwrite = true)
            }
        }
        val power = context.getSystemService(PowerManager::class.java)

        // Scheduling experiments: LiteRT's GPU load is seconds of single-threaded CPU,
        // and outside /top-app the thread may be confined to the little cores.
        val threadPriority = if (intent.hasExtra("thread_priority")) intent.getIntExtra("thread_priority", 0) else null
        threadPriority?.let { Process.setThreadPriority(it) }
        val booster = if (intent.getBooleanExtra("adpf", false)) AdpfBooster(context, Process.myTid()) else null

        // Off by default: Debug.getMemoryInfo parses /proc/self/smaps, and polling it
        // every 100 ms contends with the GPU driver's mmap/munmap and slowed loads
        // severalfold (simpleperf: half the process CPU).
        val sampleMemory = intent.getBooleanExtra("sample_memory", false)
        val sampler = if (sampleMemory) MemorySampler().also { it.start() } else null
        val result = JSONObject()
            .put("stage", stage).put("accel", accel).put("precision", precision)
            .put("model", model.path)
            .put("model_mb", model.length() / MB)
            .put("model_storage", if (internal) "internal" else "external")
            .put("thread_priority", threadPriority ?: JSONObject.NULL)
            .put("adpf", booster?.describe() ?: JSONObject.NULL)
            .put("screen_on", power.isInteractive)
            .put("thermal_headroom_start", power.getThermalHeadroom(0).toDouble())
            .put("cpuset_start", cpuset())
            .put("memory_before", memorySnapshot())
        status("$stage: loading on $accel ($precision)")

        val env = Environment.create()
        val options = CompiledModel.Options(if (accel == "cpu") Accelerator.CPU else Accelerator.GPU)
        val cacheRoot = if (internal) File(context.filesDir, "gpu_cache") else context.getExternalFilesDir("gpu_cache")
        val cacheDir = File(cacheRoot, "$bundle/$precision")
        if (accel != "cpu") {
            // The cache holds compiled GPU programs and weights, keyed by stage and model
            // size, so a later load can skip compilation.
            cacheDir.mkdirs()
            // Experiment knobs for load time; each variant gets its own cache key.
            val backend = intent.getStringExtra("gpu_backend")?.let { CompiledModel.GpuOptions.Backend.valueOf(it.uppercase()) }
            val storage = intent.getStringExtra("buffer_storage")?.let {
                CompiledModel.GpuOptions.BufferStorageType.valueOf(it.uppercase())
            }
            val textureWeights = if (intent.hasExtra("prefer_texture_weights")) {
                intent.getBooleanExtra("prefer_texture_weights", false)
            } else null
            val variant = listOfNotNull(
                "ext".takeIf { externalTensors },
                backend?.name?.lowercase(),
                storage?.name?.lowercase(),
                textureWeights?.let { "tw$it" },
            ).joinToString("") { "-$it" }
            options.gpuOptions = CompiledModel.GpuOptions(
                precision = if (precision == "fp32") CompiledModel.GpuOptions.Precision.FP32
                else CompiledModel.GpuOptions.Precision.FP16,
                bufferStorageType = storage,
                preferTextureWeights = textureWeights,
                serializationDir = if (cache) cacheDir.absolutePath else null,
                modelCacheKey = if (cache) "$stage-${model.length()}$variant" else null,
                serializeProgramCache = if (cache) true else null,
                serializeExternalTensors = if (cache) true else null,
                externalTensorsMode = if (externalTensors) true else null,
                backend = backend,
            )
            result.put("cache", cache).put("external_tensors", externalTensors).put("gpu_variant", variant)
            if (cache) result.put("cache_mb_before", dirSizeMb(cacheDir))
        }
        booster?.start()
        var t = SystemClock.elapsedRealtimeNanos()
        val compiled = CompiledModel.create(model.absolutePath, options, env)
        val inputs = compiled.createInputBuffers()
        val outputs = compiled.createOutputBuffers()
        result.put("load_ms", ms(t)).put("memory_after_load", memorySnapshot()).put("cpuset_after_load", cpuset())
        if (cache) result.put("cache_mb_after", dirSizeMb(cacheDir))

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
        booster?.stop()
        result.put("run_ms", runMs)
        // Warm runs exclude the first, which includes kernel compilation.
        val warm = (1 until runMs.length()).map { runMs.getDouble(it) }
        val steady = if (warm.isEmpty()) runMs.getDouble(0) else warm.average()
        result.put("steady_ms", steady)
            .put("per_photo_ms", steady * (Stages.callsPerPhoto[stage] ?: 1))
            .put("memory_after_runs", memorySnapshot())
            .put("cpuset_end", cpuset())
            .put("screen_on_end", power.isInteractive)
            .put("thermal_headroom_end", power.getThermalHeadroom(0).toDouble())

        inputs.forEach { it.close() }
        outputs.forEach { it.close() }
        compiled.close()
        env.close()
        sampler?.stop()
        return result.put("sample_memory", sampleMemory).put(
            "peak",
            sampler?.peak() ?: JSONObject().put("rss_peak_mb", memorySnapshot().getLong("rss_peak_mb")),
        )
    }

    companion object {
        const val TAG = "SpatialBench"
        const val MB = 1024 * 1024

        fun ms(start: Long) = (SystemClock.elapsedRealtimeNanos() - start) / 1e6

        /** The cgroup cpuset the process is in, e.g. /top-app or /background. */
        fun cpuset(): String = runCatching { File("/proc/self/cpuset").readText().trim() }.getOrDefault("?")

        fun dirSizeMb(dir: File) = dir.walkTopDown().filter { it.isFile }.sumOf { it.length() } / MB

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

/**
 * Asks the scheduler for more CPU for one thread through an ADPF hint session: a
 * helper thread keeps reporting work that overran its target, which raises the
 * session's uclamp boost and favours bigger cores while the load and runs block.
 */
private class AdpfBooster(context: Context, private val tid: Int) {
    private val session = context.getSystemService(PerformanceHintManager::class.java)
        ?.createHintSession(intArrayOf(tid), TARGET_NS)
        ?.also { it.setPreferPowerEfficiency(false) }
    @Volatile private var running = false
    private var worker: Thread? = null

    fun describe(): Any = if (session == null) "unsupported" else "on"

    fun start() {
        val s = session ?: return
        running = true
        worker = thread(name = "adpf-boost", isDaemon = true) {
            while (running) {
                s.reportActualWorkDuration(TARGET_NS * 4)
                SystemClock.sleep(TARGET_NS / 1_000_000)
            }
        }
    }

    fun stop() {
        running = false
        worker?.join()
        session?.close()
    }

    companion object {
        const val TARGET_NS = 16_000_000L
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
        .put("rss_peak_mb", StageBenchmark.memorySnapshot().getLong("rss_peak_mb"))
}
