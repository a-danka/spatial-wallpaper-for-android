package dev.spatialwallpaper.generation

import android.os.SystemClock
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import java.io.File
import org.json.JSONObject

/**
 * Photo -> .spscene on the phone: the six exported SHARP stages (PLAN.md §4.2) with the
 * glue of tools/convert/spconv/pipeline.py in Kotlin. Stages run one at a time and are
 * closed when done, so only one ViT's weights are resident at once.
 *
 * Tensors cross stage boundaries through Java arrays (LiteRT's Kotlin TensorBuffer only
 * reads and writes whole arrays), one tensor at a time where they are large; the peak
 * Java heap is about 300 MB, so the app needs android:largeHeap.
 *
 * Inputs and outputs are addressed by signature name (args_N, output_N): the
 * subgraph's output order differs from the PyTorch return order.
 *
 * @param bundle directory with the stage .tflite files (`spconv bundle`, plus compose)
 * @param gpuCache directory for LiteRT's serialized GPU programs (halves warm loads)
 */
class SharpGenerator(
    private val bundle: File,
    private val gpuCache: File,
    var status: (String) -> Unit = {},
    /** GPU arithmetic precision: "fp16" (default, fast) or "fp32". */
    private val gpuPrecision: String = "fp16",
    /** If set, intermediate tensors are written here as raw little-endian float32. */
    private val dumpDir: File? = null,
    /** Polled between steps, patches and tail windows; true stops with a CancellationException. */
    var cancelled: () -> Boolean = { false },
    /** Patch layout: SHARP's overlapping 35 patches, or the faster 21 (own decoder stage). */
    private val layout: PatchLayout = PatchLayout.OVERLAP,
    /** Kept for several photos ([prewarm], [close]) instead of freeing everything after one. */
    private val reusable: Boolean = false,
) {
    /**
     * SHARP_IMPROVEMENTS.md A2, depth test-time augmentation (pilot; per photo): the depth
     * of the mirrored photo, mirrored back, averaged with the normal depth before the
     * Gaussian decoder. SHARP's depth changes by more than 10% on 10-14% of pixels when a
     * photo is mirrored (PLAN.md section 8); averaging halves that noise. Costs a second
     * depth pass (35 patch runs, image ViT, depth decoder and tail).
     */
    var depthTta: Boolean = false

    private val env = Environment.create()
    private var timings = JSONObject()

    // patch_vit loaded ahead for the next photo ([prewarm]): its load (about 8 s) is the
    // only one on the critical path; every later stage loads during the patch runs.
    private var warmPatchVit: Stage? = null
    private var warmLoader: Thread? = null

    /**
     * Starts loading patch_vit in the background for the next [generate] (e.g. while the
     * previous scene is fitted). Call [close] when no more photos come.
     */
    @Synchronized
    fun prewarm() {
        check(reusable) { "prewarm needs a reusable generator" }
        if (warmPatchVit != null || warmLoader != null) return
        warmLoader = Thread({
            val stage = runCatching { Stage("patch_vit", report = false) }.getOrNull()
            synchronized(this) { warmPatchVit = stage }
        }, "patch-vit-prewarm").apply { start() }
    }

    /** The prewarmed patch_vit (waiting for its load to finish), or null. */
    private fun takeWarm(): Stage? {
        val loader = synchronized(this) { warmLoader.also { warmLoader = null } } ?: return null
        loader.join()
        return synchronized(this) { warmPatchVit.also { warmPatchVit = null } }
    }

    /** Frees a prewarmed stage and the LiteRT environment. */
    fun close() {
        takeWarm()?.close()
        env.close()
    }

    /** Generates a scene for `photo`; returns per-step seconds and scene statistics. */
    fun generate(photo: Photo, out: File): JSONObject {
        timings = JSONObject()
        val total = SystemClock.elapsedRealtimeNanos()
        val image01 = step("preprocess") { resizeToModel(photo) }
        dump("image01", image01)

        val warmStart = SystemClock.elapsedRealtimeNanos()
        val patchVit = takeWarm()?.also { timings.put("load_patch_vit", seconds(warmStart)).put("patch_vit_prewarmed", true) }
            ?: Stage("patch_vit")
        // A2: the mirrored photo's depth first, with its own stage loads, so the normal pass's
        // depth decoder outputs (read later by the Gaussian decoder) stay untouched, and the
        // normal prefetch starts only afterwards (one copy of each stage at a time). Before
        // the normal pass's pyramid and patch arrays exist: both sets don't fit the heap.
        val mirrored = if (!depthTta) null else try {
            step("depth_tta") { mirroredDisparity(image01, patchVit) }
        } catch (t: Throwable) {
            patchVit.close()
            throw t
        }
        // ViT encoders: 35 patches, then the low-resolution view.
        // Held in an array so generateWith can drop it once the patches are cut.
        val pyramid = arrayOf<Pyramid?>(step("patching") { Pyramid(image01) })
        // The patch encodings and latents (83 + 2 x 59 MB), held in an array so generateWith
        // can drop them once the depth decoder has them: with the decoder body (151 MB) they
        // would otherwise stay on the Java heap through the Gaussian decoder, which then
        // ran out of the 512 MB heap now and then (JNI "java_array == null").
        val patchOut = arrayOf<FloatArray?>(
            FloatArray(layout.patches * Sharp.TOKENS),
            FloatArray(layout.full * Sharp.TOKENS),
            FloatArray(layout.full * Sharp.TOKENS),
        )
        // The 35 patch runs keep the GPU busy for ~19 s while the CPU mostly waits: load
        // every later stage meanwhile (after patch_vit, so two ViT loads never overlap).
        val prefetch = Prefetch(listOf(
            "image_vit" to true, layout.decoderStage to true, "depth_tail" to true,
            "gaussian_decoder" to true, "compose" to false,
        ))
        try {
            return generateWith(photo, out, total, image01, pyramid, patchVit, prefetch, patchOut, mirrored)
        } finally {
            prefetch.close()
            if (!reusable) env.close()
        }
    }

    private fun generateWith(
        photo: Photo,
        out: File,
        total: Long,
        image01: FloatArray,
        pyramid: Array<Pyramid?>,
        patchVit: Stage,
        prefetch: Prefetch,
        patchOut: Array<FloatArray?>,  // encodings, lat0, lat1; dropped after the depth decoder
        mirrored: FloatArray?,  // A2: the mirrored photo's disparity, mirrored back
    ): JSONObject {
        patchVit.use { vit ->
            val patch = FloatArray(3 * Sharp.VIT * Sharp.VIT)
            step("patch_vit") {
                for (i in 0 until layout.patches) {
                    checkCancelled()
                    status("patch_vit ${i + 1}/${layout.patches}")
                    pyramid[0]!!.patch(i, patch, layout)
                    vit.input(0).writeFloat(patch)
                    vit.run()
                    vit.output(0).readFloat().copyInto(patchOut[0]!!, i * Sharp.TOKENS)
                    if (i < layout.full) {
                        vit.output(1).readFloat().copyInto(patchOut[1]!!, i * Sharp.TOKENS)
                        vit.output(2).readFloat().copyInto(patchOut[2]!!, i * Sharp.TOKENS)
                    }
                }
            }
        }
        val lowres = pyramid[0]!!.quarter
        pyramid[0] = null
        dump("patch_enc", patchOut[0]!!)
        val imageEnc = step("wait_image_vit") { prefetch.take("image_vit") }.use { vit ->
            step("image_vit") {
                vit.input(0).writeFloat(lowres)
                vit.run()
                vit.output(0).readFloat()
            }
        }

        // Depth: the decoder body, then the level-0 tail in 16 windows.
        val decoder = step("wait_decoders") { prefetch.take(layout.decoderStage) }
        try {
            // The body (151 MB) only feeds the depth tail: held in an array and dropped after it.
            val body = arrayOfNulls<FloatArray>(1)
            val lat0 = step("depth_decoder") {
                decoder.input(0).writeFloat(patchOut[0]!!)
                decoder.input(1).writeFloat(patchOut[1]!!)
                decoder.input(2).writeFloat(patchOut[2]!!)
                decoder.input(3).writeFloat(imageEnc)
                patchOut.fill(null)
                decoder.run()
                body[0] = decoder.output(0).readFloat()
                decoder.output(1).readFloat()
            }
            dump("image_enc", imageEnc)
            dump("depth_body", body[0]!!)
            val disparity = prefetch.take("depth_tail").use { tail -> step("depth_tail") { runDepthTail(tail, body[0]!!, lat0) } }
            body[0] = null
            dump("disparity", disparity)
            if (mirrored != null) {
                // Average in disparity space; report how much the visible surface moved.
                val plane = Sharp.IMAGE * Sharp.IMAGE
                var sum = 0.0
                var big = 0
                for (i in disparity.indices) {
                    val avg = 0.5f * (disparity[i] + mirrored[i])
                    if (i < plane) {
                        val rel = kotlin.math.abs(avg - disparity[i]) / disparity[i].coerceAtLeast(1e-6f)
                        sum += rel
                        if (rel > 0.05f) big++
                    }
                    disparity[i] = avg
                }
                timings.put("tta_mean_change", sum / plane).put("tta_over_5pct", big.toDouble() / plane)
                dump("disparity_tta", disparity)
            }

            // Gaussian decoder: the photo, disparity and the decoder's five feature maps.
            val factor = floatArrayOf(photo.focalPx / photo.width)
            val deltas = prefetch.take("gaussian_decoder").use { gd ->
                step("gaussian_decoder") {
                    gd.input(0).writeFloat(image01)
                    gd.input(1).writeFloat(disparity)
                    gd.input(2).writeFloat(factor)
                    gd.input(3).writeFloat(lat0)
                    for (k in 2..5) gd.input(k + 2).writeFloat(decoder.output(k).readFloat())  // one at a time
                    decoder.close()
                    gd.run()
                    gd.output(0).readFloat()
                }
            }

            dump("deltas", deltas)
            // Base values + deltas -> metric Gaussians (weightless, on the CPU).
            val gaussians = prefetch.take("compose").use { compose ->
                step("compose") {
                    compose.input(0).writeFloat(image01)
                    compose.input(1).writeFloat(disparity)
                    compose.input(2).writeFloat(factor)
                    compose.input(3).writeFloat(deltas)
                    compose.input(4).writeFloat(
                        floatArrayOf(photo.width / (2f * photo.focalPx), photo.height / (2f * photo.focalPx))
                    )
                    compose.run()
                    compose.output(0).readFloat()
                }
            }
            val info = step("pack") { packScene(gaussians, photo, out) }
            timings.put("total", seconds(total))
            return JSONObject().put("seconds", timings).put("scene", info.toJson())
                .put("photo", "${photo.width}x${photo.height}").put("focal_px", photo.focalPx.toDouble())
        } finally {
            decoder.close()
        }
    }

    /**
     * Loads stages in order on a background thread; [take] waits for one. Stages never
     * taken are closed by [close].
     */
    private inner class Prefetch(private val order: List<Pair<String, Boolean>>) : AutoCloseable {
        private val ready = order.associate { it.first to java.util.concurrent.CountDownLatch(1) }
        private val stages = java.util.concurrent.ConcurrentHashMap<String, Stage>()
        private val errors = java.util.concurrent.ConcurrentHashMap<String, Throwable>()
        @Volatile private var cancelled = false
        private val worker = Thread({
            for ((name, gpu) in order) {
                if (cancelled) break
                try {
                    stages[name] = Stage(name, gpu)
                } catch (t: Throwable) {
                    errors[name] = t
                }
                ready.getValue(name).countDown()
            }
            ready.values.forEach { it.countDown() }  // release waiters after a cancel
        }, "stage-prefetch").apply { start() }

        fun take(name: String): Stage {
            ready.getValue(name).await()
            errors[name]?.let { throw IllegalStateException("loading $name failed", it) }
            return stages.remove(name) ?: error("$name was not loaded")
        }

        override fun close() {
            cancelled = true
            worker.join()
            stages.values.forEach { it.close() }
            stages.clear()
        }
    }

    /** pipeline.run_depth_tail: crop each window, run, keep its tile, stitch [2, 1536, 1536]. */
    /**
     * A2: SHARP's depth for the mirrored photo, mirrored back ([2, 1536, 1536]). Reuses the
     * loaded patch ViT; loads the image ViT, depth decoder and tail in the background
     * meanwhile and frees them after.
     */
    private fun mirroredDisparity(image01: FloatArray, patchVit: Stage): FloatArray {
        val n = Sharp.IMAGE
        val plane = n * n
        val prefetch = Prefetch(listOf("image_vit" to true, layout.decoderStage to true, "depth_tail" to true))
        try {
            val pyramid = arrayOf<Pyramid?>(Pyramid(FloatArray(image01.size) { i ->
                val c = i / plane
                val y = (i % plane) / n
                val x = i % n
                image01[c * plane + y * n + (n - 1 - x)]
            }))
            val outs = arrayOf<FloatArray?>(
                FloatArray(layout.patches * Sharp.TOKENS),
                FloatArray(layout.full * Sharp.TOKENS),
                FloatArray(layout.full * Sharp.TOKENS),
            )
            val patch = FloatArray(3 * Sharp.VIT * Sharp.VIT)
            for (i in 0 until layout.patches) {
                checkCancelled()
                status("depth_tta ${i + 1}/${layout.patches}")
                pyramid[0]!!.patch(i, patch, layout)
                patchVit.input(0).writeFloat(patch)
                patchVit.run()
                patchVit.output(0).readFloat().copyInto(outs[0]!!, i * Sharp.TOKENS)
                if (i < layout.full) {
                    patchVit.output(1).readFloat().copyInto(outs[1]!!, i * Sharp.TOKENS)
                    patchVit.output(2).readFloat().copyInto(outs[2]!!, i * Sharp.TOKENS)
                }
            }
            val lowres = pyramid[0]!!.quarter
            pyramid[0] = null
            val imageEnc = prefetch.take("image_vit").use { vit ->
                vit.input(0).writeFloat(lowres)
                vit.run()
                vit.output(0).readFloat()
            }
            val body = arrayOfNulls<FloatArray>(1)
            val lat0 = prefetch.take(layout.decoderStage).use { decoder ->
                decoder.input(0).writeFloat(outs[0]!!)
                decoder.input(1).writeFloat(outs[1]!!)
                decoder.input(2).writeFloat(outs[2]!!)
                decoder.input(3).writeFloat(imageEnc)
                outs.fill(null)
                decoder.run()
                body[0] = decoder.output(0).readFloat()
                decoder.output(1).readFloat()
            }
            val flipped = prefetch.take("depth_tail").use { tail -> runDepthTail(tail, body[0]!!, lat0, "depth_tta_tail") }
            body[0] = null
            for (c in 0 until 2) for (y in 0 until n) {
                val row = c * plane + y * n
                for (x in 0 until n / 2) {
                    val t = flipped[row + x]
                    flipped[row + x] = flipped[row + n - 1 - x]
                    flipped[row + n - 1 - x] = t
                }
            }
            return flipped
        } finally {
            prefetch.close()
        }
    }

    private fun runDepthTail(tail: Stage, body: FloatArray, lat0: FloatArray, label: String = "depth_tail"): FloatArray {
        val bodySize = 384  // body is [256, 384, 384]; windows are 104 x 104 of it
        val latSize = 96  // lat0 is [1024, 96, 96]; windows are 26 x 26
        val bw = Sharp.WINDOW / 2
        val lw = Sharp.WINDOW / 8
        val bodyCrop = FloatArray(256 * bw * bw)
        val latCrop = FloatArray(1024 * lw * lw)
        val n = Sharp.IMAGE
        val disparity = FloatArray(2 * n * n)
        val ow = 2 * Sharp.WINDOW  // output window, 1536 scale
        val t2 = 2 * Sharp.TILE
        var k = 0
        for ((ti, wy) in Sharp.windowStarts.withIndex()) for ((tj, wx) in Sharp.windowStarts.withIndex()) {
            checkCancelled()
            status("$label ${++k}/16")
            crop(body, 256, bodySize, wy / 2, wx / 2, bw, bodyCrop)
            crop(lat0, 1024, latSize, wy / 8, wx / 8, lw, latCrop)
            tail.input(0).writeFloat(bodyCrop)
            tail.input(1).writeFloat(latCrop)
            tail.run()
            val window = tail.output(0).readFloat()  // [2, 416, 416]
            val ty = ti * Sharp.TILE
            val tx = tj * Sharp.TILE
            val oy = 2 * (ty - wy)
            val ox = 2 * (tx - wx)
            for (c in 0 until 2) for (y in 0 until t2) {
                System.arraycopy(window, c * ow * ow + (oy + y) * ow + ox, disparity, c * n * n + (2 * ty + y) * n + 2 * tx, t2)
            }
        }
        return disparity
    }

    private fun crop(src: FloatArray, channels: Int, size: Int, y0: Int, x0: Int, w: Int, out: FloatArray) {
        for (c in 0 until channels) for (y in 0 until w) {
            System.arraycopy(src, c * size * size + (y0 + y) * size + x0, out, c * w * w + y * w, w)
        }
    }

    private fun dump(name: String, data: FloatArray) {
        val dir = dumpDir ?: return
        dir.mkdirs()
        // Streamed in 4 MB chunks: a full copy would double the heap for the big tensors.
        val buf = java.nio.ByteBuffer.allocateDirect(1 shl 22).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        java.io.FileOutputStream(File(dir, "$name.f32")).channel.use { ch ->
            var i = 0
            while (i < data.size) {
                val n = minOf(data.size - i, buf.capacity() / 4)
                buf.clear()
                buf.asFloatBuffer().put(data, i, n)
                buf.limit(4 * n)
                while (buf.hasRemaining()) ch.write(buf)
                i += n
            }
        }
    }

    private fun checkCancelled() {
        if (cancelled()) throw java.util.concurrent.CancellationException("generation cancelled")
    }

    private inline fun <T> step(name: String, block: () -> T): T {
        checkCancelled()
        val t = SystemClock.elapsedRealtimeNanos()
        val result = block()
        val sum = synchronized(timings) {
            timings.put(name, timings.optDouble(name, 0.0) + seconds(t))
            timings.getDouble(name)
        }
        status("$name: %.2f s".format(sum))
        return result
    }

    private fun seconds(startNs: Long) = (SystemClock.elapsedRealtimeNanos() - startNs) / 1e9

    /** One compiled stage with its buffers, addressed by signature name. */
    private inner class Stage(val name: String, gpu: Boolean = true, report: Boolean = true) : AutoCloseable {
        private val model: CompiledModel
        private val inputs = LinkedHashMap<String, TensorBuffer>()
        private val outputs = LinkedHashMap<String, TensorBuffer>()
        private var closed = false

        init {
            val file = File(bundle, "$name.tflite")
            require(file.exists()) { "missing $file" }
            val options = CompiledModel.Options(if (gpu) Accelerator.GPU else Accelerator.CPU)
            if (gpu) {
                val dir = File(gpuCache, bundle.name).apply { mkdirs() }
                pruneStale(dir, file, cacheKey(file, gpuPrecision))
                options.gpuOptions = CompiledModel.GpuOptions(
                    precision = if (gpuPrecision == "fp32") CompiledModel.GpuOptions.Precision.FP32
                    else CompiledModel.GpuOptions.Precision.FP16,
                    serializationDir = dir.absolutePath,
                    // Size and mtime: a re-exported stage is often the same size, and a stale
                    // cache entry would silently run the old weights.
                    modelCacheKey = cacheKey(file, gpuPrecision),
                    serializeProgramCache = true,
                    serializeExternalTensors = true,
                )
            }
            if (report) status("$name: loading")
            val t = SystemClock.elapsedRealtimeNanos()
            model = CompiledModel.create(file.absolutePath, options, env)
            if (report) synchronized(timings) { timings.put("load_$name", seconds(t)) }
        }

        fun input(i: Int): TensorBuffer = inputs.getOrPut("args_$i") { model.createInputBuffer("args_$i") }

        fun output(i: Int): TensorBuffer = outputs.getOrPut("output_$i") { model.createOutputBuffer("output_$i") }

        fun run() {
            // Every output needs a buffer, including ones this caller never reads.
            var i = 0
            while (outputs.size < outputCount()) output(i++)
            model.run(inputs, outputs)
        }

        private fun outputCount() = OUTPUTS[name] ?: 1

        override fun close() {
            if (closed) return
            closed = true
            inputs.values.forEach { it.close() }
            outputs.values.forEach { it.close() }
            model.close()
        }
    }

    companion object {
        private val OUTPUTS = mapOf("patch_vit" to 3, "depth_decoder" to 6, "depth_decoder_fast" to 6)

        /** A stage's GPU cache key: size and mtime, as a re-exported stage is often the same size. */
        private fun cacheKey(stage: File, precision: String) =
            "${stage.nameWithoutExtension}-${stage.length()}-${stage.lastModified()}-$precision"

        /**
         * Deletes a stage's cached GPU programs made for other copies of it: a new key (the
         * model reinstalled or re-exported, another precision) writes a new cache file, and
         * the old one (each holds the stage's weights, up to 0.6 GB) was never used again.
         *
         * Also deletes a current entry far larger than the stage itself, to be rewritten on
         * the next load. Entries written on an earlier system build of the Pixel 9 came out
         * at twice the size (2.9 GB for the five stages instead of 1.46 GB) and loaded no
         * faster. Healthy entries measured: ViTs 609 MB (stage 609 MB), depth decoder 159 MB
         * (70 MB), Gaussian decoder 60 MB (17 MB), depth tail 24 MB (8 MB); the margin keeps
         * those and catches the doubled ViTs and depth decoder (1.4 of the 1.46 GB extra).
         */
        private fun pruneStale(dir: File, stage: File, key: String) {
            val name = stage.nameWithoutExtension
            dir.listFiles { f -> f.name.startsWith("$name-") }?.forEach { f ->
                if (!f.name.startsWith("${key}_") || f.length() > stage.length() * 3 / 2 + 100_000_000) f.delete()
            }
        }

        /**
         * [pruneStale] for every stage of `bundle` (fp16, the app's precision), plus caches
         * of stages no longer in the bundle and of other bundles. Cheap; run at app start.
         */
        fun pruneGpuCache(bundle: File, gpuCache: File, precision: String = "fp16") {
            val stages = bundle.listFiles { f -> f.extension == "tflite" }.orEmpty()
            gpuCache.listFiles()?.filter { it.isDirectory && it.name != bundle.name }?.forEach { it.deleteRecursively() }
            val dir = File(gpuCache, bundle.name)
            stages.forEach { pruneStale(dir, it, cacheKey(it, precision)) }
            val names = stages.map { it.nameWithoutExtension }
            dir.listFiles()?.filter { f -> names.none { f.name.startsWith("$it-") } }?.forEach { it.delete() }
        }
    }
}
