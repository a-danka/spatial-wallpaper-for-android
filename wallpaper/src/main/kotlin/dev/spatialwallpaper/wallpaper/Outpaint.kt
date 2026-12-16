package dev.spatialwallpaper.wallpaper

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel

/**
 * Paints what lies beyond a photo's borders with MI-GAN (Picsart AI Research, MIT; the
 * LiteRT build from litert-community, 16 MB in the app's assets), for the [Backdrop].
 * The photo goes in the middle of a larger canvas whose border is masked out, and the
 * model fills the border. Skies, grass, water and walls continue well; people and objects
 * cut by the edge don't.
 */
object Outpaint {
    private const val TAG = "SpatialOutpaint"
    private const val MODEL = "migan_fp16.tflite"
    private const val SIZE = 512

    /**
     * [photo] (upright) inside a canvas [pad] of its size larger on each side, the border
     * painted by the model: SIZE x SIZE pixels (the canvas squeezed to a square, as the
     * model works on one). Null if the model can't run.
     */
    @Synchronized
    fun extend(context: Context, photo: Bitmap, pad: Float): Bitmap? = runCatching {
        val start = System.nanoTime()
        // The canvas: the photo in the middle, its border black (masked out).
        val canvas = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        val inner = RectF(
            SIZE * pad / (1 + 2 * pad), SIZE * pad / (1 + 2 * pad),
            SIZE * (1 + pad) / (1 + 2 * pad), SIZE * (1 + pad) / (1 + 2 * pad),
        )
        Canvas(canvas).drawBitmap(photo, null, inner, Paint(Paint.FILTER_BITMAP_FLAG))
        val pixels = IntArray(SIZE * SIZE).also { canvas.getPixels(it, 0, SIZE, 0, 0, SIZE, SIZE) }
        // A pixel or two inside the photo's edge is masked too: resampling softens it.
        val x0 = inner.left.toInt() + 2; val x1 = inner.right.toInt() - 2
        val y0 = inner.top.toInt() + 2; val y1 = inner.bottom.toInt() - 2
        fun keep(x: Int, y: Int) = x in x0 until x1 && y in y0 until y1
        // Input [1, 4, 512, 512]: mask - 0.5, then rgb * mask with rgb in [-1, 1].
        val plane = SIZE * SIZE
        val input = FloatArray(4 * plane)
        for (y in 0 until SIZE) for (x in 0 until SIZE) {
            val i = y * SIZE + x
            val m = if (keep(x, y)) 1f else 0f
            val c = pixels[i]
            input[i] = m - 0.5f
            input[plane + i] = m * (((c shr 16) and 0xFF) / 127.5f - 1f)
            input[2 * plane + i] = m * (((c shr 8) and 0xFF) / 127.5f - 1f)
            input[3 * plane + i] = m * ((c and 0xFF) / 127.5f - 1f)
        }
        val model = CompiledModel.create(context.assets, MODEL, CompiledModel.Options(Accelerator.GPU), null)
        val output = try {
            val inputs = model.createInputBuffers()
            val outputs = model.createOutputBuffers()
            inputs[0].writeFloat(input)
            model.run(inputs, outputs)
            outputs[0].readFloat().also {
                inputs.forEach { b -> b.close() }
                outputs.forEach { b -> b.close() }
            }
        } finally {
            model.close()
        }
        // Keep the photo's own pixels; take the model's everywhere else.
        for (y in 0 until SIZE) for (x in 0 until SIZE) {
            val i = y * SIZE + x
            if (keep(x, y)) continue
            fun ch(k: Int) = ((output[k * plane + i] + 1f) * 127.5f).toInt().coerceIn(0, 255)
            pixels[i] = (0xFF shl 24) or (ch(0) shl 16) or (ch(1) shl 8) or ch(2)
        }
        canvas.setPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
        Log.i(TAG, "extended by %.0f%% each side in %.2f s".format(pad * 100, (System.nanoTime() - start) / 1e9))
        canvas
    }.onFailure { Log.e(TAG, "outpainting failed; the backdrop stretches the edges instead", it) }.getOrNull()
}
