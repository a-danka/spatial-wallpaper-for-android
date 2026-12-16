package dev.spatialwallpaper.wallpaper

import android.content.Context
import android.graphics.Bitmap
import android.util.Half
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.pow

/**
 * The extension behind a reframed scene: a plane of splats just behind the farthest
 * content, coloured from the photo with its border painted by [Outpaint] (or, if the
 * model can't run, the photo's edges stretched outwards and heavily blurred). Turning or stepping back then shows soft colour beyond the photo
 * instead of nothing, so the view can widen instead of zooming in to hide the borders.
 * It also fills any hole the scene leaves with the colour around it.
 */
object Backdrop {
    /** How far the plane reaches past each border, as a fraction of the photo's size. */
    const val PAD = 0.25f
    /** Splats across the photo's width. */
    private const val CELLS = 48
    /** Splats across the photo's width when the border is painted by [Outpaint]. */
    private const val FINE_CELLS = 128
    /** Of [PAD], what the overscan may use: the outermost splats fade out. */
    val usablePad get() = PAD - 1.5f / CELLS

    /** Depth (m) of the plane for a scene: just behind its farthest content. */
    fun depth(scene: SceneGeometry) = scene.depthFar * 1.05f

    /** The scene as the overscan sees it with a backdrop: a larger "photo" at the plane's depth. */
    fun geometry(scene: SceneGeometry): Pair<SceneGeometry, EdgeDepths> {
        val d = depth(scene)
        val grow = 1f + 2f * usablePad
        val g = scene.copy(width = (scene.width * grow).toInt(), height = (scene.height * grow).toInt(), depthNear = d, depthFar = d)
        return g to EdgeDepths(d, d, d, d)
    }

    /** Writes `input` with the backdrop's splats in front of its own (drawn first: farthest). */
    fun write(context: Context, input: File, output: File, photo: File) {
        val bytes = input.readBytes()
        val header = ByteBuffer.wrap(bytes, 0, 64).order(ByteOrder.LITTLE_ENDIAN)
        val scene = readSceneGeometry(input)
        val count = header.getInt(8)
        val covScale = header.getFloat(48)
        val splats = splats(context, photo, scene, covScale)
        val out = ByteBuffer.allocate(bytes.size + splats.size).order(ByteOrder.LITTLE_ENDIAN)
        out.put(bytes, 0, 64)
        out.putInt(8, count + splats.size / 32)
        out.position(64)
        out.put(splats)
        out.put(bytes, 64, bytes.size - 64)
        val tmp = File(output.path + ".tmp")
        tmp.writeBytes(out.array())
        java.nio.file.Files.move(tmp.toPath(), output.toPath(), java.nio.file.StandardCopyOption.REPLACE_EXISTING)
    }

    private fun splats(context: Context, photo: File, scene: SceneGeometry, covScale: Float): ByteArray {
        val bitmap = android.graphics.ImageDecoder.decodeBitmap(android.graphics.ImageDecoder.createSource(photo)) { d, info, _ ->
            d.allocator = android.graphics.ImageDecoder.ALLOCATOR_SOFTWARE
            d.setTargetSampleSize(Integer.highestOneBit(maxOf(1, minOf(info.size.width, info.size.height) / 384)))
        }
        // The border painted by the model (fine cells, light blur), or else the photo's
        // edges stretched outwards (coarse cells, heavy blur).
        val extended = Outpaint.extend(context, bitmap, PAD)
        val cells = if (extended != null) FINE_CELLS else CELLS
        val cell = scene.width.toFloat() / cells  // source px per cell
        val padCells = kotlin.math.ceil(PAD * cells).toInt()
        val nx = cells + 2 * padCells
        val ny = kotlin.math.ceil(scene.height / cell).toInt() + 2 * padCells
        val rgb = Array(3) { FloatArray(nx * ny) }
        if (extended != null) {
            // Cell centres on the canvas (the photo plus PAD each side), averaged down in two steps.
            val half = Bitmap.createScaledBitmap(extended, nx * 2, ny * 2, true)
            val grid = Bitmap.createScaledBitmap(half, nx, ny, true)
            for (j in 0 until ny) for (i in 0 until nx) {
                // The grid spans exactly the canvas only if it is PAD wide each side; close enough
                // (padCells rounds up by under a cell).
                val c = grid.getPixel(i, j)
                for (k in 0 until 3) rgb[k][j * nx + i] = linear((c shr (16 - 8 * k)) and 0xFF)
            }
            extended.recycle(); half.recycle(); grid.recycle()
            for (k in 0 until 3) boxBlur(rgb[k], nx, ny, 1)
        } else {
            for (j in 0 until ny) for (i in 0 until nx) {
                val u = ((i - padCells + 0.5f) * cell / scene.width).coerceIn(0f, 1f)
                val v = ((j - padCells + 0.5f) * cell / scene.height).coerceIn(0f, 1f)
                val c = bitmap.getPixel((u * (bitmap.width - 1)).toInt(), (v * (bitmap.height - 1)).toInt())
                for (k in 0 until 3) rgb[k][j * nx + i] = linear((c shr (16 - 8 * k)) and 0xFF)
            }
            repeat(3) { for (k in 0 until 3) boxBlur(rgb[k], nx, ny, 2) }
        }
        bitmap.recycle()
        // One splat per cell on the plane, round and wide enough to blend with its neighbours.
        val d = depth(scene)
        val metresPerPx = d / scene.focalPx
        val sigma = 0.75f * cell * metresPerPx
        val buf = ByteBuffer.allocate(nx * ny * 32).order(ByteOrder.LITTLE_ENDIAN)
        val xx = Half.toHalf(sigma * sigma * covScale)
        val zz = Half.toHalf(0.01f * sigma * sigma * covScale)
        val zero = Half.toHalf(0f)
        for (j in 0 until ny) for (i in 0 until nx) {
            val u = (i - padCells + 0.5f) * cell - scene.width / 2f
            val v = (j - padCells + 0.5f) * cell - scene.height / 2f
            buf.putFloat(u * metresPerPx).putFloat(v * metresPerPx).putFloat(d)
            buf.putShort(xx).putShort(zero).putShort(zero).putShort(xx).putShort(zero).putShort(zz)
            val o = j * nx + i
            buf.putShort(Half.toHalf(rgb[0][o])).putShort(Half.toHalf(rgb[1][o]))
            buf.putShort(Half.toHalf(rgb[2][o])).putShort(Half.toHalf(0.99f))
        }
        return buf.array()
    }

    private fun linear(c: Int): Float {
        val v = c / 255f
        return if (v <= 0.04045f) v / 12.92f else ((v + 0.055f) / 1.055f).pow(2.4f)
    }

    /** Separable box blur with clamped edges, in place. */
    private fun boxBlur(a: FloatArray, w: Int, h: Int, r: Int) {
        val t = FloatArray(a.size)
        for (y in 0 until h) for (x in 0 until w) {
            var s = 0f
            for (k in -r..r) s += a[y * w + (x + k).coerceIn(0, w - 1)]
            t[y * w + x] = s / (2 * r + 1)
        }
        for (y in 0 until h) for (x in 0 until w) {
            var s = 0f
            for (k in -r..r) s += t[(y + k).coerceIn(0, h - 1) * w + x]
            a[y * w + x] = s / (2 * r + 1)
        }
    }
}
