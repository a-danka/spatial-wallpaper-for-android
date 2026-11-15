package dev.spatialwallpaper.generation

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import java.io.File
import kotlin.math.floor
import kotlin.math.sqrt

/** Fixed tensor geometry of the exported stages (tools/convert/spconv/stages.py). */
object Sharp {
    const val IMAGE = 1536
    const val VIT = 384
    const val GRID = 24
    const val DIM = 1024
    const val TOKENS = DIM * GRID * GRID
    const val GAUSSIANS = 2 * 768 * 768
    const val ATTRS = 13  // x y z, cov xx xy xz yy yz zz, r g b, opacity

    // depth_tail tiling of the 768 grid: 192 px tiles in 208 px windows (8 px halo),
    // clamped inside the grid (stages.TileLayout).
    const val TILE = 192
    const val WINDOW = 208
    val windowStarts = intArrayOf(0, 184, 376, 560)
}

/**
 * How the 1536 / 768 / 384 pyramid is cut into 384 px ViT patches (spconv SpnLayout):
 * SHARP's default overlaps them (5 x 5 at 1536, 3 x 3 at 768: 35 patches); the "fast"
 * layout doesn't (4 x 4 and 2 x 2: 21 patches, ml-sharp's experimental no-overlap mode,
 * which needs its own depth_decoder export).
 */
enum class PatchLayout(val fullSide: Int, val halfSide: Int, val decoderStage: String) {
    OVERLAP(5, 3, "depth_decoder"),
    FAST(4, 2, "depth_decoder_fast");

    val full get() = fullSide * fullSide  // only these contribute lat0 / lat1
    val patches get() = full + halfSide * halfSide + 1
    val fullStride get() = (Sharp.IMAGE - Sharp.VIT) / (fullSide - 1)
    val halfStride get() = (Sharp.IMAGE / 2 - Sharp.VIT) / (halfSide - 1)
}

/** A decoded photo: packed ARGB pixels and SHARP's focal length estimate in pixels. */
class Photo(val pixels: IntArray, val width: Int, val height: Int, val focalPx: Float)

/**
 * Loads a photo as ml-sharp's `load_rgb` does: raw RGB values in the photo's own colour
 * space (no ICC conversion), EXIF orientation applied (3, 6, 8),
 * focal length from FocalLengthIn35mmFilm, else FocalLength (x 8.4 if below 10 mm),
 * else 30 mm, converted with the image diagonal against 36 x 24 mm.
 */
fun loadPhoto(file: File, focalPxOverride: Float? = null): Photo {
    val exif = runCatching { ExifInterface(file.path) }.getOrNull()
    var bitmap = BitmapFactory.decodeFile(file.path, BitmapFactory.Options().apply {
        inPreferredConfig = Bitmap.Config.ARGB_8888
        inScaled = false
    }) ?: error("cannot decode $file")
    val rotate = when (exif?.getAttributeInt(ExifInterface.TAG_ORIENTATION, 1)) {
        ExifInterface.ORIENTATION_ROTATE_180 -> 180f
        ExifInterface.ORIENTATION_ROTATE_90 -> 90f
        ExifInterface.ORIENTATION_ROTATE_270 -> 270f
        else -> 0f
    }
    val storedW = bitmap.width  // before rotation, as EXIF's PixelX/YDimension describe it
    val storedH = bitmap.height
    if (rotate != 0f) {
        bitmap = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, Matrix().apply { postRotate(rotate) }, false)
    }
    val w = bitmap.width
    val h = bitmap.height
    // Raw encoded values, as PIL gives ml-sharp: getPixels would convert from the
    // photo's colour space (e.g. Display P3) to sRGB and feed the model another image.
    val raw = java.nio.ByteBuffer.allocateDirect(bitmap.rowBytes * h)
    bitmap.copyPixelsToBuffer(raw)
    val rowBytes = bitmap.rowBytes
    bitmap.recycle()
    val pixels = IntArray(w * h)
    for (y in 0 until h) for (x in 0 until w) {
        val o = y * rowBytes + 4 * x  // ARGB_8888 is laid out R, G, B, A in memory
        pixels[y * w + x] = (0xFF shl 24) or ((raw.get(o).toInt() and 0xFF) shl 16) or
            ((raw.get(o + 1).toInt() and 0xFF) shl 8) or (raw.get(o + 2).toInt() and 0xFF)
    }

    var f35 = exif?.getAttributeDouble(ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, 0.0) ?: 0.0
    var fromExif = true
    if (f35 < 1.0) {
        f35 = exif?.getAttributeDouble(ExifInterface.TAG_FOCAL_LENGTH, 0.0) ?: 0.0
        if (f35 <= 0.0) {
            f35 = 30.0
            fromExif = false
        }
        if (f35 < 10.0) f35 *= 8.4
    }
    // The 35 mm equivalent describes the camera's full frame. A crop keeps that value, so
    // SHARP's rule (scaled by this image's diagonal) would give too short a focal length
    // and too little parallax (PLAN.md section 8, spike).
    val diag = if (fromExif) cropAwareDiagonal(exif, storedW, storedH) else null
    val focal = focalPxOverride
        ?: (f35 * (diag ?: sqrt(w.toDouble() * w + h.toDouble() * h)) / sqrt(36.0 * 36 + 24.0 * 24)).toFloat()
    return Photo(pixels, w, h, focal)
}

/**
 * The original frame's diagonal (px) when the EXIF size shows this image is a crop of it,
 * else null. A crop changes the aspect ratio and fits inside the original. A same-aspect
 * size change is taken as a resize, where scaling by this image's own diagonal is right:
 * a centre crop that keeps the aspect cannot be told from a resize.
 */
internal fun cropAwareDiagonal(exif: ExifInterface?, width: Int, height: Int): Double? = cropAwareDiagonal(
    exif?.getAttributeInt(ExifInterface.TAG_PIXEL_X_DIMENSION, 0) ?: 0,
    exif?.getAttributeInt(ExifInterface.TAG_PIXEL_Y_DIMENSION, 0) ?: 0,
    width, height,
)

/** [cropAwareDiagonal] from the EXIF size (`ow` x `oh`, 0 if absent): pure, for unit tests. */
internal fun cropAwareDiagonal(ow: Int, oh: Int, width: Int, height: Int): Double? {
    if (ow <= 0 || oh <= 0 || width > ow || height > oh) return null
    val aspectChange = (width.toDouble() / height) / (ow.toDouble() / oh)
    if (kotlin.math.abs(aspectChange - 1.0) < 0.01) return null
    return sqrt(ow.toDouble() * ow + oh.toDouble() * oh)
}

/**
 * pipeline.preprocess: RGB / 255 resized to 1536 x 1536 (aspect stretched), bilinear
 * with align_corners=True. Returns planar [3, 1536, 1536].
 */
fun resizeToModel(photo: Photo): FloatArray {
    val n = Sharp.IMAGE
    val out = FloatArray(3 * n * n)
    val w = photo.width
    val h = photo.height
    val sx = (w - 1).toFloat() / (n - 1)
    val sy = (h - 1).toFloat() / (n - 1)
    val x0 = IntArray(n)
    val x1 = IntArray(n)
    val fx = FloatArray(n)
    for (x in 0 until n) {
        val s = sx * x
        x0[x] = floor(s).toInt().coerceIn(0, w - 1)
        x1[x] = (x0[x] + 1).coerceAtMost(w - 1)
        fx[x] = s - x0[x]
    }
    val p = photo.pixels
    for (y in 0 until n) {
        val s = sy * y
        val y0 = floor(s).toInt().coerceIn(0, h - 1)
        val y1 = (y0 + 1).coerceAtMost(h - 1)
        val fy = s - y0
        val r0 = y0 * w
        val r1 = y1 * w
        for (x in 0 until n) {
            val a = p[r0 + x0[x]]; val b = p[r0 + x1[x]]; val c = p[r1 + x0[x]]; val d = p[r1 + x1[x]]
            val o = y * n + x
            for (ch in 0 until 3) {
                val shift = 16 - 8 * ch
                val va = ((a shr shift) and 0xFF) / 255f
                val vb = ((b shr shift) and 0xFF) / 255f
                val vc = ((c shr shift) and 0xFF) / 255f
                val vd = ((d shr shift) and 0xFF) / 255f
                val top = va + (vb - va) * fx[x]
                val bottom = vc + (vd - vc) * fx[x]
                out[ch * n * n + o] = top + (bottom - top) * fy
            }
        }
    }
    return out
}

/**
 * pipeline.make_vit_inputs: the [-1, 1] pyramid at 1536 / 768 / 384. The 0.5x and
 * 0.25x bilinear (align_corners=False) downsamples are exact 2x2 and centre-2x2-of-4x4
 * box filters.
 */
class Pyramid(image01: FloatArray) {
    val full = FloatArray(image01.size) { image01[it] * 2f - 1f }
    val half = boxDown(full, Sharp.IMAGE, 2, 0)
    val quarter = boxDown(full, Sharp.IMAGE, 4, 1)

    /** Writes ViT patch `index` (spn_encoder.split order: rows, then columns) into `out`. */
    fun patch(index: Int, out: FloatArray, layout: PatchLayout = PatchLayout.OVERLAP) {
        val v = Sharp.VIT
        val n0 = layout.full
        val n1 = layout.halfSide * layout.halfSide
        val (src, size, row, col) = when {
            index < n0 -> Quad(
                full, Sharp.IMAGE,
                (index / layout.fullSide) * layout.fullStride, (index % layout.fullSide) * layout.fullStride,
            )
            index < n0 + n1 -> Quad(
                half, Sharp.IMAGE / 2,
                ((index - n0) / layout.halfSide) * layout.halfStride, ((index - n0) % layout.halfSide) * layout.halfStride,
            )
            else -> Quad(quarter, v, 0, 0)
        }
        for (ch in 0 until 3) for (y in 0 until v) {
            System.arraycopy(src, ch * size * size + (row + y) * size + col, out, ch * v * v + y * v, v)
        }
    }

    private data class Quad(val src: FloatArray, val size: Int, val row: Int, val col: Int)

    private companion object {
        /** Averages a 2 x 2 block at offset `skip` inside each factor x factor cell. */
        fun boxDown(src: FloatArray, size: Int, factor: Int, skip: Int): FloatArray {
            val m = size / factor
            val out = FloatArray(3 * m * m)
            for (ch in 0 until 3) for (y in 0 until m) for (x in 0 until m) {
                val sy = y * factor + skip
                val sx = x * factor + skip
                val b = ch * size * size
                out[ch * m * m + y * m + x] = 0.25f * (src[b + sy * size + sx] + src[b + sy * size + sx + 1] +
                    src[b + (sy + 1) * size + sx] + src[b + (sy + 1) * size + sx + 1])
            }
            return out
        }
    }
}
