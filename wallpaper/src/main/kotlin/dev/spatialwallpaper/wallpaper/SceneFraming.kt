package dev.spatialwallpaper.wallpaper

import android.graphics.Bitmap
import android.util.Half
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt

/** The parts of the .spscene header that framing needs (see tools/convert/spconv/scene.py). */
data class SceneGeometry(
    val focalPx: Float,
    val width: Int,
    val height: Int,
    val depthNear: Float,
    val focus: Float,
    val depthFar: Float,
    /** SHARP's motion budget (m): largest lateral and medial eye offsets. */
    val maxLateral: Float,
    val maxMedial: Float,
    /** Border depths stored by the on-device pruner (header bytes 52-63), if any. */
    val storedEdges: EdgeDepths? = null,
)

/** Depth range (m) of the splats along the image's left/right and top/bottom borders. */
data class EdgeDepths(val xNear: Float, val xFar: Float, val yNear: Float, val yFar: Float)

/**
 * Scans the splats whose centres project (from the centre eye) within `band` of the
 * source image's border. These are what the motion could pull on screen, so their depths,
 * not the scene's, set the overscan. Falls back to the scene's range for an empty band.
 */
/** [edgeDepths] of a file, cached by path and modification time (the scan reads every splat). */
object EdgeDepthCache {
    private val cache = android.util.LruCache<String, EdgeDepths>(16)

    fun of(file: File, scene: SceneGeometry): EdgeDepths {
        val key = "${file.path}@${file.lastModified()}"
        return cache.get(key) ?: edgeDepths(file, scene).also { cache.put(key, it) }
    }
}

fun edgeDepths(file: File, scene: SceneGeometry, band: Float = 0.04f): EdgeDepths {
    var xn = Float.MAX_VALUE; var xf = 0f; var yn = Float.MAX_VALUE; var yf = 0f
    val bx = band * scene.width
    val by = band * scene.height
    RandomAccessFile(file, "r").use { raf ->
        val buf = raf.channel.map(FileChannel.MapMode.READ_ONLY, 0, raf.length()).order(ByteOrder.LITTLE_ENDIAN)
        val count = buf.getInt(8)
        for (i in 0 until count) {
            val o = 64 + 32 * i
            val z = buf.getFloat(o + 8)
            if (z <= 0.01f) continue
            val u = scene.focalPx * buf.getFloat(o) / z + scene.width / 2f
            val v = scene.focalPx * buf.getFloat(o + 4) / z + scene.height / 2f
            if (u < bx || u > scene.width - bx) { xn = min(xn, z); xf = max(xf, z) }
            if (v < by || v > scene.height - by) { yn = min(yn, z); yf = max(yf, z) }
        }
    }
    return EdgeDepths(
        if (xf > 0f) xn else scene.depthNear, if (xf > 0f) xf else scene.depthFar,
        if (yf > 0f) yn else scene.depthNear, if (yf > 0f) yf else scene.depthFar,
    )
}

/**
 * Overscan (PLAN.md §5.3): the focal-length multiplier that keeps the source image's
 * border off screen for every eye the wallpaper can reach. The renderer covers the screen
 * with the image (cover fit). Moving the eye sideways by e shifts content at depth d by
 * f * e * |1/d - 1/focus| source px; moving it back by b pulls content at depth d in
 * towards the centre by d / (d + b). Each axis uses the depths found along its own
 * borders (edgeDepths).
 */
fun overscanZoom(
    scene: SceneGeometry,
    edges: EdgeDepths,
    screenW: Int,
    screenH: Int,
    maxEyeX: Float,
    maxEyeY: Float,
    maxDollyBack: Float,
    /** Framing: the view's centre offset from the photo's centre (source px). */
    offsetX: Float = 0f,
    offsetY: Float = 0f,
): Float {
    if (screenW <= 0 || screenH <= 0) return 1f
    val cover = max(screenW / scene.width.toFloat(), screenH / scene.height.toFloat())
    fun axis(screen: Int, source: Int, near: Float, far: Float, maxEye: Float, offset: Float): Float {
        val visibleHalf = screen / (2f * cover)  // source px shown at zoom 1
        // An offset view centre has that much less margin towards one border.
        val edge = borderMargin(scene, source, near, far, maxEye, maxDollyBack) - abs(offset)
        return if (edge <= 0f) 4f else visibleHalf / edge
    }
    val zx = axis(screenW, scene.width, edges.xNear, edges.xFar, maxEyeX, offsetX)
    val zy = axis(screenH, scene.height, edges.yNear, edges.yFar, maxEyeY, offsetY)
    return (max(zx, zy) * 1.01f).coerceIn(1f, 4f)
}

/** How close (source px) a border can come to the view's centre at the motion limits. */
private fun borderMargin(scene: SceneGeometry, source: Int, near: Float, far: Float, maxEye: Float, maxDollyBack: Float): Float {
    val parallax = max(1f / near - 1f / scene.focus, 1f / scene.focus - 1f / far).coerceAtLeast(0f)
    val shift = scene.focalPx * maxEye * parallax  // source px
    val pullIn = near / (near + maxDollyBack)
    return (source / 2f) * pullIn - shift
}

/**
 * The largest framing offset (source px, each axis) that needs no more zoom than 1: what
 * the photo has beyond the screen's cover crop once the motion margin is taken off. A
 * landscape photo on a portrait screen has a lot sideways, none vertically.
 */
fun frameSlack(
    scene: SceneGeometry,
    edges: EdgeDepths,
    screenW: Int,
    screenH: Int,
    maxEyeX: Float,
    maxEyeY: Float,
    maxDollyBack: Float,
): Pair<Float, Float> {
    if (screenW <= 0 || screenH <= 0) return 0f to 0f
    val cover = max(screenW / scene.width.toFloat(), screenH / scene.height.toFloat())
    val x = borderMargin(scene, scene.width, edges.xNear, edges.xFar, maxEyeX, maxDollyBack) - screenW / (2f * cover)
    val y = borderMargin(scene, scene.height, edges.yNear, edges.yFar, maxEyeY, maxDollyBack) - screenH / (2f * cover)
    return max(0f, x) to max(0f, y)
}

/**
 * Render scale from the scene's detail on screen (PLAN.md §5.2 item 7). SHARP's
 * Gaussians sit on a 768 x 768 grid per layer stretched over the photo, so a grid cell
 * spans width / 768 by height / 768 source px; the finer axis sets the detail. Render
 * about 1.1 framebuffer px per cell: on the teaser photo (cell ~1 source px, cover
 * 3.24) that is the measured visually lossless 0.33. A 12 MP phone photo has cells of
 * 4-5 source px, so it needs far fewer pixels than the screen has.
 */
fun renderScaleFor(scene: SceneGeometry, screenW: Int, screenH: Int, zoom: Float): Float {
    val cover = max(screenW / scene.width.toFloat(), screenH / scene.height.toFloat())
    val cellPx = cover * zoom * min(scene.width, scene.height) / GRID  // screen px per grid cell
    return (1.1f / cellPx).coerceIn(0.25f, 1f)
}

private const val GRID = 768f

/**
 * A small sRGB picture of the scene from the centre eye, cropped to the screen's aspect:
 * every splat composited "over" in file order (back to front) into the cell its centre
 * projects to. Coarse, but enough for WallpaperColors.fromBitmap (Material You).
 */
// Lint HalfFloat: a false positive. Half.toFloat decodes the stored fp16 bits correctly.
@android.annotation.SuppressLint("HalfFloat")
fun sceneThumbnail(
    file: File,
    scene: SceneGeometry,
    aspect: Float,
    cellsAcross: Int = 48,
    offsetX: Float = 0f,  // framing, source px
    offsetY: Float = 0f,
): Bitmap {
    val cropW = min(scene.width.toFloat(), scene.height * aspect)
    val cropH = min(scene.height.toFloat(), scene.width / aspect)
    val w = cellsAcross
    val h = max(1, (cellsAcross * cropH / cropW).roundToInt())
    val rgb = FloatArray(w * h * 3)
    RandomAccessFile(file, "r").use { raf ->
        val buf = raf.channel.map(FileChannel.MapMode.READ_ONLY, 0, raf.length()).order(ByteOrder.LITTLE_ENDIAN)
        val count = buf.getInt(8)
        for (i in 0 until count) {
            val o = 64 + 32 * i
            val z = buf.getFloat(o + 8)
            if (z <= 0.01f) continue
            // Centre eye looks straight down +z, so the view is the identity.
            val u = scene.focalPx * buf.getFloat(o) / z + scene.width / 2f
            val v = scene.focalPx * buf.getFloat(o + 4) / z + scene.height / 2f
            val cx = ((u - offsetX - (scene.width - cropW) / 2f) / cropW * w).toInt()
            val cy = ((v - offsetY - (scene.height - cropH) / 2f) / cropH * h).toInt()
            if (cx !in 0 until w || cy !in 0 until h) continue
            val a = Half.toFloat(buf.getShort(o + 30)).coerceIn(0f, 1f)
            val c = 3 * (cy * w + cx)
            rgb[c] += (Half.toFloat(buf.getShort(o + 24)) - rgb[c]) * a
            rgb[c + 1] += (Half.toFloat(buf.getShort(o + 26)) - rgb[c + 1]) * a
            rgb[c + 2] += (Half.toFloat(buf.getShort(o + 28)) - rgb[c + 2]) * a
        }
    }
    fun srgb(x: Float): Int {
        val l = x.coerceIn(0f, 1f)
        val s = if (l <= 0.0031308f) 12.92f * l else 1.055f * l.pow(1f / 2.4f) - 0.055f
        return (s * 255f).roundToInt()
    }
    val pixels = IntArray(w * h) { p ->
        (0xFF shl 24) or (srgb(rgb[3 * p]) shl 16) or (srgb(rgb[3 * p + 1]) shl 8) or srgb(rgb[3 * p + 2])
    }
    return Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888)
}

/**
 * Depth (m) of what is at normalised photo position (u, v) in an unpruned scene: the
 * splats whose centres project (from the centre eye) within 1.5% of the photo's width
 * of it, opacity >= 0.3, and their 20th-percentile depth, so the front surface wins
 * over what's behind it. Null if nothing is there.
 */
// Lint HalfFloat: a false positive. Half.toFloat decodes the stored fp16 bits correctly.
@android.annotation.SuppressLint("HalfFloat")
fun depthAt(file: File, scene: SceneGeometry, u: Float, v: Float): Float? {
    val px = u * scene.width
    val py = v * scene.height
    val radius = 0.015f * scene.width
    val depths = ArrayList<Float>()
    RandomAccessFile(file, "r").use { raf ->
        val buf = raf.channel.map(FileChannel.MapMode.READ_ONLY, 0, raf.length()).order(ByteOrder.LITTLE_ENDIAN)
        val count = buf.getInt(8)
        for (i in 0 until count) {
            val o = 64 + 32 * i
            val z = buf.getFloat(o + 8)
            if (z <= 0.01f) continue
            if (Half.toFloat(buf.getShort(o + 30)) < 0.3f) continue
            val x = scene.focalPx * buf.getFloat(o) / z + scene.width / 2f - px
            val y = scene.focalPx * buf.getFloat(o + 4) / z + scene.height / 2f - py
            if (x * x + y * y <= radius * radius) depths.add(z)
        }
    }
    if (depths.isEmpty()) return null
    depths.sort()
    return depths[(depths.size * 0.2f).toInt().coerceAtMost(depths.size - 1)]
}

/** Reads the header fields above without creating a renderer. */
fun readSceneGeometry(file: File): SceneGeometry {
    RandomAccessFile(file, "r").use { raf ->
        val buf = raf.channel.map(FileChannel.MapMode.READ_ONLY, 0, 64).order(ByteOrder.LITTLE_ENDIAN)
        check(buf.getInt(0) == 0x43535053) { "not a .spscene file: $file" }  // "SPSC"
        return SceneGeometry(
            focalPx = buf.getFloat(12),
            width = buf.getInt(16),
            height = buf.getInt(20),
            depthNear = buf.getFloat(24),
            focus = buf.getFloat(28),
            depthFar = buf.getFloat(32),
            maxLateral = buf.getFloat(36),
            maxMedial = buf.getFloat(40),
            storedEdges = buf.getFloat(52).takeIf { it > 0f }?.let { nearX ->
                val farMax = buf.getFloat(60)
                EdgeDepths(nearX, farMax, buf.getFloat(56), farMax)
            },
        )
    }
}
