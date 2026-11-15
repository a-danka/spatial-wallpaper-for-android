package dev.spatialwallpaper.generation

import android.util.Half
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt
import org.json.JSONObject

/** What packScene wrote; mirrors tools/convert/spconv/scene.py SceneInfo. */
data class PackedScene(
    val count: Int,
    val pruned: Int,
    val depthNear: Float,
    val focus: Float,
    val depthFar: Float,
    val maxLateral: Float,
    val maxMedial: Float,
    val covScale: Float,
    val bytes: Long,
) {
    fun toJson(): JSONObject = JSONObject()
        .put("count", count).put("pruned", pruned)
        .put("depth_near", depthNear.toDouble()).put("focus", focus.toDouble()).put("depth_far", depthFar.toDouble())
        .put("max_lateral", maxLateral.toDouble()).put("max_medial", maxMedial.toDouble())
        .put("cov_scale", covScale.toDouble()).put("bytes", bytes)
}

private const val MIN_OPACITY = 1f / 255f
private const val MIN_DEPTH_FOCUS = 2f
private const val FP16_TARGET_MAX = 16384.0

/**
 * Packs the compose stage's [N, 13] Gaussians into .spscene v1 exactly as `spconv scene`
 * does without its pruning options: camera metadata from the full scene (SHARP's depth
 * quantiles and motion budget), opacity < 1/255 dropped, sorted back to front, fp16
 * covariance times a power-of-two scale, 32 bytes per splat.
 */
fun packScene(g: FloatArray, photo: Photo, out: File): PackedScene {
    val n = g.size / Sharp.ATTRS
    val a = Sharp.ATTRS

    // utils/camera._compute_depth_quantiles: torch.quantile (linear) over z > 0.
    val depths = FloatArray(n).let { all ->
        var m = 0
        for (i in 0 until n) { val z = g[i * a + 2]; if (z > 0f) all[m++] = z }
        all.copyOf(m).also { it.sort() }
    }
    fun quantile(q: Double): Float {
        val pos = q * (depths.size - 1)
        val lo = floor(pos).toInt()
        val hi = minOf(lo + 1, depths.size - 1)
        return (depths[lo] + (depths[hi] - depths[lo]) * (pos - lo)).toFloat()
    }
    val near = quantile(0.001)
    val focus = max(MIN_DEPTH_FOCUS, quantile(0.1))
    val far = quantile(0.999)
    // utils/camera.compute_max_offset with TrajectoryParams() (max_disparity 0.08, max_zoom 0.15).
    val diagonal = sqrt((photo.width / photo.focalPx).pow(2) + (photo.height / photo.focalPx).pow(2))
    val maxLateral = 0.08f * diagonal * near
    val maxMedial = 0.15f * near

    // Keep, then sort back to front: largest z first.
    var kept = 0
    val keys = LongArray(n)
    var maxCov = 0.0
    for (i in 0 until n) {
        if (g[i * a + 12] < MIN_OPACITY) continue
        val zBits = max(g[i * a + 2], 0f).toRawBits().toLong()  // non-negative floats sort as ints
        keys[kept++] = (zBits shl 32) or i.toLong()
        for (k in 3 until 9) maxCov = max(maxCov, abs(g[i * a + k].toDouble()))
    }
    val order = keys.copyOf(kept).also { it.sort() }
    val covScale = 2.0.pow(floor(ln(FP16_TARGET_MAX / maxCov) / ln(2.0))).toFloat()

    val buf = ByteBuffer.allocateDirect(64 + 32 * kept).order(ByteOrder.LITTLE_ENDIAN)
    buf.put("SPSC".toByteArray(Charsets.US_ASCII)).putInt(1).putInt(kept)
        .putFloat(photo.focalPx).putInt(photo.width).putInt(photo.height)
        .putFloat(near).putFloat(focus).putFloat(far).putFloat(maxLateral).putFloat(maxMedial)
        .putInt(1)  // linear sRGB primaries
        .putFloat(covScale)
    buf.position(64)
    // Lint HalfFloat: a false positive. The fp16 bit pattern is wanted here, masked to 16 bits.
    @android.annotation.SuppressLint("HalfFloat")
    fun half(v: Float): Int = Half.toHalf(v).toInt() and 0xFFFF
    fun pair(lo: Float, hi: Float): Int = half(lo) or (half(hi) shl 16)
    for (k in kept - 1 downTo 0) {
        val o = (order[k] and 0xFFFFFFFFL).toInt() * a
        buf.putFloat(g[o]).putFloat(g[o + 1]).putFloat(g[o + 2])
        buf.putInt(pair(g[o + 3] * covScale, g[o + 4] * covScale))  // xx, xy
        buf.putInt(pair(g[o + 5] * covScale, g[o + 6] * covScale))  // xz, yy
        buf.putInt(pair(g[o + 7] * covScale, g[o + 8] * covScale))  // yz, zz
        buf.putInt(pair(g[o + 9], g[o + 10]))  // r, g
        buf.putInt(pair(g[o + 11], g[o + 12]))  // b, opacity
    }
    buf.flip()
    out.parentFile?.mkdirs()
    val tmp = File(out.path + ".tmp")
    FileOutputStream(tmp).channel.use { ch -> while (buf.hasRemaining()) ch.write(buf) }
    check(tmp.renameTo(out)) { "cannot move $tmp to $out" }
    return PackedScene(kept, n - kept, near, focus, far, maxLateral, maxMedial, covScale, out.length())
}
