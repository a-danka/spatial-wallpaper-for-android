package dev.spatialwallpaper.wallpaper

import android.util.Half
import java.io.BufferedOutputStream
import java.io.File
import java.io.OutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Exports a scene (.spscene) as a standard 3D Gaussian splatting PLY, as ml-sharp's
 * `save_ply` writes it, for desktop viewers (SuperSplat and the like): per splat x, y, z;
 * f_dc_0..2 (the colour as a degree-0 spherical harmonic, of sRGB-encoded values, which
 * public renderers expect); opacity as a logit; scale_0..2 as log standard deviations;
 * rot_0..3 as a unit quaternion (w, x, y, z). Axes as SHARP's: x right, y down, z forward (m).
 *
 * The .spscene keeps each covariance (not scales and rotation): they are recovered by
 * an eigen-decomposition of the 3 x 3 covariance.
 */
object ScenePly {
    private const val SH_C0 = 0.28209479177387814f

    /** Writes `scene` to `out` (closed afterwards); `progress` gets 0..1. Returns the splat count. Blocking. */
    // Lint HalfFloat: a false positive. Half.toFloat decodes the stored fp16 bits correctly.
    @android.annotation.SuppressLint("HalfFloat")
    fun export(scene: File, out: OutputStream, progress: (Float) -> Unit = {}): Int {
        RandomAccessFile(scene, "r").use { raf ->
            val buf = raf.channel.map(FileChannel.MapMode.READ_ONLY, 0, raf.length()).order(ByteOrder.LITTLE_ENDIAN)
            check(buf.getInt(0) == 0x43535053) { "not a .spscene file: $scene" }
            val count = buf.getInt(8)
            val covScale = buf.getFloat(48)
            val header = buildString {
                append("ply\nformat binary_little_endian 1.0\n")
                append("comment Exported by Spatial Wallpaper (SHARP scene)\n")
                append("element vertex $count\n")
                for (p in listOf("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
                    "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")) append("property float $p\n")
                append("end_header\n")
            }
            BufferedOutputStream(out, 1 shl 20).use { stream ->
                stream.write(header.toByteArray(Charsets.US_ASCII))
                val record = ByteBuffer.allocate(14 * 4).order(ByteOrder.LITTLE_ENDIAN)
                val cov = DoubleArray(6)
                val values = DoubleArray(3)
                val vectors = Array(3) { DoubleArray(3) }
                for (i in 0 until count) {
                    val o = 64 + 32 * i
                    record.clear()
                    record.putFloat(buf.getFloat(o)).putFloat(buf.getFloat(o + 4)).putFloat(buf.getFloat(o + 8))
                    // Covariance halves: xx, xy, xz, yy, yz, zz (scaled by covScale).
                    for (k in 0 until 6) cov[k] = Half.toFloat(buf.getShort(o + 12 + 2 * k)).toDouble() / covScale
                    val r = Half.toFloat(buf.getShort(o + 24))
                    val g = Half.toFloat(buf.getShort(o + 26))
                    val b = Half.toFloat(buf.getShort(o + 28))
                    val opacity = Half.toFloat(buf.getShort(o + 30))
                    for (c in floatArrayOf(r, g, b)) record.putFloat((linearToSrgb(c) - 0.5f) / SH_C0)
                    val a = opacity.coerceIn(1e-6f, 1f - 1e-6f)
                    record.putFloat(ln(a / (1f - a)))
                    eigen(cov, values, vectors)
                    for (k in 0 until 3) record.putFloat((0.5 * ln(max(values[k], 1e-20))).toFloat())
                    val q = quaternion(vectors)
                    for (k in 0 until 4) record.putFloat(q[k].toFloat())
                    stream.write(record.array())
                    if (i % 65536 == 0) progress(i / count.toFloat())
                }
            }
            progress(1f)
            return count
        }
    }

    private fun linearToSrgb(c: Float): Float {
        val v = c.coerceIn(0f, 1f)
        return if (v <= 0.0031308f) 12.92f * v else 1.055f * v.pow(1f / 2.4f) - 0.055f
    }

    /**
     * Eigenvalues and eigenvectors (columns of `vectors`, as vectors[row][col]) of the
     * symmetric matrix (xx, xy, xz, yy, yz, zz), by cyclic Jacobi rotations.
     */
    private fun eigen(c: DoubleArray, values: DoubleArray, vectors: Array<DoubleArray>) {
        val m = arrayOf(
            doubleArrayOf(c[0], c[1], c[2]),
            doubleArrayOf(c[1], c[3], c[4]),
            doubleArrayOf(c[2], c[4], c[5]),
        )
        for (r in 0 until 3) for (k in 0 until 3) vectors[r][k] = if (r == k) 1.0 else 0.0
        repeat(12) {
            val off = abs(m[0][1]) + abs(m[0][2]) + abs(m[1][2])
            if (off < 1e-18) return@repeat
            for ((p, q) in arrayOf(0 to 1, 0 to 2, 1 to 2)) {
                if (abs(m[p][q]) < 1e-30) continue
                val theta = (m[q][q] - m[p][p]) / (2 * m[p][q])
                val t = (if (theta >= 0) 1.0 else -1.0) / (abs(theta) + sqrt(theta * theta + 1))
                val cs = 1 / sqrt(t * t + 1)
                val sn = t * cs
                for (k in 0 until 3) {  // m = J^T m J
                    val mkp = m[k][p]
                    val mkq = m[k][q]
                    m[k][p] = cs * mkp - sn * mkq
                    m[k][q] = sn * mkp + cs * mkq
                }
                for (k in 0 until 3) {
                    val mpk = m[p][k]
                    val mqk = m[q][k]
                    m[p][k] = cs * mpk - sn * mqk
                    m[q][k] = sn * mpk + cs * mqk
                }
                for (k in 0 until 3) {
                    val vkp = vectors[k][p]
                    val vkq = vectors[k][q]
                    vectors[k][p] = cs * vkp - sn * vkq
                    vectors[k][q] = sn * vkp + cs * vkq
                }
            }
        }
        for (k in 0 until 3) values[k] = m[k][k]
        // A proper rotation (determinant +1): flip the last axis if needed.
        val v = vectors
        val det = v[0][0] * (v[1][1] * v[2][2] - v[1][2] * v[2][1]) -
            v[0][1] * (v[1][0] * v[2][2] - v[1][2] * v[2][0]) +
            v[0][2] * (v[1][0] * v[2][1] - v[1][1] * v[2][0])
        if (det < 0) for (r in 0 until 3) v[r][2] = -v[r][2]
    }

    /** The rotation matrix's unit quaternion (w, x, y, z). */
    private fun quaternion(m: Array<DoubleArray>): DoubleArray {
        val trace = m[0][0] + m[1][1] + m[2][2]
        val q = DoubleArray(4)
        if (trace > 0) {
            val s = sqrt(trace + 1.0) * 2
            q[0] = 0.25 * s
            q[1] = (m[2][1] - m[1][2]) / s
            q[2] = (m[0][2] - m[2][0]) / s
            q[3] = (m[1][0] - m[0][1]) / s
        } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
            val s = sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
            q[0] = (m[2][1] - m[1][2]) / s
            q[1] = 0.25 * s
            q[2] = (m[0][1] + m[1][0]) / s
            q[3] = (m[0][2] + m[2][0]) / s
        } else if (m[1][1] > m[2][2]) {
            val s = sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
            q[0] = (m[0][2] - m[2][0]) / s
            q[1] = (m[0][1] + m[1][0]) / s
            q[2] = 0.25 * s
            q[3] = (m[1][2] + m[2][1]) / s
        } else {
            val s = sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
            q[0] = (m[1][0] - m[0][1]) / s
            q[1] = (m[0][2] + m[2][0]) / s
            q[2] = (m[1][2] + m[2][1]) / s
            q[3] = 0.25 * s
        }
        val n = sqrt(q.sumOf { it * it })
        for (k in 0 until 4) q[k] /= n
        return q
    }
}
