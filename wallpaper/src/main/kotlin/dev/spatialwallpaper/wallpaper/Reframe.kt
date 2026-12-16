package dev.spatialwallpaper.wallpaper

import kotlin.math.cos
import kotlin.math.sin

/**
 * Reframing: the scene's resting viewpoint moved in 3D (the editor's Reframe tool). The
 * eye turns around the focus point (yaw sideways, pitch up or down) and moves closer or
 * further back; the tilt motion then plays around that viewpoint. Limits from holes
 * measured on five scenes (2026-12-12): about 10 degrees of turn and half the distance
 * closer stay nearly hole-free, while more than 20% back shows the photo's edges: a
 * reframed scene gets a [Backdrop] there.
 */
object Reframe {
    /** Largest turn either way (degrees). */
    const val MAX_ANGLE = 10f
    /** Dolly as a fraction of the focus distance: negative = back, positive = closer. */
    val DOLLY_RANGE = -0.35f..0.5f

    /** Most overscan a reframed view may add to the straight-on one (x 1.12): beyond it the scene goes soft. */
    const val ZOOM_BUDGET = 1.12f

    /**
     * [wanted], or the furthest view towards it whose overscan ([zoomOf]) stays within
     * [ZOOM_BUDGET] of the centre's: the turn comes back towards straight on, in the same
     * direction and at the same distance; if even straight on is too much, the dolly does.
     */
    fun limit(wanted: View, zoomOf: (View) -> Float): View {
        val budget = zoomOf(View()) * ZOOM_BUDGET
        if (budget <= 0f || zoomOf(wanted) <= budget) return wanted
        fun bisect(ok: (Float) -> Boolean): Float {
            var lo = 0f
            var hi = 1f
            repeat(12) {
                val mid = (lo + hi) / 2f
                if (ok(mid)) lo = mid else hi = mid
            }
            return lo
        }
        val still = View(0f, 0f, wanted.dolly)
        if (zoomOf(still) <= budget) {
            val t = bisect { zoomOf(View(wanted.yaw * it, wanted.pitch * it, wanted.dolly)) <= budget }
            return View(wanted.yaw * t, wanted.pitch * t, wanted.dolly)
        }
        val t = bisect { zoomOf(View(0f, 0f, wanted.dolly * it)) <= budget }
        return View(0f, 0f, wanted.dolly * t)
    }

    /** Directions [reach] measures (evenly around the circle, starting at yaw +). */
    const val DIRECTIONS = 24

    /**
     * How far (degrees) the view can turn in each of [DIRECTIONS] directions at [dolly]:
     * up to [MAX_ANGLE], less where the photo's edges would need more zoom. Direction k
     * is the turn (yaw, pitch) = r (cos a, sin a) with a = 2 pi k / DIRECTIONS.
     */
    fun reach(dolly: Float, zoomOf: (View) -> Float): FloatArray = FloatArray(DIRECTIONS) { k ->
        val a = 2.0 * Math.PI * k / DIRECTIONS
        val v = limit(View((MAX_ANGLE * cos(a)).toFloat(), (MAX_ANGLE * sin(a)).toFloat(), dolly), zoomOf)
        kotlin.math.hypot(v.yaw, v.pitch)
    }

    /** [reach] (a table from it) in the direction of turn (yaw, pitch), interpolated. */
    fun reachToward(table: FloatArray, yaw: Float, pitch: Float): Float {
        var a = kotlin.math.atan2(pitch.toDouble(), yaw.toDouble())
        if (a < 0) a += 2 * Math.PI
        val x = a / (2 * Math.PI) * table.size
        val i = x.toInt() % table.size
        val t = (x - kotlin.math.floor(x)).toFloat()
        return table[i] * (1 - t) + table[(i + 1) % table.size] * t
    }

    data class View(val yaw: Float = 0f, val pitch: Float = 0f, val dolly: Float = 0f) {
        val isCentre get() = yaw == 0f && pitch == 0f && dolly == 0f
    }

    /**
     * The resting eye (m, renderer space: x right, y down, z into the scene) for [view]
     * of a scene looking at depth [focus]; closer stops short of the nearest content.
     */
    fun eye(view: View, focus: Float, near: Float): FloatArray {
        if (view.isCentre) return floatArrayOf(0f, 0f, 0f)
        val yaw = Math.toRadians(view.yaw.toDouble())
        val pitch = Math.toRadians(view.pitch.toDouble())
        val x = (focus * sin(yaw) * cos(pitch)).toFloat()
        val y = (-focus * sin(pitch)).toFloat()  // pitch up = the eye rises, looking down
        val z = (focus * (1 - cos(yaw) * cos(pitch))).toFloat() + view.dolly * focus
        return floatArrayOf(x, y, z.coerceAtMost(0.6f * near))
    }

    /**
     * Rewrites a scene file's splats back to front as seen from [eye] looking at [focus]:
     * the renderer blends in file order, which SHARP sorted for the photo's own camera.
     */
    fun sortFor(file: java.io.File, eye: FloatArray, focus: Float) {
        val bytes = file.readBytes()
        val buf = java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        val count = buf.getInt(8)
        // View direction: from the eye to the focus point (0, 0, focus).
        val dx = -eye[0]; val dy = -eye[1]; val dz = focus - eye[2]
        val n = kotlin.math.sqrt(dx * dx + dy * dy + dz * dz)
        val keys = LongArray(count) { i ->
            val o = 64 + 32 * i
            val depth = ((buf.getFloat(o) - eye[0]) * dx + (buf.getFloat(o + 4) - eye[1]) * dy +
                (buf.getFloat(o + 8) - eye[2]) * dz) / n
            // Farthest first: sort ascending on the negated depth (positive floats order as their bits).
            (java.lang.Float.floatToRawIntBits(maxOf(0f, 1e4f - depth)).toLong() shl 32) or i.toLong()
        }
        keys.sort()
        val out = bytes.copyOf()
        for (k in 0 until count) {
            val i = (keys[k] and 0xFFFFFFFFL).toInt()
            System.arraycopy(bytes, 64 + 32 * i, out, 64 + 32 * k, 32)
        }
        val tmp = java.io.File(file.path + ".sort")
        tmp.writeBytes(out)
        java.nio.file.Files.move(tmp.toPath(), file.toPath(), java.nio.file.StandardCopyOption.REPLACE_EXISTING)
    }
}
