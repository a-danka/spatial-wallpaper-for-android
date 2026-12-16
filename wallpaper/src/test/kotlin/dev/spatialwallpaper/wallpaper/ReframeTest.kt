package dev.spatialwallpaper.wallpaper

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class ReframeTest {
    // Overscan growing with the turn: 1.0 straight on, +0.02 per degree.
    private val zoomOf = { v: Reframe.View -> 1f + 0.02f * kotlin.math.hypot(v.yaw, v.pitch) }

    @Test
    fun viewWithinTheZoomBudgetIsKept() {
        val v = Reframe.View(yaw = 4f, pitch = 2f)
        assertEquals(v, Reframe.limit(v, zoomOf))
    }

    @Test
    fun viewBeyondTheBudgetStopsWhereTheBudgetEnds() {
        // Budget 1.12 = 6 degrees of turn; the direction (yaw only) is kept.
        val v = Reframe.limit(Reframe.View(yaw = -10f), zoomOf)
        assertEquals(-6f, v.yaw, 0.01f)
        assertEquals(0f, v.pitch, 0f)
    }

    @Test
    fun reachIsTheBudgetInEveryDirection() {
        val table = Reframe.reach(0f, zoomOf)
        table.forEach { assertEquals(6f, it, 0.01f) }
        assertEquals(6f, Reframe.reachToward(table, -3f, 2f), 0.01f)
    }

    @Test
    fun reachTowardInterpolatesBetweenDirections() {
        val table = FloatArray(Reframe.DIRECTIONS) { if (it == 0) 10f else 4f }
        assertEquals(10f, Reframe.reachToward(table, 5f, 0f), 0.01f)
        // Half way between direction 0 and 1 (7.5 degrees round).
        val a = Math.toRadians(7.5)
        assertEquals(7f, Reframe.reachToward(table, kotlin.math.cos(a).toFloat(), kotlin.math.sin(a).toFloat()), 0.01f)
    }

    @Test
    fun sortPutsTheFarthestSplatFirstFromTheNewEye() {
        val file = File.createTempFile("reframe", ".spscene")
        val buf = ByteBuffer.allocate(64 + 3 * 32).order(ByteOrder.LITTLE_ENDIAN)
        buf.putInt(8, 3)
        // Three splats; from an eye far to the right, the one on the left is the farthest.
        floatArrayOf(-1f, 0f, 2f, 0f, 0f, 3f, 1f, 0f, 2f).toList().chunked(3).forEachIndexed { i, (x, y, z) ->
            buf.putFloat(64 + 32 * i, x); buf.putFloat(68 + 32 * i, y); buf.putFloat(72 + 32 * i, z)
            buf.putFloat(76 + 32 * i, i.toFloat())  // a tag to follow the splat
        }
        file.writeBytes(buf.array())
        Reframe.sortFor(file, floatArrayOf(3f, 0f, 0f), focus = 2f)
        val out = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        val tags = FloatArray(3) { out.getFloat(76 + 32 * it) }
        file.delete()
        assertArrayEquals(floatArrayOf(0f, 1f, 2f), tags, 0f)
    }
}
