package dev.spatialwallpaper.wallpaper

import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The eye's spring (TiltCamera.step). The "shaking wallpaper" bug: one integration step per
 * frame diverges once a frame takes 80+ ms, and the eye swung metres back and forth after
 * a slow wake. The spring now integrates in substeps; these tests hold that in place.
 */
class TiltCameraTest {
    private val maxLateral = 0.08f

    private fun camera() = TiltCamera().apply {
        configure(maxLateral = maxLateral, maxMedial = 0.08f, pxPerMetre = 20_000f, pxPerMetreZ = 5_000f)
        setManual(1f, 0f)  // full tilt to one side, as the editor's drag does
    }

    private val target get() = Scenes.DEFAULT_INTENSITY * maxLateral

    @Test
    fun staysBoundedAndConvergesAtAnyFrameTime() {
        // 60 Hz, a dropped frame, a slow wake, and frames up to a second apart.
        for (dt in floatArrayOf(1 / 60f, 0.05f, 0.1f, 0.25f, 0.5f, 1f)) {
            val cam = camera()
            var largest = 0f
            repeat((3f / dt).toInt() + 5) {
                cam.step(dt)
                largest = maxOf(largest, abs(cam.eyeX))
                assertTrue("dt $dt: eye ${cam.eyeX} is not finite", cam.eyeX.isFinite())
            }
            // Critically damped: no real overshoot past the target.
            assertTrue("dt $dt: overshoot to $largest (target $target)", largest <= target * 1.02f)
            assertEquals("dt $dt: settled", target, cam.eyeX, target * 1e-3f)
        }
    }

    @Test
    fun settlesWithOneSharpFrameThenIdles() {
        val cam = camera()
        var action = FrameAction.MOTION
        var steps = 0
        while (action != FrameAction.FINAL && steps < 2_000) {
            action = cam.step(1 / 60f)
            if (action == FrameAction.MOTION) cam.markDrawn(false)
            steps++
        }
        assertEquals("never settled", FrameAction.FINAL, action)
        assertTrue("took $steps frames", steps < 120)  // under 2 s at 60 Hz
        cam.markDrawn(true)
        assertEquals(FrameAction.IDLE, cam.step(1 / 60f))
    }

    @Test
    fun noTiltNoMotion() {
        val cam = camera()
        cam.setManual(0f, 0f)
        repeat(10) { cam.step(1 / 60f) }
        assertEquals(0f, cam.eyeX, 0f)
        assertEquals(0f, cam.eyeY, 0f)
    }

    @Test
    fun centreReturnsToTheMiddleAndStays() {
        // Battery Saver mid-motion: tilted, on the last launcher page, zoomed out.
        val cam = camera()
        cam.setPage(1f)
        cam.setZoomOut(1f)
        repeat(120) { cam.step(1 / 60f) }
        assertTrue(abs(cam.eyeX) > 0f && cam.eyeZ < 0f)
        cam.centre()
        var action = FrameAction.MOTION
        var steps = 0
        while (action != FrameAction.FINAL && steps < 2_000) {
            action = cam.step(1 / 60f)
            if (action == FrameAction.MOTION) cam.markDrawn(false)
            steps++
        }
        assertEquals(FrameAction.FINAL, action)
        assertEquals(0f, cam.eyeX, 1e-6f)
        assertEquals(0f, cam.eyeY, 1e-6f)
        assertEquals(0f, cam.eyeZ, 1e-6f)
        cam.markDrawn(true)
        assertEquals("still: nothing more to draw", FrameAction.IDLE, cam.step(1 / 60f))
    }
}
