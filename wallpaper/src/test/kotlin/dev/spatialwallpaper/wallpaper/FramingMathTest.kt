package dev.spatialwallpaper.wallpaper

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** Overscan zoom, framing slack and render scale (SceneFraming.kt), on the Pixel 9's screen. */
class FramingMathTest {
    private val screenW = 1080
    private val screenH = 2424

    // A 12 MP portrait photo, and the teaser's landscape one.
    private val portrait = SceneGeometry(2833f, 3072, 4080, depthNear = 0.6f, focus = 2f, depthFar = 10f, maxLateral = 0.08f, maxMedial = 0.08f)
    private val landscape = SceneGeometry(1600f, 1635, 748, depthNear = 1f, focus = 2f, depthFar = 20f, maxLateral = 0.1f, maxMedial = 0.1f)
    private val edges = EdgeDepths(xNear = 1f, xFar = 5f, yNear = 1f, yFar = 5f)

    @Test
    fun noMotionNeedsNoZoom() {
        val zoom = overscanZoom(portrait, edges, screenW, screenH, 0f, 0f, 0f)
        assertEquals(1.01f, zoom, 1e-4f)  // the 1% safety margin only
    }

    @Test
    fun moreMotionNeverNeedsLessZoom() {
        var last = 0f
        for (eye in floatArrayOf(0f, 0.01f, 0.02f, 0.04f, 0.08f)) {
            val zoom = overscanZoom(portrait, edges, screenW, screenH, eye, eye, 0.02f)
            assertTrue("eye $eye: zoom $zoom < $last", zoom >= last)
            assertTrue(zoom in 1f..4f)
            last = zoom
        }
    }

    @Test
    fun framingWithinTheSlackNeedsNoExtraZoom() {
        val eyeX = 0.015f
        val eyeY = 0.01f
        val dolly = 0.02f
        val (slackX, slackY) = frameSlack(landscape, edges, screenW, screenH, eyeX, eyeY, dolly)
        // A landscape photo on a portrait screen: plenty sideways, none vertically.
        assertTrue("slack x $slackX", slackX > 100f)
        assertEquals(0f, slackY, 0f)
        // Framing anywhere within the slack costs no zoom over the centred view (the
        // vertical axis may already need some for the motion); beyond it, it does.
        val centred = overscanZoom(landscape, edges, screenW, screenH, eyeX, eyeY, dolly)
        val atSlack = overscanZoom(landscape, edges, screenW, screenH, eyeX, eyeY, dolly, offsetX = slackX)
        assertEquals("zoom at the slack", centred, atSlack, 1e-4f)
        val beyond = overscanZoom(landscape, edges, screenW, screenH, eyeX, eyeY, dolly, offsetX = slackX + 100f)
        assertTrue("zoom beyond the slack: $beyond (centred $centred)", beyond > centred + 1e-3f)
    }

    @Test
    fun renderScaleFollowsDetail() {
        // The teaser: measured visually lossless at 0.33 (PLAN.md section 5.2).
        assertEquals(0.35f, renderScaleFor(landscape, screenW, screenH, 1f), 0.02f)
        // A 12 MP photo has coarser grid cells on screen, so it needs a higher scale.
        val photo = renderScaleFor(portrait, screenW, screenH, 1f)
        assertTrue("12 MP scale $photo", photo in 0.25f..1f && photo > 0.35f)
        // Zooming in makes cells larger on screen: never a higher scale.
        assertTrue(renderScaleFor(portrait, screenW, screenH, 2f) <= photo)
    }
}
