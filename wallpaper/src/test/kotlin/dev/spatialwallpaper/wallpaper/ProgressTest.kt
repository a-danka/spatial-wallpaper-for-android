package dev.spatialwallpaper.wallpaper

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** The generation service's status texts mapped to the app's plain-language progress. */
class ProgressTest {
    private fun run(vararg texts: String): List<Progress> {
        var p: Progress? = null
        return texts.map { t -> p.advance(t).also { p = it } }
    }

    @Test
    fun followsTheStagesInOrder() {
        val steps = run(
            "Starting", "preprocess: 0,10 s", "patch_vit 1/35", "patch_vit 35/35", "patch_vit: 19,8 s",
            "depth_tail 8/16", "depth_tail: 2,3 s", "gaussian_decoder: 4,4 s", "Finding the subject",
            "Choosing the depth for this photo", "Fitting the scene to this screen",
        )
        for (i in 1 until steps.size) assertTrue("step $i went back: ${steps[i - 1]} -> ${steps[i]}", steps[i].fraction >= steps[i - 1].fraction)
        assertEquals("Understanding depth", steps[2].label)
        assertEquals(0.05f + 0.65f / 35, steps[2].fraction, 1e-6f)
        assertEquals("Building the scene", steps[7].label)
        assertEquals("Finishing touches", steps.last().label)
        assertEquals(0.97f, steps.last().fraction, 1e-6f)
    }

    @Test
    fun neverGoesBackwards() {
        // A stage-load message or a late report must not pull the bar back.
        val steps = run("patch_vit 30/35", "image_vit: loading", "patch_vit 2/35", "preprocess: 0,1 s")
        assertTrue(steps.all { it.fraction == steps[0].fraction })
    }

    @Test
    fun unknownTextKeepsTheCurrentProgress() {
        val steps = run("depth_tail 4/16", "something unexpected")
        assertEquals(steps[0], steps[1])
    }

    @Test
    fun steadierDepthsMirroredPassStaysEarly() {
        // Lab A2: the mirrored pass reports depth_tta / depth_tta_tail, kept before the normal pass.
        val steps = run("depth_tta 35/35", "depth_tta_tail 16/16", "patch_vit 1/35")
        assertTrue(steps[0].fraction <= 0.35f + 1e-6f)
        assertEquals(steps[0], steps[1])  // the tail of the mirrored pass is not the normal depth tail
    }
}
