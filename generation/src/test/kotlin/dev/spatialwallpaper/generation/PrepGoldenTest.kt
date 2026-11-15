package dev.spatialwallpaper.generation

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The phone's image preparation against the desktop pipeline (ml-sharp's resize, then the
 * 1536 / 768 / 384 pyramid and the 35 overlapping ViT patches). The golden values come
 * from `tools/convert/make_prep_golden.py`, which runs the desktop code on the same two
 * synthetic images (one smaller, one larger than 1536 px).
 */
class PrepGoldenTest {
    private class Case(val width: Int, val height: Int) {
        val image = ArrayList<Pair<Int, Float>>()
        val patches = ArrayList<Triple<Int, Int, Float>>()
    }

    private fun golden(): List<Case> {
        val text = javaClass.classLoader!!.getResourceAsStream("prep_golden.txt")!!.bufferedReader().readText()
        val cases = ArrayList<Case>()
        for (line in text.lineSequence()) {
            val f = line.split(' ')
            when (f[0]) {
                "case" -> cases.add(Case(f[1].toInt(), f[2].toInt()))
                "i" -> cases.last().image.add(f[1].toInt() to f[2].toFloat())
                "p" -> cases.last().patches.add(Triple(f[1].toInt(), f[2].toInt(), f[3].toFloat()))
            }
        }
        return cases
    }

    /** The same formula as make_prep_golden.pattern, as packed ARGB. */
    private fun pattern(width: Int, height: Int) = IntArray(width * height) { i ->
        val x = (i % width).toLong()
        val y = (i / width).toLong()
        val r = (x * 37 + y * 11) and 255
        val g = (x * x * 3 + y * y * 5 + x * y) and 255
        val b = (((x shr 2) xor (y shr 1)) * 7) and 255
        (0xFF shl 24) or (r.toInt() shl 16) or (g.toInt() shl 8) or b.toInt()
    }

    @Test
    fun resizeAndPatchesMatchTheDesktopPipeline() {
        val cases = golden()
        assertEquals(2, cases.size)
        for (case in cases) {
            val photo = Photo(pattern(case.width, case.height), case.width, case.height, 1000f)
            val image01 = resizeToModel(photo)
            var worst = 0f
            for ((index, value) in case.image) worst = maxOf(worst, kotlin.math.abs(image01[index] - value))
            assertTrue("${case.width}x${case.height} resize: worst difference $worst", worst < 2e-5f)

            val pyramid = Pyramid(image01)
            val patch = FloatArray(3 * Sharp.VIT * Sharp.VIT)
            var worstPatch = 0f
            for (p in 0 until PatchLayout.OVERLAP.patches) {
                pyramid.patch(p, patch, PatchLayout.OVERLAP)
                for ((q, index, value) in case.patches) if (q == p) {
                    worstPatch = maxOf(worstPatch, kotlin.math.abs(patch[index] - value))
                }
            }
            assertTrue("${case.width}x${case.height} patches: worst difference $worstPatch", worstPatch < 5e-5f)
        }
    }
}
