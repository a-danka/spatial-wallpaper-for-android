package dev.spatialwallpaper.wallpaper

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** The vivid colour picked from a photo for the library's "Reframed" label (PhotoColor.kt). */
class PhotoColorTest {
    private fun rgb(r: Int, g: Int, b: Int) = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    private fun hueOf(argb: Int): Float {
        val r = (argb shr 16 and 0xFF) / 255f
        val g = (argb shr 8 and 0xFF) / 255f
        val b = (argb and 0xFF) / 255f
        val max = maxOf(r, g, b)
        val c = max - minOf(r, g, b)
        return when (max) {
            r -> 60f * (((g - b) / c).mod(6f))
            g -> 60f * ((b - r) / c + 2f)
            else -> 60f * ((r - g) / c + 4f)
        }
    }

    @Test
    fun greyPhotoHasNone() {
        val pixels = IntArray(1000) { val v = it % 256; rgb(v, v, v) }
        assertNull(vividColor(pixels))
    }

    @Test
    fun aSmallVividAreaBeatsALargeDullOne() {
        // A sunset: mostly grey-blue haze, with a smaller strong orange band.
        val pixels = IntArray(1000) { if (it < 250) rgb(240, 140, 30) else rgb(120, 125, 140) }
        val hue = hueOf(vividColor(pixels)!!)
        assertEquals(31f, hue, 4f)
    }

    @Test
    fun redAcrossTheWrapStaysRed() {
        // Reds just either side of 0 degrees must not average to cyan.
        val pixels = IntArray(1000) { if (it % 2 == 0) rgb(230, 20, 40) else rgb(230, 40, 20) }
        val hue = hueOf(vividColor(pixels)!!)
        assertTrue("hue $hue", hue < 8f || hue > 352f)
    }

    @Test
    fun resultIsBrightForADarkLabel() {
        val pixels = IntArray(1000) { rgb(10, 60, 30) }  // a deep forest green
        val c = vividColor(pixels)!!
        val max = maxOf(c shr 16 and 0xFF, c shr 8 and 0xFF, c and 0xFF)
        assertTrue("max $max", max >= 240)
    }
}
