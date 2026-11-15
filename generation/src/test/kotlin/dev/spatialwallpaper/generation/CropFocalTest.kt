package dev.spatialwallpaper.generation

import kotlin.math.sqrt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/**
 * The cropped-photo focal rule (PLAN.md section 8): a crop keeps the camera's EXIF size, so
 * the focal length must scale with the original frame's diagonal, not the crop's.
 */
class CropFocalTest {
    @Test
    fun aCropUsesTheOriginalDiagonal() {
        // The real Google Photos crop measured on the Pixel 9: 2068 x 3125 of 3072 x 4080.
        assertEquals(sqrt(3072.0 * 3072 + 4080.0 * 4080), cropAwareDiagonal(3072, 4080, 2068, 3125)!!, 1e-9)
    }

    @Test
    fun aSameAspectSizeChangeIsAResize() {
        assertNull(cropAwareDiagonal(3072, 4080, 1536, 2040))  // half size, same aspect
        assertNull(cropAwareDiagonal(3072, 4080, 3072, 4080))  // untouched
    }

    @Test
    fun missingOrSmallerExifSizesAreIgnored() {
        assertNull(cropAwareDiagonal(0, 0, 2068, 3125))  // no EXIF size
        assertNull(cropAwareDiagonal(2000, 3000, 2068, 3125))  // bigger than the "original"
    }
}
