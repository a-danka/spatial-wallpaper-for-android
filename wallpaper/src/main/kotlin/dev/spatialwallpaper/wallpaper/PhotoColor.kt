package dev.spatialwallpaper.wallpaper

/**
 * A photo's most telling vivid colour, for small marks drawn over it (the library's
 * "Reframed" label tints its icon with it). Pixels (ARGB) are binned by hue, each weighted
 * by how vivid it is, and the strongest hue wins; greys, near-blacks and washed-out pixels
 * don't count. The result is kept bright (value 0.95, saturation 0.45 to 0.85) so it reads
 * on a dark label. Null when the photo has no vivid colour (a grey or black-and-white one).
 * Plain Kotlin, so it is unit tested without Android.
 */
fun vividColor(pixels: IntArray): Int? {
    val bins = 24
    val weight = FloatArray(bins)
    val hueX = FloatArray(bins)  // hue as a vector, so a bin's mean is right around red's wrap
    val hueY = FloatArray(bins)
    val sat = FloatArray(bins)
    for (p in pixels) {
        val r = (p shr 16 and 0xFF) / 255f
        val g = (p shr 8 and 0xFF) / 255f
        val b = (p and 0xFF) / 255f
        val max = maxOf(r, g, b)
        val min = minOf(r, g, b)
        val c = max - min
        if (max < 0.2f || c == 0f) continue
        val s = c / max
        if (s < 0.25f) continue
        val h = when (max) {  // degrees
            r -> 60f * (((g - b) / c).mod(6f))
            g -> 60f * ((b - r) / c + 2f)
            else -> 60f * ((r - g) / c + 4f)
        }
        val w = s * max
        val i = (h / 360f * bins).toInt().coerceIn(0, bins - 1)
        val rad = Math.toRadians(h.toDouble())
        weight[i] += w
        hueX[i] += w * kotlin.math.cos(rad).toFloat()
        hueY[i] += w * kotlin.math.sin(rad).toFloat()
        sat[i] += w * s
    }
    // The strongest hue, counting its neighbours so a colour split across two bins still wins.
    var best = -1
    var bestScore = 0f
    for (i in 0 until bins) {
        val score = weight[i] + 0.5f * (weight[(i + 1) % bins] + weight[(i + bins - 1) % bins])
        if (score > bestScore) { bestScore = score; best = i }
    }
    // Too little colour to call it (under 2% of the photo, fully vivid): none.
    if (best < 0 || weight[best] < 0.02f * pixels.size) return null
    val hue = Math.toDegrees(kotlin.math.atan2(hueY[best], hueX[best]).toDouble()).toFloat().mod(360f)
    val s = (sat[best] / weight[best]).coerceIn(0.45f, 0.85f)
    return hsvToArgb(hue, s, 0.95f)
}

internal fun hsvToArgb(h: Float, s: Float, v: Float): Int {
    val c = v * s
    val x = c * (1 - kotlin.math.abs((h / 60f).mod(2f) - 1))
    val m = v - c
    val (r, g, b) = when ((h / 60f).toInt() % 6) {
        0 -> Triple(c, x, 0f)
        1 -> Triple(x, c, 0f)
        2 -> Triple(0f, c, x)
        3 -> Triple(0f, x, c)
        4 -> Triple(x, 0f, c)
        else -> Triple(c, 0f, x)
    }
    fun ch(f: Float) = ((f + m) * 255f + 0.5f).toInt().coerceIn(0, 255)
    return (0xFF shl 24) or (ch(r) shl 16) or (ch(g) shl 8) or ch(b)
}
