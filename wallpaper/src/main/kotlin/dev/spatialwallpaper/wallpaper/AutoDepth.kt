package dev.spatialwallpaper.wallpaper

import android.util.Log
import dev.spatialwallpaper.render.ScenePruner
import java.io.File

/**
 * Picks each scene's Depth from its own geometry (PLAN.md section 8, auto-depth).
 *
 * The more the eye moves, the more the background behind near objects is uncovered.
 * SHARP fills most of it with stretched splats, but where it can't, the scene shows
 * holes. They come with the smeared, torn look that makes too much depth look bad.
 * For each candidate Depth this renders the scene from the four tilt corners as the
 * wallpaper frames it (screen, focus, framing, overscan zoom) and measures the holes
 * in the inner 80% of the screen. The Depth chosen is the largest one whose worst
 * corner stays under [HOLE_LIMIT], and whose nearest or farthest content slides at most
 * [MAX_SHIFT] of the screen width at full tilt: heavy smearing covers holes instead of
 * opening them, so holes alone would allow far too much depth on a close-up whose
 * focus is behind it.
 */
object AutoDepth {
    private const val TAG = "SpatialAutoDepth"

    /** Depths measured; the choice is interpolated between them. */
    val SAMPLES = floatArrayOf(0.25f, 0.35f, 0.5f, 0.7f, 1f)

    /** Largest hole fraction (worst tilt corner) the chosen Depth may show. */
    const val HOLE_LIMIT = 0.0008f

    /**
     * Largest slide of the nearest or farthest content relative to the focus, at full
     * tilt, as a fraction of the screen width. The user's own Depth choices slid 4-7%.
     */
    const val MAX_SHIFT = 0.07f

    /** Render scale of the measurement (holes are a fraction, so roughly scale-free). */
    private const val EVAL_SCALE = 0.4f

    /**
     * Worst-corner hole fraction at each of [SAMPLES]; the Depth at which content slides
     * [MAX_SHIFT] of the screen width; the automatic Depth from both ([choose]).
     */
    class Measurement(val holes: FloatArray, val shiftCap: Float, val seconds: Double) {
        val depth: Float get() = choose(holes, shiftCap)
    }

    /** The Depth at which the nearest or farthest content slides [MAX_SHIFT] of the screen width. */
    fun shiftCap(scene: SceneGeometry, screenWidth: Int, screenHeight: Int): Float {
        val cover = maxOf(screenWidth / scene.width.toFloat(), screenHeight / scene.height.toFloat())
        val parallax = maxOf(1f / scene.depthNear - 1f / scene.focus, 1f / scene.focus - 1f / scene.depthFar)
        val shiftPerDepth = scene.focalPx * cover * scene.maxLateral * parallax / screenWidth
        return if (shiftPerDepth > 0f) MAX_SHIFT / shiftPerDepth else Float.MAX_VALUE
    }

    fun measure(
        full: File,
        screenWidth: Int,
        screenHeight: Int,
        focus: Float? = null,
        offsetX: Float = 0f,
        offsetY: Float = 0f,
    ): Measurement {
        val start = System.nanoTime()
        val scene = readSceneGeometry(full).let { if (focus != null) it.copy(focus = focus) else it }
        val edges = edgeDepths(full, scene)
        val views = SAMPLES.flatMap { intensity ->
            // Framing and overscan as ScenePrep fits the scene for this Depth.
            val camera = TiltCamera(intensity = intensity)
            val eyeX = camera.maxEyeXFraction * scene.maxLateral
            val eyeY = camera.maxEyeYFraction * scene.maxLateral
            val dolly = camera.maxDollyFraction * scene.maxMedial
            val (slackX, slackY) = frameSlack(scene, edges, screenWidth, screenHeight, eyeX, eyeY, dolly)
            val ox = offsetX.coerceIn(-slackX, slackX)
            val oy = offsetY.coerceIn(-slackY, slackY)
            val zoom = overscanZoom(scene, edges, screenWidth, screenHeight, eyeX, eyeY, dolly, ox, oy)
            // The tilt corners (the launcher's page parallax and dolly left out: the lock
            // screen has neither, and tilt is what the eye watches).
            val reach = intensity * scene.maxLateral
            listOf(1f to 1f, 1f to -1f, -1f to 1f, -1f to -1f).map { (sx, sy) ->
                ScenePruner.HoleView(sx * reach, sy * reach, 0f, zoom)
            }
        }
        val width = maxOf(1, (screenWidth * EVAL_SCALE + 0.5f).toInt())
        val height = maxOf(1, (screenHeight * EVAL_SCALE + 0.5f).toInt())
        // The framing offset is the same for every Depth unless clamped; measure with the
        // unclamped one (the clamp only matters at the far end of the slack).
        val fractions = ScenePruner.measureHoles(full, width, height, views, focus, offsetX, offsetY)
        val holes = FloatArray(SAMPLES.size) { i -> (0 until 4).maxOf { fractions[4 * i + it] } }
        val seconds = (System.nanoTime() - start) / 1e9
        val m = Measurement(holes, shiftCap(scene, screenWidth, screenHeight), seconds)
        Log.i(TAG, "${full.name}: holes ${holes.joinToString { "%.4f".format(it) }} at Depth " +
            "${SAMPLES.joinToString()}, slide cap %.2f: Depth %.2f (%.1f s)".format(m.shiftCap, m.depth, seconds))
        return m
    }

    /**
     * The largest Depth (on the slider's 0.05 steps) up to [cap] whose interpolated
     * worst-corner holes stay under [limit]; the smallest Depth if even that one fails.
     */
    fun choose(holes: FloatArray, cap: Float = Float.MAX_VALUE, limit: Float = HOLE_LIMIT): Float {
        val range = Scenes.INTENSITY_RANGE
        var best = range.start
        var d = range.start
        while (d <= minOf(range.endInclusive, cap) + 1e-4f) {
            if (holesAt(holes, d) <= limit) best = d
            else break
            d += 0.05f
        }
        return (Math.round(best * 20f) / 20f).coerceIn(range)
    }

    /** Hole fraction at Depth [d], linear between the [SAMPLES]. */
    fun holesAt(holes: FloatArray, d: Float): Float {
        if (d <= SAMPLES.first()) return holes.first()
        for (i in 1 until SAMPLES.size) {
            if (d <= SAMPLES[i]) {
                val t = (d - SAMPLES[i - 1]) / (SAMPLES[i] - SAMPLES[i - 1])
                return holes[i - 1] + t * (holes[i] - holes[i - 1])
            }
        }
        return holes.last()
    }
}
