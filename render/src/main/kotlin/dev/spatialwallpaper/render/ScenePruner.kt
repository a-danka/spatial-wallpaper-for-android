package dev.spatialwallpaper.render

import java.io.File

/**
 * Occlusion pruning and screen crop of a scene for one wallpaper framing, on the device
 * (native/prune.cpp; PLAN.md §5.2). Renders the scene front to back at the given
 * framebuffer size, overscan zoom and eye positions, exactly as [SplatRenderer] frames
 * it, and keeps the splats whose alpha * T reaches [threshold] somewhere.
 */
object ScenePruner {
    init {
        System.loadLibrary("spatialrender")
    }

    data class Result(val total: Int, val kept: Int, val seconds: Double)

    /**
     * @param width framebuffer width the renderer draws splats into (surface x render scale)
     * @param eyes eye positions in metres, the wallpaper's whole reachable range
     * @param edges border depths (edgeNearX, edgeNearY, edgeFarMax) written into the
     *   output header, measured before the crop removes the border splats
     */
    fun prune(
        input: File,
        output: File,
        width: Int,
        height: Int,
        zoom: Float,
        eyes: List<FloatArray>,
        edges: FloatArray,
        threshold: Float = 4f / 255f,
        /** Look-at depth (m) to frame with and store in the output header; null = keep the input's. */
        focus: Float? = null,
        /** Framing: the view's centre offset from the photo's centre (source px). */
        offsetX: Float = 0f,
        offsetY: Float = 0f,
    ): Result {
        val flat = FloatArray(eyes.size * 3).also { a -> eyes.forEachIndexed { i, e -> e.copyInto(a, 3 * i, 0, 3) } }
        val stats = DoubleArray(3)
        nativePrune(input.path, output.path, width, height, zoom, threshold, focus ?: 0f, offsetX, offsetY, flat, edges, stats)?.let { error(it) }
        return Result(stats[0].toInt(), stats[1].toInt(), stats[2])
    }

    /** One view for [measureHoles]: an eye position (m) and the overscan zoom used with it. */
    class HoleView(val x: Float, val y: Float, val z: Float, val zoom: Float)

    /**
     * Renders each view as [SplatRenderer] would and returns, per view, the fraction of
     * the inner window's pixels where more than [holeTransmittance] shows through: the
     * disocclusions SHARP's splats leave open as the eye moves (automatic depth).
     * [margin] of each dimension (half per side) is left out: the overscan covers the borders.
     */
    fun measureHoles(
        input: File,
        width: Int,
        height: Int,
        views: List<HoleView>,
        focus: Float? = null,
        offsetX: Float = 0f,
        offsetY: Float = 0f,
        margin: Float = 0.2f,
        holeTransmittance: Float = 0.1f,
    ): FloatArray {
        val flat = FloatArray(views.size * 4).also { a ->
            views.forEachIndexed { i, v -> a[4 * i] = v.x; a[4 * i + 1] = v.y; a[4 * i + 2] = v.z; a[4 * i + 3] = v.zoom }
        }
        val out = FloatArray(views.size)
        nativeMeasureHoles(input.path, width, height, focus ?: 0f, offsetX, offsetY, margin, holeTransmittance, flat, out)
            ?.let { error(it) }
        return out
    }

    @JvmStatic private external fun nativeMeasureHoles(
        input: String, width: Int, height: Int, focus: Float, offsetX: Float, offsetY: Float,
        margin: Float, holeTransmittance: Float, views: FloatArray, fractionsOut: FloatArray,
    ): String?

    @JvmStatic private external fun nativePrune(
        input: String, output: String, width: Int, height: Int, zoom: Float, threshold: Float, focus: Float,
        offsetX: Float, offsetY: Float, eyes: FloatArray, edges: FloatArray, statsOut: DoubleArray,
    ): String?
}
