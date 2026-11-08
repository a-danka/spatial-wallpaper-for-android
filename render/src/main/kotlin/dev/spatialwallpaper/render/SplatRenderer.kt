package dev.spatialwallpaper.render

import android.view.Surface

/** Scene metadata from the .spscene header, plus the framebuffer size. */
data class SceneInfo(
    val splats: Int,
    val focalPx: Float,
    val width: Int,
    val height: Int,
    val depthNear: Float,
    val focus: Float,
    val depthFar: Float,
    /** SHARP's maximum lateral eye offset (m): 8% of the image diagonal at the nearest depth. */
    val maxLateral: Float,
    val maxMedial: Float,
    val framebufferWidth: Int,
    val framebufferHeight: Int,
)

/**
 * Vulkan renderer for a presorted SHARP scene (.spscene v1) on one Surface.
 * Not thread-safe: create, draw and close from one thread.
 */
class SplatRenderer private constructor(private var handle: Long) : AutoCloseable {
    private val stats = DoubleArray(6)

    /** GPU time of the previous frame in ms (-1 if unknown) and CPU time of this draw. */
    val lastGpuMs get() = stats[0]
    val lastCpuMs get() = stats[1]

    /** GPU time of the previous frame's compute passes in ms (-1 if unknown). */
    val lastProjectMs get() = stats[2]

    /** Splats drawn in the previous frame (-1 if unknown). */
    val lastVisible get() = stats[3].toLong()

    /** The last draw: 0 drawn, 1 not drawn but recovered (draw again), 2 renderer unusable. */
    val lastStatus get() = stats[4].toInt()

    /** The failing Vulkan call's VkResult when [lastStatus] isn't 0. */
    val lastVkResult get() = stats[5].toInt()

    val scene: SceneInfo
        get() = nativeSceneInfo(handle).let {
            SceneInfo(
                it[0].toInt(), it[1], it[2].toInt(), it[3].toInt(), it[4], it[5], it[6], it[7], it[8],
                it[9].toInt(), it[10].toInt(),
            )
        }

    /** Draws and presents one frame with the eye at (x, y, z) metres; zoom scales the focal length. */
    fun draw(x: Float, y: Float, z: Float = 0f, zoom: Float = 1f) {
        nativeDraw(handle, x, y, z, zoom, stats)
    }

    /** Renders splats at this fraction (0.1-1) of the surface resolution, then upsamples. */
    fun setRenderScale(scale: Float) {
        nativeSetRenderScale(handle, scale)?.let { error(it) }
    }

    /** Cost probes: 0 normal, 1 cull every splat, 2 clamp quads to 1 px, 3 flat fragments. */
    fun setDebugMode(mode: Int) = nativeSetDebugMode(handle, mode)

    /** Framing: the view's centre moved by (x, y) source pixels from the photo's centre. */
    fun setFrameOffset(x: Float, y: Float) = nativeSetFrameOffset(handle, x, y)

    /** Look-at depth (m), the point that stays still; the scene header's until set. */
    fun setFocus(focus: Float) = nativeSetFocus(handle, focus)

    /** The scene's colours have Display P3 primaries (from a P3 photo): shown converted to sRGB. */
    fun setDisplayP3(p3: Boolean) = nativeSetDisplayP3(handle, p3)

    /** Alpha below which a splat draws nothing (SHARP's 1/255); higher = smaller quads. */
    fun setAlphaCutoff(cutoff: Float) = nativeSetAlphaCutoff(handle, cutoff)

    /** A soft band of light over the scene at `depth` (m); `strength` 0 (none) to 1. */
    fun setHighlight(depth: Float, strength: Float) = nativeSetHighlight(handle, depth, strength)

    /** The highlight's colour, linear RGB 0..1. */
    fun setHighlightColor(r: Float, g: Float, b: Float) = nativeSetHighlightColor(handle, r, g, b)

    fun resize(surface: Surface) {
        nativeResize(handle, surface)?.let { error(it) }
    }

    override fun close() {
        if (handle != 0L) nativeDestroy(handle)
        handle = 0L
    }

    companion object {
        init {
            System.loadLibrary("spatialrender")
        }

        fun create(surface: Surface, scenePath: String): SplatRenderer {
            val error = arrayOfNulls<String>(1)
            val handle = nativeCreate(surface, scenePath, error)
            check(handle != 0L) { "SplatRenderer: ${error[0]}" }
            return SplatRenderer(handle)
        }

        @JvmStatic private external fun nativeCreate(surface: Surface, scenePath: String, errorOut: Array<String?>): Long
        @JvmStatic private external fun nativeResize(handle: Long, surface: Surface): String?
        @JvmStatic private external fun nativeDraw(handle: Long, x: Float, y: Float, z: Float, zoom: Float, statsOut: DoubleArray)
        @JvmStatic private external fun nativeSceneInfo(handle: Long): FloatArray
        @JvmStatic private external fun nativeSetRenderScale(handle: Long, scale: Float): String?
        @JvmStatic private external fun nativeSetDebugMode(handle: Long, mode: Int)
        @JvmStatic private external fun nativeSetFrameOffset(handle: Long, x: Float, y: Float)
        @JvmStatic private external fun nativeSetFocus(handle: Long, focus: Float)
        @JvmStatic private external fun nativeSetDisplayP3(handle: Long, p3: Boolean)
        @JvmStatic private external fun nativeSetAlphaCutoff(handle: Long, cutoff: Float)
        @JvmStatic private external fun nativeSetHighlight(handle: Long, depth: Float, strength: Float)
        @JvmStatic private external fun nativeSetHighlightColor(handle: Long, r: Float, g: Float, b: Float)
        @JvmStatic private external fun nativeDestroy(handle: Long)
    }
}
