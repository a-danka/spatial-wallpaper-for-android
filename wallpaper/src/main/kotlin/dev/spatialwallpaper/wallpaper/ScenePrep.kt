package dev.spatialwallpaper.wallpaper

import android.util.Log
import dev.spatialwallpaper.render.ScenePruner
import java.io.File

/**
 * Fits a freshly generated scene to this phone's wallpaper (PLAN.md §5.2): occlusion
 * pruning and screen crop for the framing the engine will use, the same overscan zoom
 * and render scale ([overscanZoom], [renderScaleFor]) and every eye [TiltCamera] can
 * reach: 5 x 5 over tilt + page parallax, and 3 x 3 at the full launcher dolly.
 *
 * The border depths are measured on the full scene and stored in the output header:
 * the crop removes the border splats the engine would otherwise measure them from,
 * and its overscan (hence this framing) must not change after pruning.
 */
object ScenePrep {
    private const val TAG = "SpatialPrep"

    /** Smallest alpha * T a splat must reach somewhere to be kept (PLAN.md §5.2). */
    const val THRESHOLD = 4f / 255f

    fun prepare(
        full: File,
        out: File,
        screenWidth: Int,
        screenHeight: Int,
        threshold: Float = THRESHOLD,
        /** Fraction of the screen resolution to evaluate at; null = the motion render scale. */
        evalScale: Float? = null,
        /** The scene's depth intensity (TiltCamera): sets the reachable eyes and the overscan. */
        intensity: Float = Scenes.DEFAULT_INTENSITY,
        /** Look-at depth (m), the point that stays still; null = SHARP's default from the header. */
        focus: Float? = null,
        /** Framing: the view's centre offset from the photo's centre (source px). */
        offsetX: Float = 0f,
        offsetY: Float = 0f,
        /** Reframing: the resting viewpoint the motion plays around. */
        view: Reframe.View = Reframe.View(),
        /** The photo to put a [Backdrop] behind the scene from; null = none. */
        backdrop: File? = null,
        /** For the backdrop's outpainting model (assets). */
        context: android.content.Context? = null,
    ): ScenePruner.Result {
        val scene = readSceneGeometry(full).let { if (focus != null) it.copy(focus = focus) else it }
        val edges = edgeDepths(full, scene)
        val camera = TiltCamera(intensity = intensity)
        val base = Reframe.eye(view, scene.focus, scene.depthNear)
        // The overscan covers the motion around the reframed viewpoint, either way.
        val eyeX = camera.maxEyeXFraction * scene.maxLateral + kotlin.math.abs(base[0])
        val eyeY = camera.maxEyeYFraction * scene.maxLateral + kotlin.math.abs(base[1])
        val dolly = camera.maxDollyFraction * scene.maxMedial + maxOf(0f, -base[2])
        val reachX = camera.maxEyeXFraction * scene.maxLateral
        val reachY = camera.maxEyeYFraction * scene.maxLateral
        val dollyReach = camera.maxDollyFraction * scene.maxMedial
        // Another screen shape has other slack: keep the framing within it.
        val (slackX, slackY) = frameSlack(scene, edges, screenWidth, screenHeight, eyeX, eyeY, dolly)
        val ox = offsetX.coerceIn(-slackX, slackX)
        val oy = offsetY.coerceIn(-slackY, slackY)
        // With a backdrop, its border is what must stay off screen (it covers the photo's).
        val zoom = if (backdrop == null) overscanZoom(scene, edges, screenWidth, screenHeight, eyeX, eyeY, dolly, ox, oy)
            else Backdrop.geometry(scene).let { (g, e) -> overscanZoom(g, e, screenWidth, screenHeight, eyeX, eyeY, dolly, ox, oy) }
        val scale = evalScale ?: renderScaleFor(scene, screenWidth, screenHeight, zoom)
        // As SplatRenderer sizes its offscreen target.
        val width = maxOf(1, (screenWidth * scale + 0.5f).toInt())
        val height = maxOf(1, (screenHeight * scale + 0.5f).toInt())

        fun grid(n: Int, z: Float) = (0 until n).flatMap { j ->
            (0 until n).map { i ->
                val u = if (n == 1) 0f else 2f * i / (n - 1) - 1f
                val v = if (n == 1) 0f else 2f * j / (n - 1) - 1f
                floatArrayOf(base[0] + u * reachX, base[1] + v * reachY, base[2] + z)
            }
        }
        val eyes = grid(5, 0f) + grid(3, -dollyReach)
        val result = ScenePruner.prune(
            full, out, width, height, zoom, eyes,
            edges = floatArrayOf(edges.xNear, edges.yNear, maxOf(edges.xFar, edges.yFar)),
            threshold = threshold,
            focus = focus,
            offsetX = ox,
            offsetY = oy,
        )
        if (backdrop != null) Backdrop.write(requireNotNull(context) { "a backdrop needs a context" }, out, out, backdrop)  // the zoom above counts on it
        if (!view.isCentre) Reframe.sortFor(out, base, scene.focus)
        Log.i(TAG, "${full.name}: ${result.kept}/${result.total} splats kept at ${width}x$height, " +
            "zoom %.3f, %d eyes, %.1f s".format(zoom, eyes.size, result.seconds))
        return result
    }
}
