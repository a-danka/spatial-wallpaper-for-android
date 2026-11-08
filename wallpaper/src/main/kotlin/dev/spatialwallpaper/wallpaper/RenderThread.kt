package dev.spatialwallpaper.wallpaper

import android.os.Handler
import android.os.HandlerThread
import android.view.Choreographer
import android.view.Surface
import dev.spatialwallpaper.render.SplatRenderer

/**
 * Owns a [SplatRenderer] on a dedicated thread and drives it from that thread's
 * Choreographer. [onFrame] runs once per vsync while frames are requested and returns
 * whether another frame is needed (render on demand, PLAN.md §5.2).
 */
class RenderThread(
    @Volatile private var scenePath: String,
    private val onFrame: (renderer: SplatRenderer, frameTimeNanos: Long) -> Boolean,
    private val onError: (Throwable) -> Unit,
    /** Recovery events worth keeping (see [EventLog]). */
    private val onEvent: (String) -> Unit = {},
) {
    private val thread = HandlerThread("splat-render").apply { start() }
    private val handler = Handler(thread.looper)
    private var renderer: SplatRenderer? = null
    private var surface: Surface? = null  // the surface being drawn on, while valid
    private var looping = false
    private var wanted = false  // frames requested and not stopped (hidden): retries may resume them
    private var lastCreateMs = 0L

    // Shown or not (the player's visibility). Hidden for a few seconds, the renderer is
    // freed (scene, per-frame buffers, render target, Vulkan device: over 100 MB of GPU
    // memory, held all day by a lock-screen wallpaper and competing with generation); the
    // surface keeps showing its last frame, and the renderer is remade when frames are next
    // requested.
    private var active = true
    private val releaseIdle = Runnable {
        if (!active && renderer != null) {
            Choreographer.getInstance().removeFrameCallback(frameCallback)
            looping = false
            renderer?.close()
            renderer = null
            lastCreateMs = 0L
        }
    }

    private fun scheduleRelease() {
        handler.removeCallbacks(releaseIdle)
        if (!active) handler.postDelayed(releaseIdle, RELEASE_AFTER_MS)
    }

    /** Shown (keep the renderer) or hidden (free it after a few seconds). */
    fun setActive(shown: Boolean) = handler.post {
        active = shown
        if (shown) handler.removeCallbacks(releaseIdle) else scheduleRelease()
    }

    private val frameCallback = object : Choreographer.FrameCallback {
        override fun doFrame(frameTimeNanos: Long) {
            val r = renderer
            looping = r != null && runCatching { onFrame(r, frameTimeNanos) }.onFailure(onError).getOrDefault(false)
            if (r != null && r.lastStatus == 2) {
                // Device or surface lost: this renderer will never present again. Make a new
                // one on the same surface (it froze the wallpaper until the engine was remade).
                onEvent("renderer lost (VkResult ${r.lastVkResult}); remaking it")
                Choreographer.getInstance().removeFrameCallback(this)
                looping = false
                r.close()
                renderer = null
                retrySoon()
                return
            }
            if (looping) Choreographer.getInstance().postFrameCallback(this)
        }
    }

    /** Creates the renderer on the current surface if there is none (at most once a second). */
    private fun ensureRenderer(): Boolean {
        if (renderer != null) return true
        val s = surface?.takeIf { it.isValid } ?: return false
        val now = android.os.SystemClock.elapsedRealtime()
        if (now - lastCreateMs < 1000) return false
        lastCreateMs = now
        runCatching { renderer = SplatRenderer.create(s, scenePath) }.onFailure {
            onEvent("renderer creation failed: ${it.message}")
            onError(it)
            retrySoon()
        }
        return renderer != null
    }

    private fun retrySoon(): Boolean = handler.postDelayed({
        if (ensureRenderer() && wanted && !looping) {
            looping = true
            Choreographer.getInstance().postFrameCallback(frameCallback)
        }
    }, 1100)

    fun surfaceCreated(surface: Surface) = handler.post {
        this.surface = surface
        lastCreateMs = 0L
        ensureRenderer()
    }

    /** The scene for the next surface (before one exists). */
    fun setScenePath(path: String) = handler.post { scenePath = path }

    /** Replaces the scene: a new renderer on the same surface. */
    fun setScene(path: String, surface: Surface) = handler.post {
        scenePath = path
        this.surface = surface
        Choreographer.getInstance().removeFrameCallback(frameCallback)
        looping = false
        renderer?.close()
        renderer = null
        lastCreateMs = 0L
        ensureRenderer()
    }

    fun surfaceChanged(surface: Surface) = handler.post {
        this.surface = surface
        if (renderer == null) ensureRenderer()
        else runCatching { renderer?.resize(surface) }.onFailure {
            // A failed resize leaves no swapchain: start over on this surface.
            onEvent("resize failed: ${it.message}; remaking the renderer")
            onError(it)
            renderer?.close()
            renderer = null
            lastCreateMs = 0L
            ensureRenderer()
        }
    }

    /** Runs [block] with the renderer on the render thread, if it exists. */
    fun withRenderer(block: (SplatRenderer) -> Unit) = handler.post { renderer?.let(block) }

    /** Asks for frames until [onFrame] returns false. */
    fun requestFrames() = handler.post {
        wanted = true
        scheduleRelease()  // a redraw while hidden: free again afterwards
        if (!looping && ensureRenderer()) {
            looping = true
            Choreographer.getInstance().postFrameCallback(frameCallback)
        }
    }

    fun stopFrames() = handler.post {
        wanted = false
        Choreographer.getInstance().removeFrameCallback(frameCallback)
        looping = false
    }

    fun surfaceDestroyed() {
        // Block until the GPU is idle and the swapchain is gone: the Surface is invalid
        // once this callback returns.
        val done = java.util.concurrent.CountDownLatch(1)
        handler.post {
            Choreographer.getInstance().removeFrameCallback(frameCallback)
            looping = false
            renderer?.close()
            renderer = null
            surface = null
            done.countDown()
        }
        done.await()
    }

    private companion object {
        const val RELEASE_AFTER_MS = 5_000L
    }

    fun quit() {
        thread.quitSafely()
    }
}
