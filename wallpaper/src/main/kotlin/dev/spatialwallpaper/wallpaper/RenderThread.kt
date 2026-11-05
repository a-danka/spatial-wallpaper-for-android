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
) {
    private val thread = HandlerThread("splat-render").apply { start() }
    private val handler = Handler(thread.looper)
    private var renderer: SplatRenderer? = null
    private var looping = false

    private val frameCallback = object : Choreographer.FrameCallback {
        override fun doFrame(frameTimeNanos: Long) {
            val r = renderer
            looping = r != null && runCatching { onFrame(r, frameTimeNanos) }.onFailure(onError).getOrDefault(false)
            if (looping) Choreographer.getInstance().postFrameCallback(this)
        }
    }

    fun surfaceCreated(surface: Surface) = handler.post {
        runCatching { renderer = SplatRenderer.create(surface, scenePath) }.onFailure(onError)
    }

    /** The scene for the next surface (before one exists). */
    fun setScenePath(path: String) = handler.post { scenePath = path }

    /** Replaces the scene: a new renderer on the same surface. */
    fun setScene(path: String, surface: Surface) = handler.post {
        scenePath = path
        Choreographer.getInstance().removeFrameCallback(frameCallback)
        looping = false
        renderer?.close()
        renderer = null
        runCatching { renderer = SplatRenderer.create(surface, path) }.onFailure(onError)
    }

    fun surfaceChanged(surface: Surface) = handler.post {
        runCatching { renderer?.resize(surface) }.onFailure(onError)
    }

    /** Runs [block] with the renderer on the render thread, if it exists. */
    fun withRenderer(block: (SplatRenderer) -> Unit) = handler.post { renderer?.let(block) }

    /** Asks for frames until [onFrame] returns false. */
    fun requestFrames() = handler.post {
        if (!looping && renderer != null) {
            looping = true
            Choreographer.getInstance().postFrameCallback(frameCallback)
        }
    }

    fun stopFrames() = handler.post {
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
            done.countDown()
        }
        done.await()
    }

    fun quit() {
        thread.quitSafely()
    }
}
