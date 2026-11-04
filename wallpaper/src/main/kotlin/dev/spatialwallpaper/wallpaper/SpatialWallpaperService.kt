package dev.spatialwallpaper.wallpaper

import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.service.wallpaper.WallpaperService
import android.util.Log
import android.view.SurfaceHolder
import java.io.File
import kotlin.math.abs
import kotlin.math.exp

/**
 * Phase 0b spike wallpaper: draws files/scenes/ref.spscene and moves the eye with the
 * phone's tilt (PLAN.md §5.3). Logs GPU time per frame under "SpatialWallpaper".
 */
class SpatialWallpaperService : WallpaperService() {
    override fun onCreateEngine(): Engine = SpatialEngine()

    inner class SpatialEngine : Engine(), SensorEventListener {
        private val sensors = getSystemService(SensorManager::class.java)
        private val rotation = sensors.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
        private val camera = TiltCamera()
        private val gpuMs = ArrayList<Double>()
        private var lastFrameNs = 0L

        private val render = RenderThread(
            scenePath = File(getExternalFilesDir("scenes"), "ref.spscene").path,
            onFrame = { renderer, frameTimeNanos ->
                val dt = if (lastFrameNs == 0L) 1f / 60f else ((frameTimeNanos - lastFrameNs) / 1e9f).coerceIn(0f, 0.1f)
                lastFrameNs = frameTimeNanos
                val moving = camera.step(dt, renderer.scene.maxLateral)
                renderer.draw(camera.eyeX, camera.eyeY)
                if (renderer.lastGpuMs >= 0) gpuMs.add(renderer.lastGpuMs)
                if (gpuMs.size == 300) {
                    val sorted = gpuMs.sorted()
                    Log.i(TAG, "gpu ms/frame over 300 frames: mean %.2f p50 %.2f p95 %.2f".format(
                        gpuMs.average(), sorted[150], sorted[285]))
                    gpuMs.clear()
                }
                if (!moving) lastFrameNs = 0L
                moving  // render on demand: stop when the eye has settled
            },
            onError = { Log.e(TAG, "render failed", it) },
        )

        override fun onSurfaceCreated(holder: SurfaceHolder) {
            render.surfaceCreated(holder.surface)
            render.requestFrames()  // first frame
        }

        override fun onSurfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
            render.surfaceChanged(holder.surface)
            render.requestFrames()
        }

        override fun onSurfaceRedrawNeeded(holder: SurfaceHolder) {
            render.requestFrames()
        }

        override fun onVisibilityChanged(visible: Boolean) {
            if (visible) {
                camera.recentre()
                sensors.registerListener(this, rotation, SensorManager.SENSOR_DELAY_GAME)
                render.requestFrames()
            } else {
                sensors.unregisterListener(this)
                render.stopFrames()
            }
        }

        override fun onSurfaceDestroyed(holder: SurfaceHolder) {
            sensors.unregisterListener(this)
            render.surfaceDestroyed()
        }

        override fun onDestroy() {
            render.quit()
            super.onDestroy()
        }

        override fun onSensorChanged(event: SensorEvent) {
            if (camera.onRotationVector(event.values)) render.requestFrames()
        }

        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
    }

    companion object {
        const val TAG = "SpatialWallpaper"
    }
}

/**
 * Maps device tilt to an eye offset. Tilt is measured against a reference attitude
 * that slowly follows the phone (high-pass), so the scene settles wherever the user
 * holds it; the eye follows its target with a critically damped spring.
 */
class TiltCamera(
    /** Fraction of SHARP's maximum lateral offset reached at full tilt (PLAN: 3-5% of 8%). */
    private val intensity: Float = 0.5f,
    /** Tilt (radians) that maps to full offset. */
    private val fullTilt: Float = 0.35f,
    /** Seconds for the reference attitude to catch up with the phone. */
    private val recentreSeconds: Float = 3f,
    /** Spring angular frequency (1/s). */
    private val stiffness: Float = 12f,
) {
    private val matrix = FloatArray(9)
    private val angles = FloatArray(3)
    private var refPitch = Float.NaN
    private var refRoll = 0f
    private var tiltX = 0f
    private var tiltY = 0f
    private var lastSensorNs = 0L
    var eyeX = 0f
        private set
    var eyeY = 0f
        private set
    private var velX = 0f
    private var velY = 0f

    fun recentre() {
        refPitch = Float.NaN
    }

    /** Returns true if the target moved enough to need frames. */
    fun onRotationVector(values: FloatArray): Boolean {
        SensorManager.getRotationMatrixFromVector(matrix, values)
        SensorManager.getOrientation(matrix, angles)
        val pitch = angles[1]
        val roll = angles[2]
        val now = System.nanoTime()
        if (refPitch.isNaN()) {
            refPitch = pitch
            refRoll = roll
        } else {
            val dt = ((now - lastSensorNs) / 1e9f).coerceIn(0f, 0.2f)
            val k = 1f - exp(-dt / recentreSeconds)
            refPitch += (pitch - refPitch) * k
            refRoll += (roll - refRoll) * k
        }
        lastSensorNs = now
        val newX = ((roll - refRoll) / fullTilt).coerceIn(-1f, 1f)
        val newY = ((pitch - refPitch) / fullTilt).coerceIn(-1f, 1f)
        val changed = abs(newX - tiltX) + abs(newY - tiltY) > 1e-3f
        tiltX = newX
        tiltY = newY
        return changed
    }

    /** Advances the spring by dt seconds; returns true while the eye is still moving. */
    fun step(dt: Float, maxLateral: Float): Boolean {
        val targetX = tiltX * intensity * maxLateral
        val targetY = tiltY * intensity * maxLateral
        // Critically damped spring (semi-implicit Euler).
        velX += (stiffness * stiffness * (targetX - eyeX) - 2f * stiffness * velX) * dt
        velY += (stiffness * stiffness * (targetY - eyeY) - 2f * stiffness * velY) * dt
        eyeX += velX * dt
        eyeY += velY * dt
        val settled = abs(targetX - eyeX) + abs(targetY - eyeY) < 1e-5f * maxLateral.coerceAtLeast(1e-3f) * 100f &&
            abs(velX) + abs(velY) < 1e-4f
        return !settled
    }
}
