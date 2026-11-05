package dev.spatialwallpaper.wallpaper

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import android.util.Log
import dev.spatialwallpaper.generation.AdpfBooster
import dev.spatialwallpaper.generation.SharpGenerator
import dev.spatialwallpaper.generation.loadPhoto
import java.io.File
import kotlin.concurrent.thread

/**
 * Turns a photo into a scene as a `mediaProcessing` foreground service (PLAN.md §4.3):
 * partial wake lock, ADPF hint session on the generating thread, progress in the
 * notification and as [ACTION_PROGRESS] broadcasts to [MainActivity].
 *
 * Runs in its own process (":generate", see the manifest) so the ~1.5 GB of model
 * memory never shares a process with the wallpaper engine, and exits when done so
 * all of it is returned.
 */
class SceneGenerationService : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent, flags: Int, startId: Int): Int {
        val photo = File(intent.getStringExtra(EXTRA_PHOTO) ?: return START_NOT_STICKY)
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(
            NotificationChannel(CHANNEL, "Scene generation", NotificationManager.IMPORTANCE_LOW),
        )
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE,
        )
        fun notification(text: String) = Notification.Builder(this, CHANNEL)
            .setContentTitle("Creating spatial scene")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setContentIntent(open)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .build()
        startForeground(ID, notification("Starting"), ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING)
        if (running) return START_NOT_STICKY  // one photo at a time
        running = true

        val wakeLock = getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "spatialwallpaper:generate")
            .apply { acquire(30 * 60 * 1000L) }

        thread(name = "generate") {
            val scene = File(Scenes.scenesDir(this), "${photo.nameWithoutExtension}.spscene")
            // The unpruned scene, kept so it can be refitted (another screen or motion range).
            val full = File(Scenes.scenesDir(this), "${photo.nameWithoutExtension}.full.spscene")
            val screenW = intent.getIntExtra(EXTRA_SCREEN_WIDTH, 1080)
            val screenH = intent.getIntExtra(EXTRA_SCREEN_HEIGHT, 2424)
            val booster = AdpfBooster(this, Process.myTid())
            val start = SystemClock.elapsedRealtime()
            try {
                booster.start()
                val status = { text: String ->
                    Log.i(TAG, text)
                    manager.notify(ID, notification(text))
                    broadcast(Intent(ACTION_PROGRESS).putExtra(EXTRA_TEXT, text))
                }
                val result = SharpGenerator(Scenes.bundleDir(this), Scenes.gpuCache(this), status)
                    .generate(loadPhoto(photo), full)
                status("Fitting the scene to this screen")
                val fit = ScenePrep.prepare(full, scene, screenW, screenH)
                result.put("fit", org.json.JSONObject().put("kept", fit.kept).put("total", fit.total)
                    .put("seconds", fit.seconds).put("screen", "${screenW}x$screenH"))
                Log.i(TAG, "RESULT $result")
                val seconds = (SystemClock.elapsedRealtime() - start) / 1000.0
                broadcast(
                    Intent(ACTION_PROGRESS)
                        .putExtra(EXTRA_TEXT, "Done in %.0f s".format(seconds))
                        .putExtra(EXTRA_SCENE, scene.path),
                )
            } catch (t: Throwable) {
                Log.e(TAG, "generation failed", t)
                broadcast(Intent(ACTION_PROGRESS).putExtra(EXTRA_TEXT, "Failed: $t").putExtra(EXTRA_FAILED, true))
            } finally {
                booster.stop()
                wakeLock.release()
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
                // Exit so the GPU and Java memory of the models is really returned.
                SystemClock.sleep(300)
                Process.killProcess(Process.myPid())
            }
        }
        return START_NOT_STICKY
    }

    private fun broadcast(intent: Intent) = sendBroadcast(intent.setPackage(packageName))

    companion object {
        const val TAG = "SpatialGeneration"
        const val ACTION_PROGRESS = "dev.spatialwallpaper.wallpaper.GENERATION_PROGRESS"
        const val EXTRA_PHOTO = "photo"
        const val EXTRA_SCREEN_WIDTH = "screen_width"
        const val EXTRA_SCREEN_HEIGHT = "screen_height"
        const val EXTRA_TEXT = "text"
        const val EXTRA_SCENE = "scene"
        const val EXTRA_FAILED = "failed"
        private const val CHANNEL = "generation"
        private const val ID = 1
        @Volatile private var running = false

        /** Generates a scene for `photo`, fitted to a portrait screen of this size (px). */
        fun start(context: Context, photo: File, screenWidth: Int, screenHeight: Int) {
            context.startForegroundService(
                Intent(context, SceneGenerationService::class.java)
                    .putExtra(EXTRA_PHOTO, photo.path)
                    .putExtra(EXTRA_SCREEN_WIDTH, screenWidth)
                    .putExtra(EXTRA_SCREEN_HEIGHT, screenHeight),
            )
        }
    }
}
