package dev.spatialwallpaper.wallpaper

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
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
    // The app binds while it is open: it learns at once if this process dies (Android's
    // low-memory killer took it mid-generation, and the app waited for progress forever),
    // and the binding lends this process the app's foreground importance meanwhile.
    override fun onBind(intent: Intent?): IBinder = android.os.Binder()

    override fun onStartCommand(intent: Intent, flags: Int, startId: Int): Int {
        if (intent.action == ACTION_CANCEL) {
            // From the app or the notification. The generating thread only polls between
            // steps, and a model load blocks for seconds inside LiteRT, so don't wait for it:
            // this process exists only to generate, so report, clean up and end it now.
            cancelRequested = true
            if (running) {
                Log.i(TAG, "generation cancelled")
                currentJob?.let { base ->
                    Scenes.scenesDir(this).listFiles { f -> f.name.startsWith("$base.") }?.forEach { it.delete() }
                    Scenes.photosDir(this).listFiles { f -> f.nameWithoutExtension == base }?.forEach { it.delete() }
                }
                broadcast(Intent(ACTION_PROGRESS).putExtra(EXTRA_TEXT, "Scene creation cancelled").putExtra(EXTRA_FAILED, true))
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
                Process.killProcess(Process.myPid())
            } else {
                stopSelf()
            }
            return START_NOT_STICKY
        }
        if (intent.action == ACTION_PREWARM) {
            // The photo picker is opening: load patch_vit now (about 8 s, the only model load on
            // a generation's critical path) while the user picks and frames. A plain started
            // service, so no notification; freed by endWarm if no photo comes.
            if (!running) {
                warmToken++  // stops an endWarm already under way
                main.removeCallbacks(endWarm)
                thread(name = "prewarm") {
                    runCatching { obtainGenerator().prewarm() }.onFailure { Log.w(TAG, "prewarm failed", it) }
                }
                main.postDelayed(endWarm, PREWARM_MS)
                Log.i(TAG, "prewarming patch_vit")
            }
            return START_NOT_STICKY
        }
        if (intent.action == ACTION_RELEASE) {
            // The picker or framing was cancelled: free the prewarmed model soon, unless the
            // user opens the picker again (they often do), which keeps the load going.
            if (!running) {
                main.removeCallbacks(endWarm)
                main.postDelayed(endWarm, RELEASE_GRACE_MS)
            }
            return START_NOT_STICKY
        }
        val photo = File(intent.getStringExtra(EXTRA_PHOTO) ?: return START_NOT_STICKY)
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(
            NotificationChannel(CHANNEL, "Scene generation", NotificationManager.IMPORTANCE_LOW),
        )
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE,
        )
        val cancel = PendingIntent.getService(
            this, 1, Intent(this, SceneGenerationService::class.java).setAction(ACTION_CANCEL), PendingIntent.FLAG_IMMUTABLE,
        )
        // Android 16's segmented progress (a Live Update where allowed): one segment per
        // stage, the same plain-language stages and forward-only progress as the app.
        // Android 15 (the app's minimum) gets a plain progress bar: these APIs crash there.
        var progress: Progress? = null
        fun notification(text: String): Notification {
            val p = progress.advance(text).also { progress = it }
            val percent = (p.fraction * 100).toInt().coerceIn(0, 100)
            val builder = Notification.Builder(this, CHANNEL)
                .setContentTitle(p.label)
                .setContentText("Creating your spatial scene")
                .setSmallIcon(R.drawable.ic_wallpaper)
                .setContentIntent(open)
                .addAction(Notification.Action.Builder(null, "Cancel", cancel).build())
                .setOngoing(true)
                .setOnlyAlertOnce(true)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.BAKLAVA) {
                builder.setStyle(
                    Notification.ProgressStyle()
                        .setStyledByProgress(true)
                        .setProgressSegments(STAGES.map { Notification.ProgressStyle.Segment(it) })
                        .setProgressPoints(STAGES.runningFold(0) { a, b -> a + b }.drop(1).dropLast(1).map { Notification.ProgressStyle.Point(it) })
                        .setProgress(percent),
                ).setShortCriticalText("$percent%")
                // Promoted (Live Update) notifications came in Android 16 QPR1 (API 36.1).
                if (Build.VERSION.SDK_INT_FULL >= Build.VERSION_CODES_FULL.BAKLAVA_1) builder.setRequestPromotedOngoing(true)
            } else {
                builder.setProgress(100, percent, false)
            }
            return builder.build()
        }
        startForeground(ID, notification("Starting"), ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING)
        if (running) return START_NOT_STICKY  // one photo at a time
        main.removeCallbacks(endWarm)  // a photo within the warm period: keep this process
        running = true
        warmToken++
        cancelRequested = false
        currentJob = photo.nameWithoutExtension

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
            var succeeded = false
            val start = SystemClock.elapsedRealtime()
            try {
                booster.start()
                val status = { text: String ->
                    Log.i(TAG, text)
                    manager.notify(ID, notification(text))
                    broadcast(Intent(ACTION_PROGRESS).putExtra(EXTRA_TEXT, text))
                }
                // One generator per process, kept for the next photo (see endWarm).
                val sharp = obtainGenerator()
                sharp.status = status
                sharp.cancelled = { cancelRequested }
                sharp.depthTta = Scenes.lab(this).depthTta
                val result = sharp.generate(loadPhoto(photo), full)
                // Lab numbers that outlive logcat (the pilot's reviews need them).
                result.optJSONObject("seconds")?.let { s ->
                    if (s.has("depth_tta")) EventLog.add(
                        this, "depth TTA on ${photo.name}: pass %.1f s, mean change %.2f%%, >5%% on %.1f%% px, total %.1f s".format(
                            s.optDouble("depth_tta"), 100 * s.optDouble("tta_mean_change"), 100 * s.optDouble("tta_over_5pct"), s.optDouble("total"),
                        ),
                    )
                }
                if (cancelRequested) throw java.util.concurrent.CancellationException("generation cancelled")
                // Load patch_vit for a next photo now, while the CPU does the rest (~15 s).
                sharp.status = {}
                sharp.prewarm()
                status("Finding the subject")
                val focus = SubjectFocus.focusOf(this, photo, full)
                status("Choosing the depth for this photo")
                // The framing chosen before generation (FramingScreen), in source px.
                val frameX = intent.getFloatExtra(EXTRA_FRAME_X, 0f)
                val frameY = intent.getFloatExtra(EXTRA_FRAME_Y, 0f)
                val settings = Scenes.withAutoDepth(
                    full, Scenes.Settings(focus = focus, frameX = frameX, frameY = frameY, fitW = screenW, fitH = screenH),
                    screenW, screenH, apply = true,
                )
                Scenes.saveSettings(this, scene, settings)
                status("Fitting the scene to this screen")
                // Fitted into a temporary file, renamed when complete: the app (which can miss
                // the "done" broadcast while it is in the background) takes an existing scene
                // file as a finished scene.
                val fitting = File(scene.path + ".tmp")
                val fit = ScenePrep.prepare(
                    full, fitting, screenW, screenH, intensity = settings.intensity, focus = focus,
                    offsetX = settings.frameX, offsetY = settings.frameY,
                )
                check(fitting.renameTo(scene)) { "could not move the fitted scene into place" }
                result.put("subject_focus", focus?.toDouble() ?: org.json.JSONObject.NULL)
                result.put("auto_depth", org.json.JSONObject().put("depth", settings.intensity.toDouble())
                    .put("holes", org.json.JSONArray(settings.holes.orEmpty().map { it.toDouble() })))
                result.put("fit", org.json.JSONObject().put("kept", fit.kept).put("total", fit.total)
                    .put("seconds", fit.seconds).put("screen", "${screenW}x$screenH"))
                Log.i(TAG, "RESULT $result")
                val seconds = (SystemClock.elapsedRealtime() - start) / 1000.0
                broadcast(
                    Intent(ACTION_PROGRESS)
                        .putExtra(EXTRA_TEXT, "Done in %.0f s".format(seconds))
                        .putExtra(EXTRA_SCENE, scene.path),
                )
                succeeded = true
            } catch (t: Throwable) {
                val wasCancelled = t is java.util.concurrent.CancellationException
                if (wasCancelled) Log.i(TAG, "generation cancelled") else Log.e(TAG, "generation failed", t)
                // Nothing half-made stays behind: no scene means no library entry, so drop the photo copy too.
                listOf(scene, File(scene.path + ".tmp"), full, photo).forEach { it.delete() }
                broadcast(
                    Intent(ACTION_PROGRESS)
                        .putExtra(EXTRA_TEXT, if (wasCancelled) "Scene creation cancelled" else "Couldn't create the scene. Try again.")
                        .putExtra(EXTRA_FAILED, true),
                )
            } finally {
                booster.stop()
                wakeLock.release()
                if (succeeded) {
                    // Stay ready for another photo for a minute: patch_vit is loading or loaded.
                    // Still a foreground service meanwhile, so the process isn't frozen and
                    // endWarm runs on time.
                    manager.notify(ID, Notification.Builder(this, CHANNEL)
                        .setContentTitle("Spatial scene created")
                        .setContentText("Ready for another photo for a minute")
                        .setSmallIcon(R.drawable.ic_wallpaper)
                        .setContentIntent(open)
                        .build())
                    running = false
                    main.postDelayed(endWarm, KEEP_WARM_MS)
                } else {
                    stopForeground(STOP_FOREGROUND_REMOVE)
                    stopSelf()
                    // Exit so the GPU and Java memory of the models is really returned.
                    SystemClock.sleep(300)
                    Process.killProcess(Process.myPid())
                }
            }
        }
        return START_NOT_STICKY
    }

    private fun broadcast(intent: Intent) = sendBroadcast(intent.setPackage(packageName))

    private val main = android.os.Handler(android.os.Looper.getMainLooper())

    private fun obtainGenerator(): SharpGenerator = synchronized(lock) {
        generator ?: SharpGenerator(Scenes.bundleDir(this), Scenes.gpuCache(this), reusable = true).also { generator = it }
    }

    /**
     * End of the warm period: free the models and end this process, unless a photo came
     * meanwhile. Closing waits for a prewarm still loading, so it runs off the main thread;
     * a generation starting then waits for the lock and builds a new generator.
     */
    private val endWarm = Runnable {
        if (running) return@Runnable
        // A prewarm or photo arriving meanwhile changes the token: then keep everything.
        val token = warmToken
        thread(name = "end-warm") {
            synchronized(lock) {
                if (running || token != warmToken) return@thread
                Log.i(TAG, "no further photo: freeing the models")
                generator?.close()
                generator = null
            }
            main.post {
                if (running || token != warmToken) return@post
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
                Process.killProcess(Process.myPid())
            }
        }
    }

    companion object {
        /** Progress segments (percent): getting ready, understanding depth, building, finishing. */
        private val STAGES = listOf(5, 78, 7, 10)
        const val TAG = "SpatialGeneration"
        const val ACTION_PROGRESS = "dev.spatialwallpaper.wallpaper.GENERATION_PROGRESS"
        const val ACTION_CANCEL = "dev.spatialwallpaper.wallpaper.CANCEL_GENERATION"
        private const val ACTION_PREWARM = "dev.spatialwallpaper.wallpaper.PREWARM_GENERATION"
        private const val ACTION_RELEASE = "dev.spatialwallpaper.wallpaper.RELEASE_GENERATION"
        const val EXTRA_PHOTO = "photo"
        const val EXTRA_SCREEN_WIDTH = "screen_width"
        const val EXTRA_SCREEN_HEIGHT = "screen_height"
        const val EXTRA_FRAME_X = "frame_x"
        const val EXTRA_FRAME_Y = "frame_y"
        const val EXTRA_TEXT = "text"
        const val EXTRA_SCENE = "scene"
        const val EXTRA_FAILED = "failed"
        private const val CHANNEL = "generation"
        private const val ID = 1
        @Volatile private var running = false
        @Volatile private var cancelRequested = false
        @Volatile private var currentJob: String? = null  // the photo's base name, for cleanup
        /** How long the process stays ready (patch_vit loaded) for another photo. */
        private const val KEEP_WARM_MS = 60_000L
        /** How long a prewarm (picker opened, no photo yet) keeps the model loaded. */
        private const val PREWARM_MS = 120_000L
        /** After a cancelled pick: time to reopen the picker before the model is freed. */
        private const val RELEASE_GRACE_MS = 15_000L
        @Volatile private var warmToken = 0
        @Volatile private var generator: SharpGenerator? = null
        private val lock = Any()

        /** Starts loading the model for a photo about to be picked (see ACTION_PREWARM). */
        fun prewarm(context: Context) {
            runCatching { context.startService(Intent(context, SceneGenerationService::class.java).setAction(ACTION_PREWARM)) }
        }

        /** No photo after all: frees a prewarmed model. */
        fun release(context: Context) {
            runCatching { context.startService(Intent(context, SceneGenerationService::class.java).setAction(ACTION_RELEASE)) }
        }

        fun cancel(context: Context) {
            context.startService(Intent(context, SceneGenerationService::class.java).setAction(ACTION_CANCEL))
        }

        /** Generates a scene for `photo`, fitted to a portrait screen of this size (px). */
        fun start(context: Context, photo: File, screenWidth: Int, screenHeight: Int, frameX: Float = 0f, frameY: Float = 0f) {
            context.startForegroundService(
                Intent(context, SceneGenerationService::class.java)
                    .putExtra(EXTRA_FRAME_X, frameX)
                    .putExtra(EXTRA_FRAME_Y, frameY)
                    .putExtra(EXTRA_PHOTO, photo.path)
                    .putExtra(EXTRA_SCREEN_WIDTH, screenWidth)
                    .putExtra(EXTRA_SCREEN_HEIGHT, screenHeight),
            )
        }
    }
}
