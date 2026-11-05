package dev.spatialwallpaper.benchmark

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import android.util.Log
import kotlin.concurrent.thread

/**
 * End-to-end generation as a `mediaProcessing` foreground service with a partial
 * wake lock, the way the app will generate scenes (PLAN.md §4.3): the screen can be
 * off and the process stays in the /foreground cpuset. The notification shows the
 * current step.
 *
 *   am start-foreground-service -n dev.spatialwallpaper.benchmark/.GenerateService \
 *       --es photo teaser.jpg --es name teaser --ez adpf true
 *
 * Takes [GenerateJob]'s extras.
 */
class GenerateService : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent, flags: Int, startId: Int): Int {
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(
            NotificationChannel(CHANNEL, "Scene generation", NotificationManager.IMPORTANCE_LOW),
        )
        fun notification(text: String) = Notification.Builder(this, CHANNEL)
            .setContentTitle("Generating spatial scene")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .build()
        startForeground(ID, notification("Starting"), ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING)

        // A foreground service keeps the process alive but not the CPU awake.
        val wakeLock = getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "spatialbench:generate")
            .apply { acquire(30 * 60 * 1000L) }

        val job = GenerateJob(this, intent) { text ->
            Log.i(GenerateJob.TAG, text)
            manager.notify(ID, notification(text))
        }
        job.init()
        thread(name = "generate") {
            job.run(runner = "service")
            wakeLock.release()
            stopForeground(STOP_FOREGROUND_REMOVE)
            SystemClock.sleep(500)
            Process.killProcess(Process.myPid())
        }
        return START_NOT_STICKY
    }

    private companion object {
        const val CHANNEL = "generate"
        const val ID = 2
    }
}
