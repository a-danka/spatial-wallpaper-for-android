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
 * Runs one SHARP stage as a `mediaProcessing` foreground service, the way the app
 * will generate scenes (PLAN.md §4.3), so the screen can be off:
 *
 *   am start-foreground-service -n dev.spatialwallpaper.benchmark/.BenchService \
 *       --es stage patch_vit --es bundle sharp-fp16-gpu --ez cache true
 *
 * Takes the same extras as [BenchActivity] (see [StageBenchmark]).
 */
class BenchService : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent, flags: Int, startId: Int): Int {
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(
            NotificationChannel(CHANNEL, "Benchmark", NotificationManager.IMPORTANCE_LOW),
        )
        val stage = intent.getStringExtra("stage") ?: "?"
        val notification = Notification.Builder(this, CHANNEL)
            .setContentTitle("Spatial bench: $stage")
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setOngoing(true)
            .build()
        startForeground(1, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING)

        // A foreground service keeps the process alive but not the CPU awake.
        val wakeLock = getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "spatialbench:stage")
            .apply { acquire(30 * 60 * 1000L) }

        thread(name = "bench") {
            val bench = StageBenchmark(this, intent) { Log.i(StageBenchmark.TAG, it) }
            bench.init()
            bench.runAndSave(runner = "service")
            wakeLock.release()
            stopForeground(STOP_FOREGROUND_REMOVE)
            // Exit so the next stage starts with a clean process.
            SystemClock.sleep(500)
            Process.killProcess(Process.myPid())
        }
        return START_NOT_STICKY
    }

    companion object {
        const val CHANNEL = "bench"
    }
}
