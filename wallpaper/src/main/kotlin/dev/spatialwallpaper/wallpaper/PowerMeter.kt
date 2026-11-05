package dev.spatialwallpaper.wallpaper

import android.content.Context
import android.os.OutcomeReceiver
import android.os.PowerMonitor
import android.os.PowerMonitorReadings
import android.os.health.SystemHealthManager
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import org.json.JSONObject

/**
 * The phone's energy counters (on-device power monitor rails and per-subsystem
 * consumers: GPU, CPU clusters, memory, display...) through the public API 35
 * SystemHealthManager power monitors. [snapshot] twice and [averageMilliwatts] gives
 * the mean power of each monitor between them. Blocking; call off the main thread.
 */
class PowerMeter(context: Context) {
    private val health = context.getSystemService(SystemHealthManager::class.java)
    private val monitors: List<PowerMonitor> = run {
        val latch = CountDownLatch(1)
        var found: List<PowerMonitor> = emptyList()
        health.getSupportedPowerMonitors(Runnable::run) { found = it; latch.countDown() }
        latch.await(2, TimeUnit.SECONDS)
        found
    }

    /** Energy (uWs) and timestamp (ms) per monitor name. */
    class Snapshot(val energy: Map<String, Long>, val millis: Map<String, Long>)

    fun snapshot(): Snapshot? {
        if (monitors.isEmpty()) return null
        val latch = CountDownLatch(1)
        var readings: PowerMonitorReadings? = null
        health.getPowerMonitorReadings(monitors, Runnable::run, object : OutcomeReceiver<PowerMonitorReadings, RuntimeException> {
            override fun onResult(result: PowerMonitorReadings) { readings = result; latch.countDown() }
            override fun onError(error: RuntimeException) { latch.countDown() }
        })
        latch.await(2, TimeUnit.SECONDS)
        val r = readings ?: return null
        return Snapshot(
            monitors.associate { it.name to r.getConsumedEnergy(it) },
            monitors.associate { it.name to r.getTimestampMillis(it) },
        )
    }

    companion object {
        /** Mean mW per monitor between two snapshots (uWs per ms = mW). */
        fun averageMilliwatts(start: Snapshot, end: Snapshot): JSONObject {
            val out = JSONObject()
            for ((name, e1) in end.energy) {
                val e0 = start.energy[name] ?: continue
                val dt = (end.millis[name] ?: 0L) - (start.millis[name] ?: 0L)
                if (dt > 0 && e1 >= e0) out.put(name, Math.round((e1 - e0).toDouble() / dt * 10) / 10.0)
            }
            return out
        }
    }
}
