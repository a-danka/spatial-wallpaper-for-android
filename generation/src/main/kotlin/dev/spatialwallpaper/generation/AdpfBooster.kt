package dev.spatialwallpaper.generation

import android.content.Context
import android.os.PerformanceHintManager
import android.os.SystemClock
import kotlin.concurrent.thread

/**
 * Asks the scheduler for more CPU for one thread through an ADPF hint session: a
 * helper thread keeps reporting work that overran its target, which raises the
 * session's uclamp boost and favours bigger cores while the load and runs block.
 * In a foreground service with the screen off this cut ViT loads from about 8.2 to
 * 7.1 s (PLAN.md §4.2). Single use: start, then stop.
 */
class AdpfBooster(context: Context, private val tid: Int) {
    private val session = context.getSystemService(PerformanceHintManager::class.java)
        ?.createHintSession(intArrayOf(tid), TARGET_NS)
        ?.also { it.setPreferPowerEfficiency(false) }
    @Volatile private var running = false
    private var worker: Thread? = null

    fun describe(): Any = if (session == null) "unsupported" else "on"

    fun start() {
        val s = session ?: return
        running = true
        worker = thread(name = "adpf-boost", isDaemon = true) {
            while (running) {
                s.reportActualWorkDuration(TARGET_NS * 4)
                SystemClock.sleep(TARGET_NS / 1_000_000)
            }
        }
    }

    fun stop() {
        running = false
        worker?.join()
        session?.close()
    }

    companion object {
        const val TARGET_NS = 16_000_000L
    }
}
