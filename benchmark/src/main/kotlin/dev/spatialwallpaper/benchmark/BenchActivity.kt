package dev.spatialwallpaper.benchmark

import android.app.Activity
import android.os.Bundle
import android.os.Process
import android.os.SystemClock
import android.util.Log
import android.view.WindowManager
import android.widget.ScrollView
import android.widget.TextView
import kotlin.concurrent.thread

/**
 * Runs one SHARP stage with the app on screen (/top-app). Launched once per stage by
 * tools/bench/run_bench.sh, so every measurement starts in a fresh process:
 *
 *   am start -n dev.spatialwallpaper.benchmark/.BenchActivity \
 *       --es stage depth_decoder --es accel gpu --es precision fp16 --ei runs 3
 *
 * See [StageBenchmark] for the extras; [BenchService] runs the same benchmark as a
 * foreground service.
 */
class BenchActivity : Activity() {
    private lateinit var log: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        log = TextView(this).apply { setPadding(32, 96, 32, 32) }
        setContentView(ScrollView(this).apply { addView(log) })
        // If the screen turns off, the app drops to the background cpuset (little cores
        // only on Tensor G4) and LiteRT's single-threaded load runs several times slower.
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        val bench = StageBenchmark(this, intent) { text ->
            Log.i(StageBenchmark.TAG, text)
            runOnUiThread { log.append("$text\n") }
        }
        bench.init()
        if (intent.getStringExtra("stage") == "init") {
            Log.i(StageBenchmark.TAG, "INIT done")
            Process.killProcess(Process.myPid())
            return
        }

        thread(name = "bench") {
            bench.runAndSave(runner = "activity")
            // Exit so the next stage starts with a clean process.
            SystemClock.sleep(500)
            Process.killProcess(Process.myPid())
        }
    }
}
