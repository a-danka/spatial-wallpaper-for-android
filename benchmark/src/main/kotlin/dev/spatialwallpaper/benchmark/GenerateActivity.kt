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
 * End-to-end generation (photo -> .spscene) with the app on screen, so the process
 * keeps the big cores (PLAN.md §4.2). Driven by tools/bench/generate.sh:
 *
 *   am start -n dev.spatialwallpaper.benchmark/.GenerateActivity \
 *       --es photo teaser.jpg --es bundle sharp-fp16-gpu --es name teaser
 *
 * See [GenerateJob] for the extras; --ez init true only creates the app's folders.
 * [GenerateService] runs the same job as a foreground service.
 */
class GenerateActivity : Activity() {
    private lateinit var log: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        log = TextView(this).apply { setPadding(32, 96, 32, 32) }
        setContentView(ScrollView(this).apply { addView(log) })
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        val job = GenerateJob(this, intent) { text ->
            Log.i(GenerateJob.TAG, text)
            runOnUiThread { log.append("$text\n") }
        }
        job.init()
        if (intent.getBooleanExtra("init", false)) {
            Process.killProcess(Process.myPid())
            return
        }
        thread(name = "generate") {
            val result = job.run(runner = "activity")
            runOnUiThread { log.append("\n${result.toString(2)}\n") }
            SystemClock.sleep(500)
            Process.killProcess(Process.myPid())
        }
    }
}
