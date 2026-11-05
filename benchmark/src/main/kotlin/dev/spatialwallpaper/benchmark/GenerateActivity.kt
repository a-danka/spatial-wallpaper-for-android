package dev.spatialwallpaper.benchmark

import android.app.Activity
import android.os.Bundle
import android.os.Process
import android.os.SystemClock
import android.util.Log
import android.view.WindowManager
import android.widget.ScrollView
import android.widget.TextView
import dev.spatialwallpaper.generation.SharpGenerator
import dev.spatialwallpaper.generation.loadPhoto
import java.io.File
import kotlin.concurrent.thread
import org.json.JSONObject

/**
 * End-to-end generation on the phone (Phase 0 exit criterion): photo -> .spscene.
 * Driven by tools/bench/generate.sh:
 *
 *   am start -n dev.spatialwallpaper.benchmark/.GenerateActivity \
 *       --es photo teaser.jpg --es bundle sharp-fp16-gpu --es name teaser
 *
 * Reads files/photos/<photo> and the stage files in files/models/<bundle>; writes
 * files/scenes/<name>.spscene and files/results/generate-<name>.json. Optional extra
 * focal_px overrides the EXIF-derived focal length. The screen stays on so the process
 * keeps the big cores (see PLAN.md §4.2).
 */
class GenerateActivity : Activity() {
    private lateinit var log: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        log = TextView(this).apply { setPadding(32, 96, 32, 32) }
        setContentView(ScrollView(this).apply { addView(log) })
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        val photoName = intent.getStringExtra("photo") ?: "teaser.jpg"
        val bundle = intent.getStringExtra("bundle") ?: "sharp-fp16-gpu"
        val name = intent.getStringExtra("name") ?: File(photoName).nameWithoutExtension
        val focal = if (intent.hasExtra("focal_px")) intent.getFloatExtra("focal_px", 0f) else null
        val precision = intent.getStringExtra("precision") ?: "fp16"
        val dump = intent.getBooleanExtra("dump", false)
        // App-owned folders; adb's shell user can't create usable ones (run_bench.sh).
        val photos = getExternalFilesDir("photos")!!
        val results = getExternalFilesDir("results")!!
        val scenes = getExternalFilesDir("scenes")!!
        if (intent.getBooleanExtra("init", false)) {
            File(getExternalFilesDir("models"), bundle).mkdirs()
            Process.killProcess(Process.myPid())
            return
        }

        thread(name = "generate") {
            val report = File(results, "generate-$name.json")
            val result = try {
                val photo = loadPhoto(File(photos, photoName), focal)
                SharpGenerator(
                    File(getExternalFilesDir("models"), bundle), File(filesDir, "gpu_cache"), ::status,
                    gpuPrecision = precision,
                    dumpDir = if (dump) getExternalFilesDir("debug/$name") else null,
                ).generate(photo, File(scenes, "$name.spscene"))
                    .put("bundle", bundle).put("precision", precision).put("cpuset_end", cpuset())
            } catch (t: Throwable) {
                Log.e(TAG, "generation failed", t)
                JSONObject().put("error", t.toString())
            }
            report.writeText(result.toString(2))
            status("\n${result.toString(2)}")
            Log.i(TAG, "RESULT $result")
            SystemClock.sleep(500)
            Process.killProcess(Process.myPid())
        }
    }

    private fun status(text: String) {
        Log.i(TAG, text)
        runOnUiThread { log.append("$text\n") }
    }

    private fun cpuset() = runCatching { File("/proc/self/cpuset").readText().trim() }.getOrDefault("?")

    companion object {
        const val TAG = "SpatialGenerate"
    }
}
