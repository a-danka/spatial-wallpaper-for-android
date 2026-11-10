package dev.spatialwallpaper.benchmark

import android.content.Context
import android.content.Intent
import android.os.PowerManager
import android.os.Process
import android.util.Log
import dev.spatialwallpaper.generation.AdpfBooster
import dev.spatialwallpaper.generation.SharpGenerator
import dev.spatialwallpaper.generation.loadPhoto
import java.io.File
import org.json.JSONObject

/**
 * One end-to-end generation (photo -> .spscene), shared by [GenerateActivity] (app on
 * screen) and [GenerateService] (foreground service, screen may be off). Extras:
 * photo (file in files/photos), bundle, name, precision (GPU arithmetic, fp16),
 * dump (write intermediate tensors), focal_px, adpf (ADPF hint session on the
 * generating thread). Writes files/scenes/<name>.spscene and
 * files/results/generate-<name>.json. Call run() from the thread that does the work.
 */
class GenerateJob(private val context: Context, intent: Intent, private val status: (String) -> Unit) {
    private val photoName = intent.getStringExtra("photo") ?: "teaser.jpg"
    private val bundle = intent.getStringExtra("bundle") ?: "sharp-fp16-gpu"
    private val name = intent.getStringExtra("name") ?: File(photoName).nameWithoutExtension
    private val focal = if (intent.hasExtra("focal_px")) intent.getFloatExtra("focal_px", 0f) else null
    private val precision = intent.getStringExtra("precision") ?: "fp16"
    private val dump = intent.getBooleanExtra("dump", false)
    private val adpf = intent.getBooleanExtra("adpf", false)
    private val fast = intent.getBooleanExtra("fast", false)  // 21-patch no-overlap layout
    private val mirror = intent.getBooleanExtra("mirror", false)  // A2 study: generate from the mirrored photo
    private val tta = intent.getBooleanExtra("tta", false)  // SHARP_IMPROVEMENTS.md A2: depth TTA

    /** Creates the app-owned folders (the shell user can't create usable ones). */
    fun init() {
        File(context.getExternalFilesDir("models"), bundle).mkdirs()
        listOf("photos", "results", "scenes").forEach { context.getExternalFilesDir(it) }
    }

    fun run(runner: String): JSONObject {
        val power = context.getSystemService(PowerManager::class.java)
        fun state() = JSONObject()
            .put("screen_on", power.isInteractive)
            .put("cpuset", StageBenchmark.cpuset())
            .put("thermal_headroom", power.getThermalHeadroom(0).toDouble())
        val start = state()
        val booster = if (adpf) AdpfBooster(context, Process.myTid()) else null
        val result = try {
            booster?.start()
            val photo = loadPhoto(File(context.getExternalFilesDir("photos"), photoName), focal).let { p ->
                if (!mirror) p else dev.spatialwallpaper.generation.Photo(
                    IntArray(p.pixels.size) { i -> p.pixels[(i / p.width) * p.width + p.width - 1 - i % p.width] },
                    p.width, p.height, p.focalPx,
                )
            }
            SharpGenerator(
                File(context.getExternalFilesDir("models"), bundle),
                File(context.filesDir, "gpu_cache"),
                status,
                gpuPrecision = precision,
                dumpDir = if (dump) context.getExternalFilesDir("debug/$name") else null,
                layout = if (fast) dev.spatialwallpaper.generation.PatchLayout.FAST else dev.spatialwallpaper.generation.PatchLayout.OVERLAP,
            ).also { it.depthTta = tta }.generate(photo, File(context.getExternalFilesDir("scenes"), "$name.spscene"))
        } catch (t: Throwable) {
            Log.e(TAG, "generation failed", t)
            JSONObject().put("error", t.toString())
        } finally {
            booster?.stop()
        }
        result.put("bundle", bundle).put("precision", precision).put("runner", runner).put("fast", fast)
            .put("adpf", booster?.describe() ?: JSONObject.NULL)
            .put("start", start)
            .put("end", state())
        File(context.getExternalFilesDir("results"), "generate-$name.json").writeText(result.toString(2))
        Log.i(TAG, "RESULT $result")
        return result
    }

    companion object {
        const val TAG = "SpatialGenerate"
    }
}
