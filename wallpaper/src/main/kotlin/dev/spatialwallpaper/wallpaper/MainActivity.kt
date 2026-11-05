package dev.spatialwallpaper.wallpaper

import android.Manifest
import android.app.Activity
import android.app.WallpaperManager
import android.content.BroadcastReceiver
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import java.io.File
import kotlin.concurrent.thread

/**
 * The minimal app (PLAN.md §6, before the Compose UI): model status, pick a photo with
 * the system photo picker, generate its scene in [SceneGenerationService], then hand
 * it to the system live-wallpaper preview, where the user picks home / lock / both.
 */
class MainActivity : Activity() {
    private lateinit var modelStatus: TextView
    private lateinit var pick: Button
    private lateinit var photoView: ImageView
    private lateinit var progress: ProgressBar
    private lateinit var progressText: TextView
    private lateinit var apply: Button
    private var scene: File? = null
    private var generating = false

    private val receiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) {
            progressText.text = intent.getStringExtra(SceneGenerationService.EXTRA_TEXT)
            val done = intent.getStringExtra(SceneGenerationService.EXTRA_SCENE)
            if (done != null || intent.getBooleanExtra(SceneGenerationService.EXTRA_FAILED, false)) {
                setGenerating(false)
                done?.let {
                    scene = File(it)
                    Scenes.setLastScene(this@MainActivity, File(it))
                }
                refresh()
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        actionBar?.hide()  // the screen has its own title
        val pad = (24 * resources.displayMetrics.density).toInt()
        val column = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
        }
        fun text(size: Float) = TextView(this).apply { textSize = size; setPadding(0, pad / 3, 0, pad / 3) }
        column.addView(text(28f).apply { text = "Spatial Wallpaper" })
        column.addView(text(15f).apply {
            text = "Turns a photo into a 3D scene that moves as you tilt the phone. Generation runs on the phone and takes about a minute."
        })
        modelStatus = text(14f).also(column::addView)
        pick = Button(this).apply { text = "Choose a photo"; setOnClickListener { pickPhoto() } }.also(column::addView)
        photoView = ImageView(this).apply {
            adjustViewBounds = true
            setPadding(0, pad / 2, 0, pad / 2)
        }.also(column::addView)
        val row = LinearLayout(this).apply { gravity = Gravity.CENTER_VERTICAL }
        progress = ProgressBar(this).apply { isIndeterminate = true; visibility = View.GONE }.also(row::addView)
        progressText = text(15f).apply { setPadding(pad / 2, 0, 0, 0) }.also(row::addView)
        column.addView(row)
        apply = Button(this).apply { text = "Set as wallpaper"; setOnClickListener { applyScene() } }.also(column::addView)
        column.addView(text(12f).apply {
            text = "Model: Apple SHARP, under the Apple Machine Learning Research Model License (research use only). " +
                "Scenes are generated on this device; nothing is uploaded."
        })

        val root = ScrollView(this).apply { addView(column) }
        // Edge to edge (target SDK 36): keep content clear of the system bars.
        root.setOnApplyWindowInsetsListener { v, insets ->
            val bars = insets.getInsets(WindowInsets.Type.systemBars())
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }
        setContentView(root)

        scene = Scenes.lastScene(this)
        if (checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 0)
        }
    }

    override fun onStart() {
        super.onStart()
        registerReceiver(receiver, IntentFilter(SceneGenerationService.ACTION_PROGRESS), RECEIVER_NOT_EXPORTED)
        refresh()
    }

    override fun onStop() {
        unregisterReceiver(receiver)
        super.onStop()
    }

    private fun refresh() {
        val missing = Scenes.missingStages(this)
        modelStatus.text = if (missing.isEmpty()) {
            "Model installed (${Scenes.BUNDLE})."
        } else {
            "Model not installed: missing ${missing.joinToString()}. Install it with tools/app/install_models.sh (adb)."
        }
        pick.isEnabled = missing.isEmpty() && !generating
        apply.isEnabled = scene != null && !generating
        apply.text = if (scene != null) "Set as wallpaper (${scene!!.nameWithoutExtension})" else "Set as wallpaper"
    }

    private fun setGenerating(on: Boolean) {
        generating = on
        progress.visibility = if (on) View.VISIBLE else View.GONE
        refresh()
    }

    @Deprecated("Activity result API kept simple: no AndroidX in this module yet")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        val uri = data?.data
        if (requestCode == PICK && resultCode == RESULT_OK && uri != null) startGeneration(uri)
    }

    private fun pickPhoto() {
        // The system photo picker: no storage permission needed.
        @Suppress("DEPRECATION")
        startActivityForResult(Intent(MediaStore.ACTION_PICK_IMAGES).setType("image/*"), PICK)
    }

    private fun startGeneration(uri: Uri) {
        setGenerating(true)
        progressText.text = "Copying photo"
        thread {
            // A private copy with its EXIF (orientation, focal length) intact.
            val ext = when (contentResolver.getType(uri)) {
                "image/heic", "image/heif" -> "heic"
                "image/png" -> "png"
                else -> "jpg"
            }
            val photo = File(Scenes.photosDir(this), "photo-${System.currentTimeMillis()}.$ext")
            val copied = runCatching {
                contentResolver.openInputStream(uri)!!.use { input -> photo.outputStream().use { input.copyTo(it) } }
            }.isSuccess
            val preview = if (copied) BitmapFactory.decodeFile(photo.path, BitmapFactory.Options().apply { inSampleSize = 4 }) else null
            runOnUiThread {
                if (!copied) {
                    progressText.text = "Could not read the photo"
                    setGenerating(false)
                    return@runOnUiThread
                }
                photoView.setImageBitmap(preview)
                progressText.text = "Starting"
                // The wallpaper is portrait: fit the scene to the screen's portrait size.
                val bounds = windowManager.maximumWindowMetrics.bounds
                val w = minOf(bounds.width(), bounds.height())
                val h = maxOf(bounds.width(), bounds.height())
                SceneGenerationService.start(this, photo, w, h)
            }
        }
    }

    private fun applyScene() {
        val chosen = scene ?: return
        Scenes.setWallpaperScene(this, chosen)
        // The system's live-wallpaper preview, with its own home / lock / both choice.
        startActivity(
            Intent(WallpaperManager.ACTION_CHANGE_LIVE_WALLPAPER).putExtra(
                WallpaperManager.EXTRA_LIVE_WALLPAPER_COMPONENT,
                ComponentName(this, SpatialWallpaperService::class.java),
            ),
        )
    }

    private companion object {
        const val PICK = 1
    }
}
