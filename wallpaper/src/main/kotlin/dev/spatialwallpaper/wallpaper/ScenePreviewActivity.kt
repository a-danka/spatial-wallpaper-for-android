package dev.spatialwallpaper.wallpaper

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.os.Bundle
import android.view.Gravity
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.WindowInsets
import android.widget.FrameLayout
import android.widget.TextView
import java.io.File

/**
 * Full-screen tilt preview of one scene with the wallpaper's own [ScenePlayer]: the same
 * framing, depth, focus, render loop and options, so what you see is what the
 * wallpaper will show (PLAN.md §6, editor). Back returns to the library.
 */
class ScenePreviewActivity : Activity() {
    private lateinit var player: ScenePlayer

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val scene = File(intent.getStringExtra(EXTRA_SCENE) ?: return finish())
        player = ScenePlayer(this, "SpatialPreview")
        player.setScene(scene, null)

        val view = SurfaceView(this).apply {
            contentDescription = "Preview of the spatial scene; it moves as you tilt the phone"
        }
        view.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) = player.surfaceCreated(holder.surface)
            override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) =
                player.surfaceChanged(holder.surface, width, height)
            override fun surfaceDestroyed(holder: SurfaceHolder) = player.surfaceDestroyed()
        })
        val hint = TextView(this).apply {
            text = "Tilt the phone to see the depth"
            setTextColor(Color.WHITE)
            setShadowLayer(8f, 0f, 0f, Color.BLACK)
            textSize = 15f
            gravity = Gravity.CENTER
        }
        val root = FrameLayout(this).apply {
            addView(view)
            addView(hint, FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM,
            ))
            setOnApplyWindowInsetsListener { _, insets ->
                val bars = insets.getInsets(WindowInsets.Type.systemBars())
                hint.setPadding(0, 0, 0, bars.bottom + (48 * resources.displayMetrics.density).toInt())
                insets
            }
        }
        setContentView(root)
        window.insetsController?.hide(WindowInsets.Type.statusBars())
    }

    override fun onResume() {
        super.onResume()
        player.setExclusive(true)
        player.setVisible(true)
    }

    override fun onPause() {
        player.setVisible(false)
        player.setExclusive(false)
        super.onPause()
    }

    override fun onDestroy() {
        if (::player.isInitialized) player.quit()
        super.onDestroy()
    }

    companion object {
        private const val EXTRA_SCENE = "scene"

        fun intent(context: Context, scene: File): Intent =
            Intent(context, ScenePreviewActivity::class.java).putExtra(EXTRA_SCENE, scene.path)
    }
}
