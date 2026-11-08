package dev.spatialwallpaper.wallpaper

import androidx.activity.ComponentActivity
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.EnterExitState
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.Image
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import android.view.WindowInsetsController
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * The library, or the open scene's editor, cross-faded. The editor's live view starts once
 * the fade has finished (it fades in from black over its first frames).
 */
@Composable
fun LibraryAndEditor(editor: SceneEditor?, onEditorClosed: () -> Unit, library: @Composable () -> Unit) {
    val effects = MaterialTheme.motionScheme.defaultEffectsSpec<Float>()
    AnimatedContent(
        targetState = editor,
        contentKey = { it?.scene?.path },
        transitionSpec = { fadeIn(effects) togetherWith fadeOut(effects) },
        label = "library-editor",
    ) { open ->
        if (open == null) {
            library()
        } else {
            val settled = transition.currentState == EnterExitState.Visible &&
                transition.targetState == EnterExitState.Visible
            EditorHost(open, liveAllowed = settled, onClosed = onEditorClosed)
        }
    }
}

@Composable
private fun EditorHost(editor: SceneEditor, liveAllowed: Boolean, onClosed: () -> Unit) {
    val context = LocalContext.current
    val activity = context as ComponentActivity
    DisposableEffect(editor) {
        // Light status and navigation bar icons over the photo; the library's back after.
        val controller = activity.window.insetsController
        val mask = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
        val before = controller?.systemBarsAppearance ?: 0
        controller?.setSystemBarsAppearance(0, mask)
        onDispose {
            controller?.setSystemBarsAppearance(before and mask, mask)
            editor.dispose()
        }
    }
    val dark = isSystemInDarkTheme()
    val base = if (dark) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)
    // The editor's colours come from this scene's photo (§3.3).
    val sceneScheme by produceState<ColorScheme?>(null, editor, dark) {
        value = withContext(Dispatchers.Default) {
            loadPhoto(context, editor.scene, 256)?.let { runCatching { sceneColorScheme(it, dark, base) }.getOrNull() }
        }
    }
    val aspect = run {
        val b = activity.windowManager.maximumWindowMetrics.bounds
        minOf(b.width(), b.height()).toFloat() / maxOf(b.width(), b.height())
    }
    // The photo at screen resolution, for the back gesture (decoded in the background).
    val photo by produceState(TileImages.cachedFull(editor.scene), editor) {
        if (value == null) value = withContext(Dispatchers.IO) {
            val b = activity.windowManager.maximumWindowMetrics.bounds
            TileImages.loadFull(context, editor.scene, aspect, maxOf(b.width(), b.height()))
        }
    }
    SpatialTheme(sceneScheme = sceneScheme) {
        editor.Content(liveAllowed = liveAllowed, onClose = onClosed) {
            EditorBackdrop(editor, photo)
        }
    }
}

/** The scene's photo at rest, full screen: what the back gesture shrinks. */
@Composable
private fun EditorBackdrop(editor: SceneEditor, photo: ImageBitmap?) {
    Box(Modifier.fillMaxSize()) {
        photo?.let {
            Image(
                it,
                contentDescription = null,
                contentScale = ContentScale.Crop,
                // The live view frames the photo with the overscan zoom: match it.
                modifier = Modifier.fillMaxSize().graphicsLayer {
                    scaleX = editor.overscan
                    scaleY = editor.overscan
                },
            )
        }
    }
}
