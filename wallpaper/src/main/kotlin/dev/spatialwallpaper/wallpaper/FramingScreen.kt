package dev.spatialwallpaper.wallpaper

import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.media.ExifInterface
import androidx.activity.compose.BackHandler
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.VectorConverter
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.Image
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import android.view.WindowInsetsController
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.width
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.runtime.DisposableEffect
import androidx.compose.ui.graphics.asAndroidBitmap
import androidx.compose.ui.res.painterResource
import androidx.compose.material3.LoadingIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.ClipOp
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipPath
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Framing before generation (UX_DESIGN_SPEC.md §6.3): the whole photo, with a window in
 * the screen's shape the user drags to choose what the wallpaper shows; outside it a
 * scrim keeps the rest visible, since framing is a viewport, not a crop (SHARP sees the
 * whole photo). [onCreate] gets the window's offset from the photo's centre in the
 * photo's own (upright) pixels, as Scenes.Settings.frameX / frameY.
 */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
fun FramingScreen(photo: File, onCreate: (frameX: Float, frameY: Float) -> Unit, onCancel: () -> Unit) {
    BackHandler(onBack = onCancel)
    val context = LocalContext.current
    val haptics = LocalHapticFeedback.current
    val density = LocalDensity.current
    val aspect = remember {
        val b = context.getSystemService(android.view.WindowManager::class.java).maximumWindowMetrics.bounds
        minOf(b.width(), b.height()).toFloat() / maxOf(b.width(), b.height())
    }
    // The photo upright, about screen-sized, and its upright size in source pixels.
    val loading by produceState<Result<Pair<ImageBitmap, Size>>?>(null, photo) {
        value = withContext(Dispatchers.IO) { runCatching { loadUpright(photo) } }
    }
    val loaded = loading?.getOrNull()
    val failed = loading?.isFailure == true
    LaunchedEffect(loading) {
        loading?.exceptionOrNull()?.let { EventLog.add(context, "framing: couldn't open ${photo.name} (${photo.length()} bytes): $it") }
    }
    // A dark scheme from the photo (as the editor that follows themes from its scene): the
    // stage stays dark like a media viewer, but every colour is a role. The wallpaper's
    // dynamic dark scheme until the photo's is ready.
    val darkBase = remember { dynamicDarkColorScheme(context) }
    val photoScheme by produceState<ColorScheme?>(null, loaded) {
        val image = loaded?.first ?: return@produceState
        value = withContext(Dispatchers.Default) { runCatching { sceneColorScheme(image.asAndroidBitmap(), true, darkBase) }.getOrNull() }
    }
    // Light status and navigation bar icons over the dark stage, the library's back after.
    val activity = context as? androidx.activity.ComponentActivity
    DisposableEffect(Unit) {
        val controller = activity?.window?.insetsController
        val mask = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
        val before = controller?.systemBarsAppearance ?: 0
        controller?.setSystemBarsAppearance(0, mask)
        onDispose { controller?.setSystemBarsAppearance(before and mask, mask) }
    }
    var offset by remember { mutableStateOf(Offset.Zero) }  // window centre - photo centre, source px
    val scope = rememberCoroutineScope()

    SpatialTheme(sceneScheme = photoScheme ?: darkBase) {
    val colors = MaterialTheme.colorScheme
    val centreSpec = MaterialTheme.motionScheme.defaultSpatialSpec<Offset>()
    Box(Modifier.fillMaxSize().background(colors.surfaceContainerLowest)) {
        val pair = loaded
        if (pair == null && failed) {
            // Not a spinner forever: the photo couldn't be opened.
            Column(
                Modifier.align(Alignment.Center).padding(32.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Text("Couldn't open this photo", style = MaterialTheme.typography.titleLargeEmphasized, color = colors.onSurface)
                Text(
                    "If it's only in the cloud, open it in Google Photos once to download it, then try again.",
                    style = MaterialTheme.typography.bodyMedium, color = colors.onSurfaceVariant,
                    textAlign = androidx.compose.ui.text.style.TextAlign.Center,
                )
                Button(onClick = onCancel) { Text("Back") }
            }
        } else if (pair == null) {
            LoadingIndicator(Modifier.align(Alignment.Center).size(72.dp))
        } else {
            val (image, source) = pair
            BoxWithConstraints(
                Modifier.fillMaxSize().statusBarsPadding().padding(top = 56.dp, bottom = 168.dp).navigationBarsPadding(),
                contentAlignment = Alignment.Center,
            ) {
                // The photo fits the area; the window is the screen-shaped part a cover fit shows.
                val areaW = with(density) { maxWidth.toPx() }
                val areaH = with(density) { maxHeight.toPx() }
                val scale = minOf(areaW / source.width, areaH / source.height)  // view px per source px
                val shownW = source.width * scale
                val shownH = source.height * scale
                val windowW = minOf(source.width, source.height * aspect)
                val windowH = minOf(source.height, source.width / aspect)
                val slackX = (source.width - windowW) / 2f
                val slackY = (source.height - windowH) / 2f
                Box(
                    Modifier
                        .size(with(density) { shownW.toDp() }, with(density) { shownH.toDp() })
                        .semantics { contentDescription = "Photo. Drag to choose what your wallpaper shows." }
                        .pointerInput(scale, slackX, slackY) {
                            var atEdge = false
                            detectDragGestures(onDragStart = { atEdge = false }) { change, drag ->
                                change.consume()
                                val next = Offset(
                                    (offset.x + drag.x / scale).coerceIn(-slackX, slackX),
                                    (offset.y + drag.y / scale).coerceIn(-slackY, slackY),
                                )
                                val edge = (slackX > 0f && kotlin.math.abs(next.x) >= slackX) || (slackY > 0f && kotlin.math.abs(next.y) >= slackY)
                                if (edge && !atEdge) haptics.performHapticFeedback(HapticFeedbackType.GestureThresholdActivate)
                                atEdge = edge
                                offset = next
                            }
                        },
                ) {
                    Image(image, contentDescription = null, contentScale = ContentScale.FillBounds, modifier = Modifier.fillMaxSize())
                    val outline = MaterialTheme.colorScheme.primary
                    Canvas(Modifier.fillMaxSize()) {
                        val w = windowW * scale
                        val h = windowH * scale
                        val left = (size.width - w) / 2f + offset.x * scale
                        val top = (size.height - h) / 2f + offset.y * scale
                        val corner = CornerRadius(w * 0.09f)  // a phone screen's rounded corners
                        val window = Path().apply {
                            addRoundRect(androidx.compose.ui.geometry.RoundRect(left, top, left + w, top + h, corner))
                        }
                        clipPath(window, ClipOp.Difference) { drawRect(colors.scrim.copy(alpha = 0.6f)) }
                        drawRoundRect(outline, Offset(left, top), Size(w, h), corner, style = Stroke(3.dp.toPx()))
                    }
                }
            }
            Text(
                if (slackOf(source, aspect).let { it.width > 1f || it.height > 1f }) "Drag to choose what your wallpaper shows"
                else "This photo fills the screen",
                style = MaterialTheme.typography.titleMediumEmphasized,
                color = colors.onSurface,
                modifier = Modifier.align(Alignment.TopCenter).statusBarsPadding().padding(top = 16.dp),
            )
        }
        Column(
            Modifier.align(Alignment.BottomCenter).navigationBarsPadding().padding(horizontal = 24.dp, vertical = 16.dp).fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(8.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            // The step's one primary action: an expressive medium button (56 dp) from the size tokens.
            val size = ButtonDefaults.MediumContainerHeight
            Button(
                onClick = {
                    haptics.performHapticFeedback(HapticFeedbackType.Confirm)
                    onCreate(offset.x, offset.y)
                },
                enabled = loaded != null,
                modifier = Modifier.fillMaxWidth().heightIn(min = size),
                contentPadding = ButtonDefaults.contentPaddingFor(size),
            ) {
                Icon(painterResource(R.drawable.ic_add), contentDescription = null, modifier = Modifier.size(ButtonDefaults.iconSizeFor(size)))
                Spacer(Modifier.width(ButtonDefaults.iconSpacingFor(size)))
                Text("Create scene", style = ButtonDefaults.textStyleFor(size))
            }
            // Secondary pair: Cancel (text) and Centre (tonal, with its own disabled colours).
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                TextButton(onClick = onCancel) { Text("Cancel") }
                FilledTonalButton(
                    onClick = {
                        scope.launch {
                            val anim = Animatable(offset, Offset.VectorConverter)
                            anim.animateTo(Offset.Zero, centreSpec) { offset = value }
                        }
                    },
                    enabled = offset != Offset.Zero,
                ) { Text("Centre") }
            }
        }
    }
    }
}

private fun slackOf(source: Size, aspect: Float) = Size(
    source.width - minOf(source.width, source.height * aspect),
    source.height - minOf(source.height, source.width / aspect),
)

/** The photo upright (EXIF applied), about 1600 px on its long side, and its upright source size. */
private fun loadUpright(photo: File): Pair<ImageBitmap, Size> {
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeFile(photo.path, bounds)
    val rotated = when (runCatching { ExifInterface(photo.path).getAttributeInt(ExifInterface.TAG_ORIENTATION, 1) }.getOrDefault(1)) {
        ExifInterface.ORIENTATION_ROTATE_90, ExifInterface.ORIENTATION_ROTATE_270,
        ExifInterface.ORIENTATION_TRANSPOSE, ExifInterface.ORIENTATION_TRANSVERSE -> true
        else -> false
    }
    val source = if (rotated) Size(bounds.outHeight.toFloat(), bounds.outWidth.toFloat()) else Size(bounds.outWidth.toFloat(), bounds.outHeight.toFloat())
    val bitmap = ImageDecoder.decodeBitmap(ImageDecoder.createSource(photo)) { decoder, info, _ ->
        decoder.setTargetSampleSize(maxOf(1, maxOf(info.size.width, info.size.height) / 1600))
        decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
    }
    if (bitmap.hasGainmap()) bitmap.gainmap = null
    return bitmap.asImageBitmap() to source
}

/**
 * While a picked photo is copied: a photo only in the cloud downloads first, which can
 * take a while. The framing screen's dark stage, a loading indicator, and Cancel.
 */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
fun FetchingPhoto(onCancel: () -> Unit) {
    BackHandler(onBack = onCancel)
    val context = LocalContext.current
    SpatialTheme(sceneScheme = remember { dynamicDarkColorScheme(context) }) {
        val colors = MaterialTheme.colorScheme
        Box(Modifier.fillMaxSize().background(colors.surfaceContainerLowest)) {
            Column(
                Modifier.align(Alignment.Center).padding(32.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                LoadingIndicator(Modifier.size(72.dp))
                Text("Getting your photo", style = MaterialTheme.typography.titleLargeEmphasized, color = colors.onSurface)
                Text(
                    "Photos stored only in the cloud download first.",
                    style = MaterialTheme.typography.bodyMedium, color = colors.onSurfaceVariant,
                    textAlign = androidx.compose.ui.text.style.TextAlign.Center,
                )
                TextButton(onClick = onCancel) { Text("Cancel") }
            }
        }
    }
}
