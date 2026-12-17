package dev.spatialwallpaper.wallpaper

import android.app.WallpaperManager
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.provider.Settings
import android.view.SurfaceHolder
import android.view.SurfaceView
import androidx.activity.ComponentActivity
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.BackHandler
import androidx.activity.compose.PredictiveBackHandler
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsDraggedAsState
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.ui.draw.alpha
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.FloatingToolbarDefaults
import androidx.compose.material3.HorizontalFloatingToolbar
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LoadingIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.ToggleButton
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.CustomAccessibilityAction
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.customActions
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import java.io.File
import androidx.compose.foundation.verticalScroll
import kotlin.concurrent.thread
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * The scene editor (UX_DESIGN_SPEC.md §5.2, §6.4): the scene full screen and live, as the
 * wallpaper will show it, with a floating toolbar for Focus, Depth and Frame. Changes show
 * at once on the unpruned scene ([ScenePlayer.startEditing]); the fitted scene is remade
 * once, when the editor closes or the scene is set as wallpaper.
 *
 * Shown inside [MainActivity], cross-faded with the library. Create
 * one per opened scene and [dispose] it when the editor leaves the screen.
 */
/** Screen px of the most-moving content per finger px in the Reframe drag. */
private const val REFRAME_DRAG_GAIN = 0.5f

class SceneEditor(private val activity: ComponentActivity, val scene: File, val reveal: Boolean) {
    private val full: File? = Scenes.fullOf(activity, scene)
    private val reframeOn = Scenes.experimentalReframe(activity)  // the experimental Reframe tool
    private val player = ScenePlayer(activity, "SpatialEditor")

    // Editor state (Compose reads these).
    private var settings by mutableStateOf(Scenes.settings(activity, scene))
    private var saved = settings  // what the fitted scene was made with
    var saving by mutableStateOf(false)
        private set
    private var measuring by mutableStateOf(false)  // automatic Depth being measured
    private var focusing by mutableStateOf(false)  // a focus being looked up
    private var message by mutableStateOf<String?>(null)

    // While a finger adjusts something (a slider, or a drag on the picture), the panel and
    // toolbar fade so the picture shows, and come back when it lifts.
    private var adjusting by mutableStateOf(false)
    private val fade = Animatable(0f)

    /** Fades with [fade]. Everything below the picture uses it except the Depth and Motion
     *  sliders, which stay so the finger on them can see where it is. */
    private fun Modifier.faded() = graphicsLayer { alpha = 1f - 0.85f * fade.value }

    /** A slider's touch source that fades the controls while it is held. */
    @Composable
    private fun adjustingSource(): MutableInteractionSource {
        val src = remember { MutableInteractionSource() }
        val pressed by src.collectIsPressedAsState()
        val dragged by src.collectIsDraggedAsState()
        val held = pressed || dragged
        LaunchedEffect(held) { adjusting = held }
        return src
    }
    private var measureId = 0
    private var focusPulse by androidx.compose.runtime.mutableIntStateOf(0)  // a new focus: light up what stays still

    // The live view: whether its surface shows a frame yet, and its last frame, which
    // covers it on returning to the app (a SurfaceView is black until it draws again).
    private var surfaceView: android.view.SurfaceView? = null
    private var liveDrawn by mutableStateOf(false)
    private var lastFrame by mutableStateOf<androidx.compose.ui.graphics.ImageBitmap?>(null)

    init {
        player.onFirstFrame = { liveDrawn = true }
        full?.let { player.startEditing(it, settings, null) } ?: player.setScene(scene, null)
        if (full != null && settings.autoIntensity == null) measureAuto(settings, apply = false)
    }

    /** Shown (the activity resumed) or not: sensors, frames and the GPU to itself. */
    fun setShown(shown: Boolean) {
        if (shown) {
            player.setExclusive(true)
            player.setVisible(true)
            if (surfaceView != null) {
                liveDrawn = false  // the last frame covers the view until it draws again
                player.expectFirstFrame()
            }
        } else {
            captureLastFrame()
            player.setVisible(false)
            player.setExclusive(false)
        }
    }

    /** Copies the live view's current frame (asynchronously) into [lastFrame]. */
    private fun captureLastFrame() {
        val view = surfaceView ?: return
        if (!liveDrawn || view.width <= 0 || !view.holder.surface.isValid) return
        val bitmap = Bitmap.createBitmap(view.width / 2, view.height / 2, Bitmap.Config.ARGB_8888)
        runCatching {
            android.view.PixelCopy.request(view, bitmap, { result ->
                if (result == android.view.PixelCopy.SUCCESS) lastFrame = bitmap.asImageBitmap()
            }, android.os.Handler(android.os.Looper.getMainLooper()))
        }
    }

    // The live view's frame at the start of a back gesture: the gesture shrinks this exact
    // picture (the photo at rest made a tilted view jump), and it then fades into the photo.
    private var gestureFrame by mutableStateOf<androidx.compose.ui.graphics.ImageBitmap?>(null)

    /** Copies the frame on screen (asynchronously, full resolution) into [gestureFrame]. */
    private fun captureGestureFrame() {
        val view = surfaceView ?: return
        if (!liveDrawn || view.width <= 0 || !view.holder.surface.isValid) return
        val bitmap = Bitmap.createBitmap(view.width, view.height, Bitmap.Config.ARGB_8888)
        runCatching {
            android.view.PixelCopy.request(view, bitmap, { result ->
                if (result == android.view.PixelCopy.SUCCESS) gestureFrame = bitmap.asImageBitmap()
            }, android.os.Handler(android.os.Looper.getMainLooper()))
        }
    }

    /** True if Focus, Depth or Frame changed since the scene was last saved. */
    private val changed get() = needsRefit(settings, saved)

    fun dispose() {
        setShown(false)
        player.onFirstFrame = null
        player.quit()
        disposed = true
        wide?.let { thread(name = "backdrop-delete") { Thread.sleep(2000); it.delete() } }  // after the renderer let go
    }

    // Reframe's preview: the unpruned scene with its Backdrop, made when the tool first opens.
    private var wide: File? = null
    @Volatile private var disposed = false
    // The backdrop is painted (or can't be): until then the range and the drag wait, so
    // neither changes under the finger when it arrives.
    private var wideReady by mutableStateOf(false)

    // Reframe: how far this scene can turn each way (Reframe.reach), for the current focus,
    // framing, Depth and dolly; recomputed when one of them changes.
    private var reachKey = ""
    private var reachTable by mutableStateOf(FloatArray(Reframe.DIRECTIONS) { Reframe.MAX_ANGLE })

    private fun reachFor(s: Scenes.Settings): FloatArray {
        val key = "${s.focus} ${s.intensity} ${s.frameX} ${s.frameY} ${(s.view.dolly * 100).toInt()} ${player.overscanFor(Reframe.View())} ${player.backdropShown}"
        if (key != reachKey) {
            reachKey = key
            reachTable = Reframe.reach(s.view.dolly, player::overscanFor)
        }
        return reachTable
    }

    private val vibrator = activity.getSystemService(android.os.VibratorManager::class.java)?.defaultVibrator
    private val lowTicks = vibrator?.areAllPrimitivesSupported(android.os.VibrationEffect.Composition.PRIMITIVE_LOW_TICK) == true

    /** A light tick, `strength` 0..1 (the system's low tick primitive, as touch feedback). */
    private fun tick(strength: Float) {
        val v = vibrator ?: return
        if (!lowTicks) {
            activity.window.decorView.performHapticFeedback(android.view.HapticFeedbackConstants.SEGMENT_FREQUENT_TICK)
            return
        }
        runCatching { v.vibrate(
            android.os.VibrationEffect.startComposition()
                .addPrimitive(android.os.VibrationEffect.Composition.PRIMITIVE_LOW_TICK, strength.coerceIn(0.05f, 1f))
                .compose(),
            android.os.VibrationAttributes.createForUsage(android.os.VibrationAttributes.USAGE_TOUCH),
        ) }  // never let feedback break the gesture
    }

    /** One step of the Reframe drag or pinch (see the gesture over the preview). */
    private fun reframeGesture(pan: androidx.compose.ui.geometry.Offset, zoomChange: Float, atLimit: Boolean, setAtLimit: (Boolean) -> Unit) {
        if (!wideReady) return
        val v = settings.view
        val ppm = player.pxPerMetre
        val f = player.focusDepth
        if (ppm <= 0f || f <= 0f) return
        val table = reachFor(settings)
        val max = Reframe.MAX_ANGLE
        // Finger px to degrees: DRAG_GAIN screen px of the most-moving content per finger px.
        val perPx = Math.toDegrees((REFRAME_DRAG_GAIN / ppm / f).toDouble()).toFloat()
        var dYaw = -pan.x * perPx
        var dPitch = pan.y * perPx
        val before = kotlin.math.hypot(v.yaw, v.pitch) / Reframe.reachToward(table, v.yaw, v.pitch).coerceAtLeast(0.1f)
        if (dYaw * v.yaw + dPitch * v.pitch > 0f) {  // outwards: resistance grows towards the limit
            val k = 1f - 0.7f * (before * before).coerceAtMost(1f)
            dYaw *= k
            dPitch *= k
        }
        val dolly = (v.dolly + (zoomChange - 1f) * 0.6f).coerceIn(Reframe.DOLLY_RANGE.start, Reframe.DOLLY_RANGE.endInclusive)
        val wanted = Reframe.View((v.yaw + dYaw).coerceIn(-max, max), (v.pitch + dPitch).coerceIn(-max, max), dolly)
        val next = Reframe.limit(wanted, player::overscanFor)
        val after = (kotlin.math.hypot(next.yaw, next.pitch) /
            Reframe.reachToward(reachFor(settings.copy(view = next)), next.yaw, next.pitch).coerceAtLeast(0.1f)).coerceIn(0f, 1f)
        // Ten ticks from straight on to the limit, firmer the further out; a click at the limit.
        val limit = next != wanted || after >= 0.98f || (zoomChange != 1f && dolly != v.dolly + (zoomChange - 1f) * 0.6f)
        if (limit && !atLimit) activity.window.decorView.performHapticFeedback(android.view.HapticFeedbackConstants.GESTURE_THRESHOLD_ACTIVATE)
        else if (!limit && (after * 10).toInt() != (before.coerceAtMost(1f) * 10).toInt()) tick(0.15f + 0.85f * after * after)
        else if (!limit && (next.dolly / 0.05f).toInt() != (v.dolly / 0.05f).toInt()) tick(0.2f + 0.6f * kotlin.math.abs(next.dolly) / 0.5f)
        setAtLimit(limit)
        if (next != v) update(settings.copy(view = next))
    }

    private fun ensureWide() {
        if (wide != null) return
        val f = full ?: run { wideReady = true; return }
        val photo = Scenes.photoOf(activity, scene) ?: run { wideReady = true; return }
        val out = File(f.parentFile, Scenes.baseName(scene) + ScenePlayer.WIDE_SUFFIX)
        wide = out
        thread(name = "backdrop") {
            val ok = runCatching { Backdrop.write(activity, f, out, photo) }
                .onFailure { android.util.Log.e("SpatialEditor", "backdrop failed", it) }.isSuccess
            activity.runOnUiThread {
                if (ok && !disposed) player.replaceEditingFile(out)
                wideReady = true
            }
        }
    }

    /** The live view's overscan zoom (for the backdrop photo to match it). */
    val overscan: Float get() = player.overscan

    private val screenSize: Pair<Int, Int>
        get() = activity.windowManager.maximumWindowMetrics.bounds.let { minOf(it.width(), it.height()) to maxOf(it.width(), it.height()) }

    private fun update(new: Scenes.Settings) {
        settings = new
        player.edit(new)
    }

    /** The automatic Depth for the current focus and framing; with [apply], also used. */
    private fun measureAuto(from: Scenes.Settings, apply: Boolean) {
        val f = full ?: return
        val id = ++measureId
        measuring = true
        val (w, h) = screenSize
        thread(name = "auto-depth") {
            val measured = runCatching { Scenes.withAutoDepth(f, from, w, h, apply) }.getOrNull()
            activity.runOnUiThread {
                if (id != measureId) return@runOnUiThread  // superseded by a newer change
                measuring = false
                if (measured == null) return@runOnUiThread
                // Keep what the user changed meanwhile; take the measurement and, if asked, its Depth.
                val now = settings
                update(now.copy(
                    autoIntensity = measured.autoIntensity, holes = measured.holes, autoKey = measured.autoKey,
                    intensity = if (apply) measured.intensity else now.intensity,
                ))
            }
        }
    }

    /** Focus or framing changed: re-measure the automatic Depth, and follow it if the scene does. */
    private fun afterFocusOrFrame(new: Scenes.Settings) {
        val follows = Scenes.followsAuto(settings)
        update(new)
        measureAuto(new, apply = follows)
    }

    private fun focusAt(x: Float, y: Float) {
        val f = full ?: return
        val (u, v) = player.photoPoint(x, y) ?: return
        focusing = true
        thread(name = "focus") {
            val focus = runCatching { depthAt(f, readSceneGeometry(f), u, v) }.getOrNull()
            activity.runOnUiThread {
                focusing = false
                if (focus == null) message = "Nothing to focus on there." else {
                    message = null
                    afterFocusOrFrame(settings.copy(focus = focus))
                    focusPulse++
                }
            }
        }
    }

    private fun focusOnSubject() {
        val f = full ?: return
        val photo = Scenes.photoOf(activity, scene) ?: return
        focusing = true
        thread(name = "subject") {
            val focus = SubjectFocus.focusOf(activity, photo, f)
            activity.runOnUiThread {
                focusing = false
                if (focus == null) message = "No clear subject found in this photo." else {
                    message = null
                    afterFocusOrFrame(settings.copy(focus = focus))
                    focusPulse++
                }
            }
        }
    }

    /** True if the fitted scene must be remade (what it was cut for changed). */
    private fun needsRefit(a: Scenes.Settings, b: Scenes.Settings) =
        a.intensity != b.intensity || a.focus != b.focus || a.frameX != b.frameX || a.frameY != b.frameY || a.view != b.view

    /** Saves the settings, remaking the fitted scene if needed (about 6 s), then runs [then]. */
    private fun save(then: () -> Unit) {
        val now = settings
        if (!needsRefit(now, saved)) {
            if (now != saved) Scenes.saveSettings(activity, scene, now)  // e.g. a new automatic Depth
            then()
            return
        }
        saving = true
        val (w, h) = screenSize
        thread(name = "refit") {
            val ok = runCatching { Scenes.refit(activity, scene, now, w, h) }.isSuccess
            activity.runOnUiThread {
                saving = false
                if (ok) {
                    saved = now
                    then()
                } else {
                    message = "Couldn't save the changes. Try again."
                }
            }
        }
    }

    /** Where "Set wallpaper" puts the scene. */
    private enum class Screens(val label: String, val icon: Int, val home: Boolean, val lock: Boolean, val done: String) {
        HOME("Home screen", R.drawable.ic_home, true, false, "Set as your home screen wallpaper"),
        LOCK("Lock screen", R.drawable.ic_lock, false, true, "Set as your lock screen wallpaper"),
        BOTH("Home and lock screens", R.drawable.ic_smartphone, true, true, "Set as your home and lock screen wallpaper"),
    }

    private var applied by mutableStateOf<String?>(null)  // confirmation after a direct set or an export
    private var exporting by mutableStateOf(false)

    /** Writes the scene (its unpruned copy if there is one) as a .ply to `uri`. */
    private fun export(uri: android.net.Uri) {
        val source = full ?: scene
        exporting = true
        message = null
        thread(name = "export-ply") {
            val result = runCatching {
                activity.contentResolver.openOutputStream(uri)!!.use { ScenePly.export(source, it) }
            }
            activity.runOnUiThread {
                exporting = false
                result.onSuccess { applied = "Exported %,d splats".format(it) }
                    .onFailure { message = "Couldn't export the scene." }
            }
        }
    }

    /**
     * True if the scene can go on these screens without the system's preview: this app's
     * wallpaper already runs there, so choosing the scene is the app's own setting. Only the
     * system may install a live wallpaper (setWallpaperComponent is a system API), so a new
     * screen goes through its preview, which also asks home or lock and can't be preselected.
     */
    private fun canSetDirectly(target: Screens): Boolean {
        val wm = WallpaperManager.getInstance(activity)
        val ours = ComponentName(activity, SpatialWallpaperService::class.java)
        val homeOurs = wm.getWallpaperInfo(WallpaperManager.FLAG_SYSTEM)?.component == ours
        val lockSeparate = wm.getWallpaperId(WallpaperManager.FLAG_LOCK) >= 0
        val lockOurs = lockSeparate && wm.getWallpaperInfo(WallpaperManager.FLAG_LOCK)?.component == ours
        val shared = homeOurs && !lockSeparate  // one engine draws both screens
        return when (target) {
            Screens.BOTH -> shared || (homeOurs && lockOurs)
            Screens.HOME -> homeOurs && !shared  // a shared engine would change the lock screen too
            Screens.LOCK -> lockOurs
        }
    }

    private fun setAsWallpaper(target: Screens) = save {
        if (canSetDirectly(target)) {
            Scenes.setChosen(activity, scene, target.home, target.lock)
            EventLog.add(activity, "editor: ${scene.name} set directly for ${target.name}")
            applied = target.done
            return@save
        }
        Scenes.setPending(activity, scene)
        // The system's live-wallpaper preview, with its own home / lock / both choice.
        activity.startActivity(
            Intent(WallpaperManager.ACTION_CHANGE_LIVE_WALLPAPER).putExtra(
                WallpaperManager.EXTRA_LIVE_WALLPAPER_COMPONENT,
                ComponentName(activity, SpatialWallpaperService::class.java),
            ),
        )
    }

    private enum class Tool { FOCUS, DEPTH, MOTION, FRAME, REFRAME }

    /** What the Frame tool overlays: the lock screen's clock (small or large), or the home screen. */
    private enum class FrameView { LOCK, LOCK_LARGE, HOME }
    // Remembered per scene (UX_DESIGN_SPEC.md §5.2).
    private var frameView by mutableStateOf(
        runCatching { FrameView.valueOf(Scenes.frameView(activity, scene)) }.getOrDefault(FrameView.LOCK),
    )

    /**
     * The editor. The live preview starts once [liveAllowed] (the opening fade has finished)
     * and fades in from black; [backdrop] (the scene's photo at rest) replaces it during the
     * back gesture and closing. [onClose] after saving.
     */
    @OptIn(ExperimentalMaterial3ExpressiveApi::class)
    @Composable
    fun Content(liveAllowed: Boolean, onClose: () -> Unit, backdrop: @Composable () -> Unit) {
        val haptics = LocalHapticFeedback.current
        val density = LocalDensity.current
        val scope = rememberCoroutineScope()
        var tool by remember { mutableStateOf<Tool?>(null) }
        var menu by remember { mutableStateOf(false) }
        var confirmDelete by remember { mutableStateOf(false) }
        var showInfo by remember { mutableStateOf(false) }
        var ring by remember { mutableStateOf<Offset?>(null) }
        val ringAnim = remember { Animatable(0f) }
        val fadeIn = MaterialTheme.motionScheme.fastEffectsSpec<Float>()
        val fadeBack = MaterialTheme.motionScheme.defaultEffectsSpec<Float>()
        LaunchedEffect(adjusting) { fade.animateTo(if (adjusting) 1f else 0f, if (adjusting) fadeIn else fadeBack) }
        val ringSpec = MaterialTheme.motionScheme.fastSpatialSpec<Float>()
        var showReady by remember { mutableStateOf(false) }
        var chooseScreens by remember { mutableStateOf(false) }
        // Export: the unpruned scene as a standard Gaussian splatting PLY, to a file the user picks.
        val exportPly = rememberLauncherForActivityResult(
            ActivityResultContracts.CreateDocument("application/octet-stream"),
        ) { uri -> uri?.let(::export) }
        LaunchedEffect(applied) {
            if (applied != null) {
                haptics.performHapticFeedback(HapticFeedbackType.Confirm)
                delay(2500)
                applied = null
            }
        }
        val editable = full != null
        val clockColor by produceState(Color.White) {
            value = withContext(Dispatchers.Default) {
                loadPhoto(activity, scene, 256)?.let { runCatching { lockClockColor(it) }.getOrNull() } ?: Color.White
            }
        }
        val reduceMotion = remember {
            Settings.Global.getFloat(activity.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) == 0f
        }

        // Predictive back (§4): the editor shrinks with the gesture (scale 1 to 0.9, corners
        // to 28 dp), on a copy of the live view's frame rather than the view itself (a
        // SurfaceView doesn't follow the scale and clip). The copy is the picture exactly as
        // it was, tilted or not, and stays through closing (the library fades in over it):
        // the photo at rest in its place made a tilted view jump, and a fade into the photo
        // showed as a morph. Releasing saves and closes.
        var backProgress by remember { androidx.compose.runtime.mutableFloatStateOf(0f) }
        var closing by remember { mutableStateOf(false) }
        val requestClose = {
            closing = true
            save(onClose)
        }
        // Leaves without saving: the scene stays as it was.
        val discard = {
            closing = true
            onClose()
        }
        PredictiveBackHandler(enabled = !saving && tool == null) { events ->
            gestureFrame = null
            captureGestureFrame()
            try {
                events.collect { backProgress = it.progress }
                requestClose()
            } catch (e: kotlin.coroutines.cancellation.CancellationException) {
                backProgress = 0f  // the copy fades back into the live view
                throw e
            }
        }
        BackHandler(enabled = tool != null && !saving) { tool = null }  // first close an open panel
        // The live view stays during the back gesture, under the photo: a gesture taken back
        // returns to it without a new (black) surface.
        val showLive = liveAllowed && !closing
        val liveShown = showLive && liveDrawn && backProgress == 0f
        // A cover over the live view until its first frames are on screen (a new SurfaceView
        // is black until then), then fading out: black when the editor opens (the scene fades
        // in; a still photo there made it jump to the phone's tilt), the last frame on coming
        // back to the app. On the back gesture and closing the photo is shown instead,
        // shrinking with the gesture.
        val photoAlpha = remember { Animatable(1f) }
        LaunchedEffect(showLive) { if (!showLive) liveDrawn = false }  // a new surface next time
        // After a back gesture taken back, the photo (not black) fades out over the live view.
        var photoCover by remember { mutableStateOf(false) }
        if (backProgress > 0f && !photoCover) photoCover = true
        LaunchedEffect(liveShown) {
            if (liveShown) {
                delay(50)  // a couple of display frames for the first buffer to be composited
                photoAlpha.animateTo(0f, androidx.compose.animation.core.tween(250))
                photoCover = false
            } else {
                photoAlpha.snapTo(1f)
            }
        }

        // Focus tint: after a new focus, the parts at that depth (what stays still) light up
        // briefly. Not under reduce motion.
        LaunchedEffect(focusPulse) {
            if (focusPulse == 0 || reduceMotion) return@LaunchedEffect
            delay(150)  // the new focus is applied
            val pulse = Animatable(0f)
            val depth = player.focusDepth
            pulse.animateTo(1f, androidx.compose.animation.core.tween(1100)) {
                player.setHighlight(depth, 0.7f * sin(PI.toFloat() * value))
            }
            player.setHighlight(depth, 0f)
        }

        val revealColor = MaterialTheme.colorScheme.tertiary

        // Reveal (§5.1, light version): one gentle tilt sweep through the motion range,
        // then "Your scene is ready" and a confirm haptic.
        LaunchedEffect(reveal) {
            if (!reveal) return@LaunchedEffect
            if (!reduceMotion) {
                delay(500)
                val sweep = Animatable(0f)
                val g = player.geometry
                // Light travels from the nearest to the farthest depth (geometric steps).
                val near = (g?.depthNear ?: 1f).coerceAtLeast(0.1f)
                val far = (g?.depthFar ?: 4f).coerceIn(near * 1.5f, near * 30f)
                // The scene palette's tertiary colour, at low opacity (UX_DESIGN_SPEC.md §5.1).
                player.setHighlightColor(revealColor.toArgb())
                sweep.animateTo(1f, androidx.compose.animation.core.tween(1600)) {
                    val envelope = sin(PI.toFloat() * value)  // ease in and out of the loop
                    player.setManualTilt(0.9f * envelope * sin(2f * PI.toFloat() * value), 0.5f * envelope * sin(4f * PI.toFloat() * value))
                    player.setHighlight(near * Math.pow((far / near).toDouble(), value.toDouble()).toFloat(), 0.4f * envelope)
                }
                player.setHighlight(1f, 0f)
                player.setHighlightColor(0xFFFFF3E6.toInt())  // back to warm white (focus tint)
                player.setManualTilt(0f, 0f)
            }
            showReady = true
            haptics.performHapticFeedback(HapticFeedbackType.Confirm)
            delay(3500)
            showReady = false
        }

        val corner = with(density) { (ShapeExtraLarge * (backProgress * 10f).coerceAtMost(1f)).toPx() }
        Box(
            Modifier
                .fillMaxSize()
                .graphicsLayer {
                    val s = 1f - 0.1f * backProgress
                    scaleX = s
                    scaleY = s
                    shape = RoundedCornerShape(corner)
                    clip = true
                }
                .background(Color.Black),
        ) {
            if (showLive) AndroidView(
                factory = { ctx ->
                    SurfaceView(ctx).apply {
                        surfaceView = this
                        holder.addCallback(object : SurfaceHolder.Callback {
                            override fun surfaceCreated(holder: SurfaceHolder) {
                                liveDrawn = false
                                player.surfaceCreated(holder.surface)
                            }
                            override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) =
                                player.surfaceChanged(holder.surface, width, height)
                            override fun surfaceDestroyed(holder: SurfaceHolder) = player.surfaceDestroyed()
                        })
                    }
                },
                onRelease = { if (surfaceView === it) surfaceView = null },
                modifier = Modifier.fillMaxSize(),
            )
            // The first frame or two of a back gesture, until the copy of the frame arrives:
            // the live view itself stays uncovered (the scale is still about 1).
            val copyPending = backProgress > 0f && !closing && gestureFrame == null && liveDrawn
            Box(
                Modifier
                    .fillMaxSize()
                    .graphicsLayer { alpha = if (copyPending) 0f else if (liveShown) photoAlpha.value else 1f }
                    .background(Color.Black),
            ) {
                when {
                    closing || backProgress > 0f || photoCover -> gestureFrame?.let {
                        androidx.compose.foundation.Image(it, contentDescription = null, contentScale = androidx.compose.ui.layout.ContentScale.Crop, modifier = Modifier.fillMaxSize())
                    } ?: backdrop()  // no copy of the live view (it hadn't drawn yet): the photo at rest
                    else -> lastFrame?.let {
                        androidx.compose.foundation.Image(it, contentDescription = null, contentScale = androidx.compose.ui.layout.ContentScale.Crop, modifier = Modifier.fillMaxSize())
                    }
                }
                // Opening: the 3D view loads its scene (about 0.3 s); say so on the black.
                val loading = !closing && backProgress == 0f && lastFrame == null && !liveDrawn
                androidx.compose.animation.AnimatedVisibility(
                    visible = loading,
                    enter = fadeIn(MaterialTheme.motionScheme.defaultEffectsSpec()),
                    exit = fadeOut(MaterialTheme.motionScheme.fastEffectsSpec()),
                    modifier = Modifier.align(Alignment.Center),
                ) { LoadingIndicator(Modifier.size(72.dp)) }
            }

            // Gestures over the preview: tap sets the focus; drag tilts (or moves the framing).
            Box(
                Modifier
                    .fillMaxSize()
                    .semantics {
                        contentDescription = "3D preview of the scene. Tap to set what stays still; drag to tilt."
                        customActions = listOf(
                            CustomAccessibilityAction("Tilt left") { tiltBriefly(-0.7f, 0f); true },
                            CustomAccessibilityAction("Tilt right") { tiltBriefly(0.7f, 0f); true },
                            CustomAccessibilityAction("Tilt up") { tiltBriefly(0f, -0.7f); true },
                            CustomAccessibilityAction("Tilt down") { tiltBriefly(0f, 0.7f); true },
                            CustomAccessibilityAction("Set focus to centre") {
                                focusAt(activity.window.decorView.width / 2f, activity.window.decorView.height / 2f); true
                            },
                        )
                    }
                    .pointerInput(Unit) {
                        awaitEachGesture {
                            val down = awaitFirstDown(requireUnconsumed = false, pass = PointerEventPass.Initial)
                            var moved = false
                            do {
                                val event = awaitPointerEvent(PointerEventPass.Initial)
                                if (!moved && event.changes.any { (it.position - down.position).getDistance() > viewConfiguration.touchSlop }) {
                                    moved = true
                                    adjusting = true
                                }
                            } while (event.changes.any { it.pressed })
                            adjusting = false
                        }
                    }
                    .pointerInput(editable) {
                        if (!editable) return@pointerInput
                        detectTapGestures { p ->
                            haptics.performHapticFeedback(HapticFeedbackType.ContextClick)
                            ring = p
                            scope.launch {
                                ringAnim.snapTo(0f)
                                ringAnim.animateTo(1f, ringSpec)
                            }
                            focusAt(p.x, p.y)
                        }
                    }
                    .pointerInput(tool) {
                        if (tool != Tool.REFRAME) return@pointerInput
                        // Drag turns the viewpoint around the focus, as if turning the scene
                        // in your hand: the most-moving content follows the finger at the same
                        // speed on every photo. Pinch moves closer or back. The scene follows
                        // less the nearer it gets to this photo's limit, with ticks that grow
                        // firmer on the way (like the system's brightness slider).
                        var atLimit = false
                        detectTransformGestures { _, pan, zoomChange, _ -> reframeGesture(pan, zoomChange, atLimit) { atLimit = it } }
                    }
                    .pointerInput(tool) {
                        if (tool == Tool.REFRAME) return@pointerInput
                        var dragX = 0f
                        var dragY = 0f
                        var atLimit = false
                        detectDragGestures(
                            onDragStart = { dragX = 0f; dragY = 0f; atLimit = false },
                            onDragEnd = {
                                if (tool == Tool.FRAME) afterFocusOrFrame(settings) else player.setManualTilt(0f, 0f)
                            },
                            onDragCancel = { player.setManualTilt(0f, 0f) },
                        ) { change, drag ->
                            change.consume()
                            if (tool == Tool.FRAME) {
                                // Move the photo under the screen's window (photo px), within its slack.
                                val scale = player.sourceScale()
                                val (sx, sy) = player.frameSlackNow()
                                update(settings.copy(
                                    frameX = (settings.frameX - drag.x / scale).coerceIn(-sx, sx),
                                    frameY = (settings.frameY - drag.y / scale).coerceIn(-sy, sy),
                                ))
                            } else {
                                // As if tilting the phone: half the screen width is a full tilt.
                                dragX += drag.x
                                dragY += drag.y
                                val tx = (-dragX / (size.width / 2f)).coerceIn(-1f, 1f)
                                val ty = (-dragY / (size.height / 3f)).coerceIn(-1f, 1f)
                                val limit = abs(tx) >= 1f || abs(ty) >= 1f
                                if (limit && !atLimit) haptics.performHapticFeedback(HapticFeedbackType.GestureThresholdActivate)
                                atLimit = limit
                                player.setManualTilt(tx, ty)
                            }
                        }
                    },
            )

            // Focus ring: expands from the tap point.
            ring?.let { p ->
                val ringColor = MaterialTheme.colorScheme.tertiary
                val outline = MaterialTheme.colorScheme.surface
                Canvas(Modifier.fillMaxSize()) {
                    val t = ringAnim.value
                    if (t < 1f || focusing) {
                        val r = (16f + 24f * t) * density.density
                        drawCircle(outline, radius = r, center = p, style = Stroke(width = 5.dp.toPx()), alpha = 1f - 0.6f * t)
                        drawCircle(ringColor, radius = r, center = p, style = Stroke(width = 3.dp.toPx()), alpha = 1f - 0.6f * t)
                    }
                }
            }

            // Lock-screen clock while framing, so the subject can stay clear of it.
            if (tool == Tool.FRAME) when (frameView) {
                FrameView.LOCK -> LockClock(clockColor)
                FrameView.LOCK_LARGE -> LargeLockClock(clockColor)
                FrameView.HOME -> HomeScreenOverlay()
            }

            // Top: a scrim for the status bar's icons, and the top app bar's row (64 dp, 4 dp
            // insets) with filled tonal controls (MD3 over imagery: they carry their own
            // container, so they read over any photo, in the scene's own colours). A Row, not
            // TopAppBar: its surface would swallow taps and drags meant for the photo.
            Box(
                Modifier
                    .fillMaxWidth()
                    .height(140.dp)
                    .background(Brush.verticalGradient(listOf(MaterialTheme.colorScheme.scrim.copy(alpha = 0.32f), Color.Transparent))),
            )
            Row(
                Modifier.statusBarsPadding().fillMaxWidth().heightIn(min = 64.dp).padding(horizontal = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Tooltipped("Save and go back") {
                    FilledTonalIconButton(onClick = { if (!saving) requestClose() }) {
                        Icon(painterResource(R.drawable.ic_arrow_back), contentDescription = "Save and go back")
                    }
                }
                Spacer(Modifier.weight(1f))
                // Unsaved changes: leave without them (Back saves).
                AnimatedVisibility(
                    visible = changed && !saving,
                    enter = fadeIn(MaterialTheme.motionScheme.defaultEffectsSpec()) +
                        androidx.compose.animation.scaleIn(MaterialTheme.motionScheme.fastSpatialSpec(), initialScale = 0.8f),
                    exit = fadeOut(MaterialTheme.motionScheme.fastEffectsSpec()) +
                        androidx.compose.animation.scaleOut(MaterialTheme.motionScheme.fastSpatialSpec(), targetScale = 0.8f),
                ) {
                    FilledTonalButton(onClick = discard) { Text("Discard changes") }
                }
                Spacer(Modifier.width(4.dp))
                Box {
                    Tooltipped("More options") {
                        FilledTonalIconButton(onClick = { menu = true }) {
                            Icon(painterResource(R.drawable.ic_more_vert), contentDescription = "More options")
                        }
                    }
                    DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                        DropdownMenuItem(
                            text = { Text("Info") },
                            leadingIcon = { Icon(painterResource(R.drawable.ic_info), contentDescription = null) },
                            onClick = { menu = false; showInfo = true },
                        )
                        DropdownMenuItem(
                            text = { Text("Export as .ply") },
                            leadingIcon = { Icon(painterResource(R.drawable.ic_download), contentDescription = null) },
                            enabled = !exporting,
                            onClick = {
                                menu = false
                                exportPly.launch("${scene.name.substringBefore('.')}.ply")
                            },
                        )
                        DropdownMenuItem(
                            text = { Text("Delete") },
                            leadingIcon = { Icon(painterResource(R.drawable.ic_delete), contentDescription = null) },
                            onClick = { menu = false; confirmDelete = true },
                        )
                    }
                }
            }

            // Confirmation of a direct set.
            AnimatedVisibility(
                visible = applied != null,
                enter = fadeIn(MaterialTheme.motionScheme.defaultEffectsSpec()) +
                    slideInVertically(MaterialTheme.motionScheme.defaultSpatialSpec()) { -it / 2 },
                exit = fadeOut(MaterialTheme.motionScheme.defaultEffectsSpec()),
                modifier = Modifier.align(Alignment.TopCenter).statusBarsPadding().padding(top = 64.dp, start = 24.dp, end = 24.dp),
            ) {
                Surface(shape = androidx.compose.foundation.shape.CircleShape, color = MaterialTheme.colorScheme.primaryContainer) {
                    Row(
                        Modifier.padding(horizontal = 20.dp, vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Icon(painterResource(R.drawable.ic_check), contentDescription = null, tint = MaterialTheme.colorScheme.onPrimaryContainer)
                        Spacer(Modifier.width(10.dp))
                        Text(
                            applied.orEmpty(),
                            style = MaterialTheme.typography.titleMediumEmphasized,
                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                            modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
                        )
                    }
                }
            }

            // Reveal headline.
            AnimatedVisibility(
                visible = showReady,
                enter = fadeIn(MaterialTheme.motionScheme.defaultEffectsSpec()) +
                    slideInVertically(MaterialTheme.motionScheme.defaultSpatialSpec()) { -it / 2 },
                exit = fadeOut(MaterialTheme.motionScheme.defaultEffectsSpec()),
                modifier = Modifier.align(Alignment.TopCenter).statusBarsPadding().padding(top = 64.dp),
            ) {
                Surface(shape = androidx.compose.foundation.shape.CircleShape, color = MaterialTheme.colorScheme.primaryContainer) {
                    Text(
                        "Your scene is ready",
                        style = MaterialTheme.typography.headlineSmallEmphasized,
                        color = MaterialTheme.colorScheme.onPrimaryContainer,
                        modifier = Modifier
                            .padding(horizontal = 24.dp, vertical = 12.dp)
                            .semantics { liveRegion = LiveRegionMode.Polite },
                    )
                }
            }

            // Bottom: the open tool's panel above the toolbar and the primary action.
            Column(
                Modifier.align(Alignment.BottomCenter).navigationBarsPadding().padding(horizontal = 16.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                AnimatedVisibility(
                    visible = tool != null,
                    enter = slideInVertically(MaterialTheme.motionScheme.slowSpatialSpec()) { it } +
                        fadeIn(MaterialTheme.motionScheme.defaultEffectsSpec()),
                    exit = slideOutVertically(MaterialTheme.motionScheme.fastSpatialSpec()) { it } +
                        fadeOut(MaterialTheme.motionScheme.fastEffectsSpec()),
                ) {
                    // Opaque surfaceContainer, extra-large corners like a sheet, 24 dp padding on
                    // the 8 dp grid. The container is drawn behind (not the Surface's colour) so
                    // it can fade on its own while a slider on it stays.
                    val container = MaterialTheme.colorScheme.surfaceContainer
                    Surface(
                        shape = RoundedCornerShape(ShapeExtraLarge),
                        color = Color.Transparent,
                        contentColor = MaterialTheme.colorScheme.onSurface,
                        modifier = Modifier.fillMaxWidth()
                            .drawBehind { drawRect(container, alpha = 1f - 0.85f * fade.value) },
                    ) {
                        Column(Modifier.padding(24.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            when (tool) {
                                Tool.DEPTH -> DepthPanel()  // these fade all but their slider
                                Tool.MOTION -> MotionPanel()
                                else -> Column(Modifier.faded(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                                    when (tool) {
                                        Tool.FOCUS -> FocusPanel()
                                        Tool.FRAME -> FramePanel()
                                        Tool.REFRAME -> ReframePanel()
                                        else -> Unit
                                    }
                                }
                            }
                            message?.let {
                                Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error, modifier = Modifier.faded())
                            }
                        }
                    }
                }
                // Four tools and "Set wallpaper" share one row: on a narrow screen (or large text) the
                // button drops its icon so its label stays on one line.
                androidx.compose.foundation.layout.BoxWithConstraints(Modifier.fillMaxWidth().faded()) {
                val roomy = maxWidth >= 440.dp && density.fontScale < 1.3f
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    HorizontalFloatingToolbar(
                        expanded = true,
                        colors = FloatingToolbarDefaults.vibrantFloatingToolbarColors(),
                    ) {
                        fun pick(t: Tool) {
                            message = null
                            if (t == Tool.REFRAME) ensureWide()
                            tool = if (tool == t) null else t
                        }
                        ToolButton("Focus", R.drawable.ic_focus, tool == Tool.FOCUS, editable) { pick(Tool.FOCUS) }
                        ToolButton("Depth", R.drawable.ic_depth, tool == Tool.DEPTH, editable) { pick(Tool.DEPTH) }
                        ToolButton("Motion", R.drawable.ic_motion, tool == Tool.MOTION, true) { pick(Tool.MOTION) }
                        ToolButton("Frame", R.drawable.ic_frame, tool == Tool.FRAME, editable) { pick(Tool.FRAME) }
                        if (reframeOn) ToolButton("Reframe", R.drawable.ic_reframe, tool == Tool.REFRAME, editable) { pick(Tool.REFRAME) }
                    }
                    Spacer(Modifier.weight(1f))
                    // Expressive medium button (56 dp): height, padding, icon and label from the size tokens.
                    val buttonSize = androidx.compose.material3.ButtonDefaults.MediumContainerHeight
                    Button(
                        onClick = { chooseScreens = true },
                        enabled = !saving,
                        modifier = Modifier.heightIn(min = buttonSize),
                        contentPadding = androidx.compose.material3.ButtonDefaults.contentPaddingFor(buttonSize),
                    ) {
                        if (roomy) {
                            Icon(
                                painterResource(R.drawable.ic_wallpaper), contentDescription = null,
                                modifier = Modifier.size(androidx.compose.material3.ButtonDefaults.iconSizeFor(buttonSize)),
                            )
                            Spacer(Modifier.width(androidx.compose.material3.ButtonDefaults.iconSpacingFor(buttonSize)))
                        }
                        Text(
                            "Set wallpaper", maxLines = 1, softWrap = false,
                            style = androidx.compose.material3.ButtonDefaults.textStyleFor(buttonSize),
                        )
                    }
                }
                }
            }

            if (saving) {
                Box(
                    Modifier.fillMaxSize().background(MaterialTheme.colorScheme.scrim.copy(alpha = 0.5f)).pointerInput(Unit) { detectTapGestures { } },
                    contentAlignment = Alignment.Center,
                ) {
                    Surface(shape = RoundedCornerShape(ShapeExtraLarge), color = MaterialTheme.colorScheme.surfaceContainerHigh) {
                        Column(Modifier.padding(24.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                            LoadingIndicator(Modifier.size(56.dp))
                            Spacer(Modifier.height(12.dp))
                            Text("Saving your changes", style = MaterialTheme.typography.titleMedium)
                        }
                    }
                }
            }
        }

        if (chooseScreens) {
            AlertDialog(
                onDismissRequest = { chooseScreens = false },
                icon = { Icon(painterResource(R.drawable.ic_wallpaper), contentDescription = null) },
                title = { Text("Set wallpaper") },
                text = {
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Screens.entries.forEach { target ->
                            // One-line list items, each in its own large-shape container.
                            androidx.compose.material3.ListItem(
                                leadingContent = {
                                    Icon(painterResource(target.icon), contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                                },
                                colors = androidx.compose.material3.ListItemDefaults.colors(
                                    containerColor = MaterialTheme.colorScheme.surfaceContainerHighest,
                                ),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(ShapeLarge))
                                    .clickable(role = androidx.compose.ui.semantics.Role.Button) {
                                        chooseScreens = false
                                        setAsWallpaper(target)
                                    },
                            ) { Text(target.label) }
                        }
                    }
                },
                confirmButton = {},
                dismissButton = { TextButton(onClick = { chooseScreens = false }) { Text("Cancel") } },
            )
        }

        if (showInfo) SceneInfoSheet(onDismiss = { showInfo = false })

        if (confirmDelete) {
            val inUse = scene == Scenes.chosenScene(activity) || scene == Scenes.chosenScene(activity, lock = true)
            AlertDialog(
                onDismissRequest = { confirmDelete = false },
                icon = { Icon(painterResource(if (inUse) R.drawable.ic_wallpaper else R.drawable.ic_delete), contentDescription = null) },
                title = { Text(if (inUse) "This scene is your wallpaper" else "Delete this scene?") },
                text = {
                    Text(
                        if (inUse) "Set another wallpaper first, then delete this scene."
                        else "The scene and its copy of the photo are removed from the app. The photo in your gallery stays.",
                    )
                },
                confirmButton = {
                    if (inUse) TextButton(onClick = { confirmDelete = false }) { Text("OK") }
                    else TextButton(onClick = { Scenes.delete(activity, scene); onClose() }) { Text("Delete") }
                },
                dismissButton = { if (!inUse) TextButton(onClick = { confirmDelete = false }) { Text("Cancel") } },
            )
        }
    }

    /** What the Info sheet shows; read off the main thread. */
    private data class SceneInfo(
        val created: Long?,
        val changed: Long,
        val photo: String?,
        val splats: Long,
        val usedOn: String,
        val files: List<AppStorage.SceneFile>,
    )

    private fun readInfo(): SceneInfo {
        val photo = Scenes.photoOf(activity, scene)?.let { f ->
            val o = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
            android.graphics.BitmapFactory.decodeFile(f.path, o)
            val space = if (o.outColorSpace == android.graphics.ColorSpace.get(android.graphics.ColorSpace.Named.DISPLAY_P3)) "Display P3" else "sRGB"
            "${o.outWidth} × ${o.outHeight} px, $space"
        }
        val home = Scenes.chosenScene(activity) == scene
        val lock = Scenes.chosenScene(activity, lock = true) == scene
        return SceneInfo(
            created = AppStorage.createdAt(scene),
            changed = scene.lastModified(),
            photo = photo,
            splats = AppStorage.splatCount(scene),
            usedOn = when {
                home && lock -> "Home and lock screens"
                home -> "Home screen"
                lock -> "Lock screen"
                else -> "Not in use"
            },
            files = AppStorage.sceneFiles(activity, scene),
        )
    }

    /** Editor > More options > Info: when the scene was made, what it is, and its files. */
    @OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class, ExperimentalMaterial3ExpressiveApi::class)
    @Composable
    private fun SceneInfoSheet(onDismiss: () -> Unit) {
        val info by androidx.compose.runtime.produceState<SceneInfo?>(null) {
            value = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) { readInfo() }
        }
        val dates = remember { java.text.DateFormat.getDateTimeInstance(java.text.DateFormat.MEDIUM, java.text.DateFormat.SHORT) }
        androidx.compose.material3.ModalBottomSheet(onDismissRequest = onDismiss) {
            Column(
                Modifier.fillMaxWidth().verticalScroll(androidx.compose.foundation.rememberScrollState())
                    .padding(start = 24.dp, end = 24.dp, bottom = 32.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Text("Scene info", style = MaterialTheme.typography.titleLargeEmphasized)
                val i = info
                if (i == null) {
                    LoadingIndicator(Modifier.size(48.dp).align(Alignment.CenterHorizontally))
                    return@Column
                }
                @Composable
                fun Fact(label: String, value: String) {
                    Row {
                        Text(label, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.width(120.dp))
                        Text(value, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f))
                    }
                }
                val s = settings
                i.created?.let { Fact("Created", dates.format(java.util.Date(it))) }
                Fact("Last changed", dates.format(java.util.Date(i.changed)))
                Fact("Wallpaper", i.usedOn)
                i.photo?.let { Fact("Photo", it) }
                Fact("Scene", "%,d splats".format(i.splats) + if (s.fitW > 0) ", fitted for ${s.fitW} × ${s.fitH}" else "")
                Fact("Depth", "${(s.intensity * 100).toInt()}%" + (s.autoIntensity?.let { " (best for this photo: ${(it * 100).toInt()}%)" } ?: ""))
                Fact("Motion", "Full movement at ${Math.toDegrees(s.fullTilt.toDouble()).toInt()}° of tilt")
                Fact("Focus", s.focus?.let { "%.1f m".format(it) } ?: "Where the model suggests")
                Fact("View", if (s.view.isCentre) "Straight on" else "Reframed")

                Spacer(Modifier.height(4.dp))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("Files", style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
                    Text(AppStorage.format(i.files.sumOf { it.file.length() }), style = MaterialTheme.typography.titleMedium)
                }
                i.files.forEach { f ->
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Column(Modifier.weight(1f)) {
                            Text(f.role, style = MaterialTheme.typography.bodyMedium)
                            Text(f.file.name, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        Spacer(Modifier.width(12.dp))
                        Text(AppStorage.format(f.file.length()), style = MaterialTheme.typography.bodyMedium)
                    }
                }
            }
        }
    }

    private fun tiltBriefly(x: Float, y: Float) {
        player.setManualTilt(x, y)
        activity.window.decorView.postDelayed({ player.setManualTilt(0f, 0f) }, 1200)
    }

    @OptIn(ExperimentalMaterial3ExpressiveApi::class)
    @Composable
    private fun ToolButton(label: String, icon: Int, selected: Boolean, enabled: Boolean, onClick: () -> Unit) {
        // Icon only: the open panel's title names the tool, and a label would squeeze "Set wallpaper".
        Tooltipped(label, above = true) {
            ToggleButton(
                checked = selected,
                onCheckedChange = { onClick() },
                enabled = enabled,
                contentPadding = androidx.compose.foundation.layout.PaddingValues(horizontal = 12.dp),
            ) {
                Icon(painterResource(icon), contentDescription = label, modifier = Modifier.size(24.dp))
            }
        }
    }

    @OptIn(ExperimentalMaterial3ExpressiveApi::class)
    @Composable
    private fun FocusPanel() {
        Text("Focus", style = MaterialTheme.typography.titleMediumEmphasized)
        Text(
            "Tap the photo to choose what stays still as you tilt. Nearer and farther things move around it.",
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FilledTonalButton(onClick = ::focusOnSubject, enabled = !focusing) {
                Icon(painterResource(R.drawable.ic_subject), contentDescription = null, modifier = Modifier.size(androidx.compose.material3.ButtonDefaults.IconSize))
                Spacer(Modifier.width(androidx.compose.material3.ButtonDefaults.IconSpacing))
                Text("Subject")
            }
            TextButton(onClick = { afterFocusOrFrame(settings.copy(focus = null)) }, enabled = !focusing) { Text("Reset") }
            if (focusing) LoadingIndicator(Modifier.size(32.dp))
        }
        Text(
            settings.focus?.let { "Focused at %.1f m".format(it) } ?: "Focused where the model suggests",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
        )
    }

    /** Motion: how far to tilt the phone for the scene's full movement (UX_DESIGN_SPEC.md §6.4). */
    @OptIn(ExperimentalMaterial3ExpressiveApi::class)
    @Composable
    private fun MotionPanel() {
        val haptics = LocalHapticFeedback.current
        // The slider runs from "more tilt" to "less tilt": reversed full-tilt angle, so right = livelier.
        val range = Scenes.FULL_TILT_RANGE
        val position = (range.endInclusive - settings.fullTilt) / (range.endInclusive - range.start)
        Text("Motion", style = MaterialTheme.typography.titleMediumEmphasized, modifier = Modifier.faded())
        Text(
            "How much you tilt the phone to see the scene's full movement. Try it by tilting now.",
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.faded(),
        )
        // Stateful slider (Material 3 1.5); follows the settings when they change elsewhere (Reset).
        val state = remember { androidx.compose.material3.SliderState(position, steps = 7) }
        LaunchedEffect(position) { if (abs(state.value - position) > 1e-4f) state.value = position }
        Slider(
            state = state,
            interactionSource = adjustingSource(),
            onValueChange = { p ->
                val tilt = range.endInclusive - p * (range.endInclusive - range.start)
                if (abs(tilt - settings.fullTilt) > 0.02f) haptics.performHapticFeedback(HapticFeedbackType.SegmentTick)
                update(settings.copy(fullTilt = tilt))
            },
            modifier = Modifier.semantics {
                contentDescription = "Tilt needed for full motion: ${Math.toDegrees(settings.fullTilt.toDouble()).toInt()} degrees"
            },
        )
        Row(Modifier.faded()) {
            Text("More tilt", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.weight(1f))
            Text("Less tilt", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        // Always laid out (disabled at the default), so the panel keeps its height while dragging.
        TextButton(
            onClick = { update(settings.copy(fullTilt = Scenes.DEFAULT_FULL_TILT)) },
            enabled = abs(settings.fullTilt - Scenes.DEFAULT_FULL_TILT) > 0.01f,
            modifier = Modifier.faded(),
        ) { Text("Reset") }
    }

    @OptIn(ExperimentalMaterial3ExpressiveApi::class)
    @Composable
    private fun DepthPanel() {
        val haptics = LocalHapticFeedback.current
        val value = settings.intensity
        Row(Modifier.faded(), verticalAlignment = Alignment.CenterVertically) {
            Text("Depth", style = MaterialTheme.typography.titleMediumEmphasized, modifier = Modifier.weight(1f))
            Text("${(value * 100).toInt()}%", style = MaterialTheme.typography.titleLargeEmphasized, color = MaterialTheme.colorScheme.primary)
        }
        val state = remember { androidx.compose.material3.SliderState(value, 14, Scenes.INTENSITY_RANGE) }
        LaunchedEffect(value) { if (abs(state.value - value) > 1e-4f) state.value = value }  // Auto, Reset
        Slider(
            state = state,
            interactionSource = adjustingSource(),
            onValueChange = { v ->
                if (abs(v - settings.intensity) > 0.01f) haptics.performHapticFeedback(HapticFeedbackType.SegmentTick)
                update(settings.copy(intensity = v))
            },
        )
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier.faded().semantics { liveRegion = LiveRegionMode.Polite },
        ) {
            Icon(
                painterResource(R.drawable.ic_auto), contentDescription = null,
                tint = MaterialTheme.colorScheme.tertiary, modifier = Modifier.size(18.dp),
            )
            Spacer(Modifier.width(8.dp))
            val auto = settings.autoIntensity
            Text(
                when {
                    measuring || auto == null -> "Finding the best depth for this photo..."
                    else -> "Best for this photo: ${(auto * 100).toInt()}%"
                },
                style = MaterialTheme.typography.bodyMedium,
                modifier = Modifier.weight(1f),
            )
            // Always laid out (disabled at the suggested value or while measuring), so the
            // panel keeps its height while dragging.
            TextButton(
                onClick = { auto?.let { update(settings.copy(intensity = it)) } },
                enabled = !measuring && auto != null && abs(auto - value) > 0.01f,
            ) { Text("Use it") }
        }
    }

    @OptIn(ExperimentalMaterial3ExpressiveApi::class)
    @Composable
    private fun ReframePanel() {
        val v = settings.view
        val table = reachFor(settings)
        Text("Reframe", style = MaterialTheme.typography.titleMediumEmphasized)
        Row(horizontalArrangement = Arrangement.spacedBy(16.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(96.dp), contentAlignment = Alignment.Center) {
                ReframeRange(table, v, Modifier.fillMaxSize().alpha(if (wideReady) 1f else 0.25f))
                if (!wideReady) CircularProgressIndicator(Modifier.size(32.dp))
            }
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(
                    "Drag the scene to see it from another angle. Pinch to move closer or step back.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Text(
                    if (wideReady) "The shape is how far this photo can turn: deep scenes turn less."
                    else "Painting the scene beyond the photo's edges…",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
        fun side(a: Float, neg: String, pos: String) = if (abs(a) < 0.5f) null else "%.0f° %s".format(abs(a), if (a < 0) neg else pos)
        val parts = listOfNotNull(
            side(v.yaw, "left", "right"), side(v.pitch, "down", "up"),
            if (abs(v.dolly) < 0.02f) null else "%.0f%% %s".format(abs(v.dolly) * 100, if (v.dolly < 0) "back" else "closer"),
        )
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                if (parts.isEmpty()) "Straight on, as photographed" else parts.joinToString(", "),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.weight(1f),
            )
            TextButton(onClick = { update(settings.copy(view = Reframe.View())) }, enabled = !v.isCentre) { Text("Reset") }
        }
    }

    /**
     * Where the view is within this photo's range: the turn the photo allows each way
     * (filled), the 10 degree maximum (ring), and the view now (dot). The dot moves the
     * way the finger does: a drag to the right turns the scene to the right.
     */
    @Composable
    private fun ReframeRange(table: FloatArray, view: Reframe.View, modifier: Modifier) {
        val colors = MaterialTheme.colorScheme
        val most = table.max()
        Canvas(modifier.semantics {
            contentDescription = "This photo can turn up to %.0f degrees".format(most)
        }) {
            val c = center
            val r = size.minDimension / 2f - 6.dp.toPx()
            fun at(yaw: Float, pitch: Float) = androidx.compose.ui.geometry.Offset(
                c.x - yaw / Reframe.MAX_ANGLE * r, c.y + pitch / Reframe.MAX_ANGLE * r,
            )
            drawCircle(colors.outlineVariant, radius = r, center = c, style = Stroke(width = 1.dp.toPx()))
            val shape = androidx.compose.ui.graphics.Path()
            table.forEachIndexed { k, reach ->
                val a = 2.0 * Math.PI * k / table.size
                val p = at((reach * kotlin.math.cos(a)).toFloat(), (reach * kotlin.math.sin(a)).toFloat())
                if (k == 0) shape.moveTo(p.x, p.y) else shape.lineTo(p.x, p.y)
            }
            shape.close()
            drawPath(shape, colors.secondaryContainer)
            drawPath(shape, colors.secondary, style = Stroke(width = 1.5.dp.toPx()))
            drawCircle(colors.onSecondaryContainer.copy(alpha = 0.4f), radius = 2.dp.toPx(), center = c)
            val dot = at(view.yaw, view.pitch)
            drawCircle(colors.surface, radius = 7.dp.toPx(), center = dot)
            drawCircle(colors.primary, radius = 5.dp.toPx(), center = dot)
        }
    }

    @Composable
    private fun FramePanel() {
        val (sx, sy) = player.frameSlackNow()
        Text("Frame", style = MaterialTheme.typography.titleMediumEmphasized)
        Text(
            if (sx > 0.5f || sy > 0.5f) "Drag the photo to choose what the screen shows, clear of the clock or your apps."
            else "This photo fills the screen exactly, so there's nothing to move.",
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        // Which screen to compose for: the lock screen (its clock is large when there are no
        // notifications) or the home screen.
        val views = listOf(FrameView.LOCK to "Lock", FrameView.LOCK_LARGE to "Big clock", FrameView.HOME to "Home")
        androidx.compose.material3.SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
            views.forEachIndexed { i, (view, label) ->
                SegmentedButton(
                    selected = frameView == view,
                    onClick = {
                        frameView = view
                        Scenes.setFrameView(activity, scene, view.name)
                    },
                    shape = androidx.compose.material3.SegmentedButtonDefaults.itemShape(i, views.size),
                    label = { Text(label, textAlign = androidx.compose.ui.text.style.TextAlign.Center) },
                )
            }
        }
        TextButton(
            onClick = { afterFocusOrFrame(settings.copy(frameX = 0f, frameY = 0f)) },
            enabled = settings.frameX != 0f || settings.frameY != 0f,
        ) { Text("Centre") }
    }

    /**
     * The lock screen's large clock (shown when there are no notifications), measured on the
     * Pixel 9's keyguard (1080 x 2424 px, 2026-11-14): the hours and minutes as two rows of
     * digits in fixed-width cells (ink y 721-1116 and 1137-1532, cells centred at x 435 and
     * 690, a digit 395 px tall), and the date centred below them (the date-and-weather row,
     * y 1496-1622). Drawn on a canvas so the digits' ink, not the font's line box, lands on
     * the measured rows.
     */
    @Composable
    private fun LargeLockClock(color: Color) {
        val context = LocalContext.current
        val now by produceState(System.currentTimeMillis()) {
            while (true) {
                value = System.currentTimeMillis()
                delay(60_000 - value % 60_000)
            }
        }
        val is24 = android.text.format.DateFormat.is24HourFormat(context)
        val locale = androidx.compose.ui.platform.LocalConfiguration.current.locales[0]
        val hours = java.text.SimpleDateFormat(if (is24) "HH" else "hh", locale).format(java.util.Date(now))
        val minutes = java.text.SimpleDateFormat("mm", locale).format(java.util.Date(now))
        val date = java.text.SimpleDateFormat(
            android.text.format.DateFormat.getBestDateTimePattern(locale, "MMMdEEE"), locale,
        ).format(java.util.Date(now))
        val resources = androidx.compose.ui.platform.LocalResources.current
        val paint = remember(resources) {
            android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
                typeface = resources.getFont(R.font.google_sans_flex)
                // Lighter than the small clock's 500 (it read as bold at this size), and the
                // display optical size: its digit shapes match the measured ones best (a "1"
                // 0.34 as wide as tall, against 0.31 at the default size).
                fontVariationSettings = "'opsz' 144, 'wght' 400, 'wdth' 100, 'ROND' 100"
                textAlign = android.graphics.Paint.Align.CENTER
            }
        }
        androidx.compose.foundation.Canvas(Modifier.fillMaxSize()) {
            val sw = size.width
            val sh = size.height
            paint.color = color.toArgb()
            // Digits: scaled so a "0" (with its round overshoot, as measured) is the row's height.
            val ink = android.graphics.Rect()
            paint.textSize = 100f
            paint.getTextBounds("0", 0, 1, ink)
            paint.textSize = 100f * BIG_CLOCK_DIGIT * sw / ink.height()
            paint.getTextBounds("0", 0, 1, ink)
            drawIntoCanvas { canvas ->
                for ((top, digits) in listOf(BIG_CLOCK_HOURS_TOP to hours, BIG_CLOCK_MINUTES_TOP to minutes)) {
                    val baseline = top * sh - ink.top
                    // Each digit centred on its measured cell, natural width; two wide digits
                    // (this font's "0" is wider than Pixel's clock face) are pushed apart to
                    // keep the measured gap instead of touching.
                    val pair = digits.take(2).map { it.toString() }
                    val boxes = pair.map { d -> android.graphics.Rect().also { paint.getTextBounds(d, 0, 1, it) } }
                    val centres = FloatArray(pair.size) { BIG_CLOCK_CELLS[it] * sw }
                    if (pair.size == 2) {
                        val gap = (centres[1] - boxes[1].width() / 2f) - (centres[0] + boxes[0].width() / 2f)
                        val short = BIG_CLOCK_MIN_GAP * sw - gap
                        if (short > 0f) { centres[0] -= short / 2f; centres[1] += short / 2f }
                    }
                    pair.forEachIndexed { k, d ->
                        // Align.CENTER centres the advance; shift so the ink is centred instead.
                        val inkCentre = (boxes[k].left + boxes[k].right) / 2f - paint.measureText(d) / 2f
                        canvas.nativeCanvas.drawText(d, centres[k] - inkCentre, baseline, paint)
                    }
                }
                // The date, centred on the measured date-and-weather row.
                paint.textSize = BIG_CLOCK_DATE_SIZE * sw
                val metrics = paint.fontMetrics
                val baseline = BIG_CLOCK_DATE_CENTRE * sh - (metrics.ascent + metrics.descent) / 2f
                canvas.nativeCanvas.drawText(date, 0.5f * sw, baseline, paint)
            }
        }
    }

    /**
     * A sketch of the home screen (Pixel Launcher's layout): the At a Glance line at the top,
     * a row of apps and the dock near the bottom, and the search bar. Neutral shapes only.
     */
    @Composable
    private fun HomeScreenOverlay() {
        val font = clockFont()
        androidx.compose.foundation.layout.BoxWithConstraints(Modifier.fillMaxSize()) {
            val w = maxWidth
            val h = maxHeight
            val d = LocalDensity.current
            val locale = androidx.compose.ui.platform.LocalConfiguration.current.locales[0]
            val date = java.text.SimpleDateFormat(
                android.text.format.DateFormat.getBestDateTimePattern(locale, "EEEEMMMd"), locale,
            ).format(java.util.Date())
            Text(
                date, color = Color.White, fontFamily = font, maxLines = 1,
                fontSize = with(d) { (w * 0.055f).toSp() },
                modifier = Modifier.offset(x = w * 0.075f, y = h * 0.095f),
            )
            val icon = w * 0.15f
            val shade = Color.White.copy(alpha = 0.55f)
            // Two rows of apps (the dock below), centred in four and five columns.
            listOf(0.745f to 4, 0.835f to 5).forEach { (y, columns) ->
                val cell = w * 0.86f / columns
                repeat(columns) { i ->
                    Box(
                        Modifier
                            .offset(x = w * 0.07f + cell * i + (cell - icon) / 2, y = h * y)
                            .size(icon)
                            .background(shade, androidx.compose.foundation.shape.CircleShape),
                    )
                }
            }
            Box(
                Modifier
                    .offset(x = w * 0.07f, y = h * 0.915f)
                    .size(w * 0.86f, w * 0.13f)
                    .background(shade, RoundedCornerShape(50)),
            )
        }
    }

    /** The lock-screen clock's face: Google Sans Flex, weight 500, full roundness. */
    @OptIn(androidx.compose.ui.text.ExperimentalTextApi::class)
    @Composable
    private fun clockFont() = remember {
        androidx.compose.ui.text.font.FontFamily(
            androidx.compose.ui.text.font.Font(
                R.font.google_sans_flex,
                weight = androidx.compose.ui.text.font.FontWeight(500),
                variationSettings = androidx.compose.ui.text.font.FontVariation.Settings(
                    androidx.compose.ui.text.font.FontVariation.weight(500),
                    androidx.compose.ui.text.font.FontVariation.width(100f),
                    androidx.compose.ui.text.font.FontVariation.Setting("ROND", 100f),
                ),
            ),
        )
    }

    /**
     * Pixel's lock-screen clock as it is drawn (Android 16, "Default" face, with lock-screen
     * notifications on): the time on one line at the top left, the date beside it. Geometry
     * from the Pixel 9's keyguard layout (1080 x 2424 px: time box x 82-553, y 235-534; date
     * from x 587, y 312), as fractions of the screen; the face is Google Sans Flex at weight
     * 500 and full roundness, tinted from the wallpaper (tone 75). The current time, in the
     * phone's 12/24-hour format, updating each minute.
     */
    @OptIn(androidx.compose.ui.text.ExperimentalTextApi::class)
    @Composable
    private fun LockClock(color: Color) {
        val context = LocalContext.current
        val now by produceState(System.currentTimeMillis()) {
            while (true) {
                value = System.currentTimeMillis()
                delay(60_000 - value % 60_000)
            }
        }
        val is24 = android.text.format.DateFormat.is24HourFormat(context)
        val locale = androidx.compose.ui.platform.LocalConfiguration.current.locales[0]
        val time = java.text.SimpleDateFormat(if (is24) "HH:mm" else "h:mm", locale).format(java.util.Date(now))
        val date = java.text.SimpleDateFormat(
            android.text.format.DateFormat.getBestDateTimePattern(locale, "MMMdEEE"), locale,
        ).format(java.util.Date(now))
        val clockFont = clockFont()
        androidx.compose.foundation.layout.BoxWithConstraints(Modifier.fillMaxSize()) {
            val w = maxWidth
            val h = maxHeight
            // The date follows the time, 30 px after it (it moves with the time's width:
            // x 680 after "20:40", measured 2026-11-07), its top at y 312.
            Row(Modifier.offset(x = w * (82f / 1080f), y = h * (259f / 2424f))) {
                Text(
                    time,
                    color = color,
                    fontFamily = clockFont,
                    // Sized so "hh:mm" spans the real box's 471 px; centred on its middle (y 384).
                    fontSize = with(LocalDensity.current) { (w * 0.193f).toSp() },
                    lineHeight = with(LocalDensity.current) { (w * 0.231f).toSp() },
                    maxLines = 1,
                    softWrap = false,
                )
                Spacer(Modifier.width(w * (30f / 1080f)))
                Text(
                    date,
                    color = color,
                    fontFamily = clockFont,
                    fontSize = with(LocalDensity.current) { (w * 0.0405f).toSp() },
                    maxLines = 1,
                    modifier = Modifier.padding(top = h * ((312f - 259f) / 2424f)),
                )
            }
        }
    }

}

/** The scene's photo, about `longest` px on its long side, upright (EXIF orientation applied). */
fun loadPhoto(context: Context, scene: File, longest: Int = 512): Bitmap? {
    val photo = Scenes.photoOf(context, scene) ?: return null
    return runCatching {
        ImageDecoder.decodeBitmap(ImageDecoder.createSource(photo)) { decoder, info, _ ->
            decoder.setTargetSampleSize(maxOf(1, maxOf(info.size.width, info.size.height) / longest))
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
        }
    }.getOrNull()
}

// The lock screen's large clock on the Pixel 9 (fractions of the 1080 x 2424 screen; LargeLockClock).
private const val BIG_CLOCK_HOURS_TOP = 721f / 2424f
private const val BIG_CLOCK_MINUTES_TOP = 1137f / 2424f
private const val BIG_CLOCK_DIGIT = 395f / 1080f  // a digit's ink height, of the width
private const val BIG_CLOCK_MIN_GAP = 12f / 1080f  // the measured ink gap between a row's two digits
private val BIG_CLOCK_CELLS = floatArrayOf(435.5f / 1080f, 690.5f / 1080f)  // digit cell centres
private const val BIG_CLOCK_DATE_CENTRE = 1559f / 2424f
private const val BIG_CLOCK_DATE_SIZE = 0.0405f  // of the width, as the small clock's date
