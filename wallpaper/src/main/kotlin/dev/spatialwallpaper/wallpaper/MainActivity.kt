package dev.spatialwallpaper.wallpaper

import android.Manifest
import android.app.WallpaperManager
import android.content.BroadcastReceiver
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.offset
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.foundation.selection.toggleable
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.CustomAccessibilityAction
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.customActions
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.semantics
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearWavyProgressIndicator
import androidx.compose.material3.LoadingIndicator
import androidx.compose.material3.MaterialExpressiveTheme
import androidx.compose.material3.MaterialShapes
import androidx.compose.material3.MotionScheme
import androidx.compose.material3.toShape
import androidx.compose.ui.draw.clip
import androidx.compose.ui.res.colorResource
import androidx.compose.ui.res.painterResource
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExtendedFloatingActionButton
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.LargeTopAppBar
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import java.io.File
import java.text.DateFormat
import java.util.Date
import kotlin.concurrent.thread
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * The app (PLAN.md §6, first Compose version): model status, a library of generated
 * scenes, "New scene" through the system photo picker with generation in
 * [SceneGenerationService], and "Set" through the system live-wallpaper preview, where
 * the user picks home / lock / both. The wallpaper only changes if they confirm there
 * (see [Scenes.setPending]).
 */
class MainActivity : ComponentActivity() {
    private var scenes by mutableStateOf<List<File>>(emptyList())
    private var current by mutableStateOf<File?>(null)
    private var currentLock by mutableStateOf<File?>(null)
    private var missing by mutableStateOf<List<String>>(emptyList())
    private var progress by mutableStateOf<String?>(null)  // non-null while generating or refitting
    private var busyTitle by mutableStateOf("Creating scene")
    private var lastMessage by mutableStateOf<String?>(null)
    private var installing by mutableStateOf<Pair<String, Float>?>(null)  // model copy status
    private var options by mutableStateOf(Scenes.Options())
    private var onboarded by mutableStateOf(true)
    private var framing by mutableStateOf<FrameSpec?>(null)  // the Frame editor, when open

    private val receiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) {
            val text = intent.getStringExtra(SceneGenerationService.EXTRA_TEXT)
            val done = intent.getStringExtra(SceneGenerationService.EXTRA_SCENE) != null ||
                intent.getBooleanExtra(SceneGenerationService.EXTRA_FAILED, false)
            if (done) {
                progress = null
                lastMessage = text
                refresh()
            } else {
                busyTitle = "Creating scene"
                progress = text
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        if (checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 0)
        }
        options = Scenes.options(this)
        onboarded = Scenes.isOnboarded(this)
        handleShare(intent)
        setContent {
            SpatialTheme {
                if (!onboarded) {
                    Welcome(
                        missing = missing,
                        installing = installing,
                        lastMessage = lastMessage,
                        onInstall = ::installModel,
                        onDone = { Scenes.setOnboarded(this); onboarded = true },
                    )
                    return@SpatialTheme
                }
                App(
                    scenes = scenes,
                    current = current,
                    currentLock = currentLock,
                    missing = missing,
                    progress = progress,
                    busyTitle = busyTitle,
                    lastMessage = lastMessage,
                    installing = installing,
                    onPicked = ::startGeneration,
                    onSet = ::applyScene,
                    onDelete = { Scenes.delete(this, it); refresh() },
                    onInstall = ::installModel,
                    intensityOf = { scene ->
                        if (Scenes.fullOf(this, scene) == null) null else Scenes.settings(this, scene).intensity
                    },
                    onDepth = ::adjustDepth,
                    autoDepthOf = { scene ->
                        val bounds = windowManager.maximumWindowMetrics.bounds
                        Scenes.autoDepth(this, scene, minOf(bounds.width(), bounds.height()), maxOf(bounds.width(), bounds.height()))
                    },
                    onFocus = { scene, point -> adjustFocus(scene, point) },
                    onSubjectFocus = { adjustFocus(it, null, subject = true) },
                    onPreview = { startActivity(ScenePreviewActivity.intent(this, it)) },
                    framing = framing,
                    onFrame = ::openFrame,
                    onFrameApply = { scene, x, y -> framing = null; applyFrame(scene, x, y) },
                    onFrameDismiss = { framing = null },
                    onCancel = { SceneGenerationService.cancel(this) },
                    options = options,
                    onOptions = { Scenes.setOptions(this, it); options = it },
                )
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleShare(intent)
    }

    /** "Spatial Wallpaper" in the share sheet (e.g. from Google Photos): generate from the shared photo. */
    private fun handleShare(intent: Intent?) {
        if (intent?.action != Intent.ACTION_SEND) return
        val uri = intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java) ?: return
        intent.action = null  // handle once, not again on recreation
        when {
            Scenes.missingStages(this).isNotEmpty() -> lastMessage = "Install the model first, then share the photo again."
            progress != null -> lastMessage = "A scene is already being created; share the photo again when it's done."
            else -> startGeneration(uri)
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
        scenes = Scenes.library(this)
        current = Scenes.chosenScene(this)
        currentLock = Scenes.chosenScene(this, lock = true)
        missing = Scenes.missingStages(this)
    }

    private fun startGeneration(uri: Uri) {
        progress = "Copying photo"
        lastMessage = null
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
            runOnUiThread {
                if (!copied) {
                    progress = null
                    lastMessage = "Could not read the photo"
                    return@runOnUiThread
                }
                progress = "Starting"
                // The wallpaper is portrait: fit the scene to the screen's portrait size.
                val bounds = windowManager.maximumWindowMetrics.bounds
                SceneGenerationService.start(
                    this, photo,
                    minOf(bounds.width(), bounds.height()), maxOf(bounds.width(), bounds.height()),
                )
            }
        }
    }

    private fun installModel(tree: Uri) {
        installing = "Checking the bundle" to 0f
        lastMessage = null
        thread {
            val message = try {
                ModelInstaller.install(this, tree) { text, fraction -> runOnUiThread { installing = text to fraction } }
                "Model installed. The first scene compiles the GPU programs, so it takes a few minutes longer."
            } catch (e: Exception) {
                "Model not installed: ${e.message}"
            }
            runOnUiThread {
                installing = null
                lastMessage = message
                refresh()
            }
        }
    }

    private fun adjustDepth(scene: File, intensity: Float) {
        busyTitle = "Adjusting depth"
        progress = "Fitting the scene to the new motion range"
        lastMessage = null
        val bounds = windowManager.maximumWindowMetrics.bounds
        thread {
            val message = runCatching {
                val settings = Scenes.settings(this, scene).copy(intensity = intensity)
                Scenes.refit(this, scene, settings, minOf(bounds.width(), bounds.height()), maxOf(bounds.width(), bounds.height()))
            }.fold(
                { "Depth set to ${(intensity * 100).toInt()}%." + if (scene == current) " The wallpaper updates the next time it is shown." else "" },
                { "Could not adjust the depth: ${it.message}" },
            )
            runOnUiThread {
                progress = null
                lastMessage = message
                refresh()
            }
        }
    }

    /**
     * New focus or framing: if the scene's Depth is still the automatic one, measure it
     * again for them and use the new value (on this background thread, about 3 s).
     */
    private fun followAuto(scene: File, settings: Scenes.Settings): Scenes.Settings {
        val old = Scenes.settings(this, scene)
        if (!Scenes.followsAuto(old)) return settings
        val full = Scenes.fullOf(this, scene) ?: return settings
        val bounds = windowManager.maximumWindowMetrics.bounds
        return Scenes.withAutoDepth(full, settings, minOf(bounds.width(), bounds.height()), maxOf(bounds.width(), bounds.height()), apply = true)
    }

    /** Opens the Frame editor: the window the screen shows, and how far it can move. */
    private fun openFrame(scene: File) {
        val bounds = windowManager.maximumWindowMetrics.bounds
        val screenW = minOf(bounds.width(), bounds.height())
        val screenH = maxOf(bounds.width(), bounds.height())
        thread {
            val spec = runCatching {
                val full = Scenes.fullOf(this, scene) ?: error("no unpruned copy")
                val settings = Scenes.settings(this, scene)
                val raw = readSceneGeometry(full)
                val geometry = settings.focus?.let { raw.copy(focus = it) } ?: raw
                val edges = edgeDepths(full, raw)
                val camera = TiltCamera(intensity = settings.intensity)
                val eyeX = camera.maxEyeXFraction * geometry.maxLateral
                val eyeY = camera.maxEyeYFraction * geometry.maxLateral
                val dolly = camera.maxDollyFraction * geometry.maxMedial
                val (slackX, slackY) = frameSlack(geometry, edges, screenW, screenH, eyeX, eyeY, dolly)
                val zoom = overscanZoom(geometry, edges, screenW, screenH, eyeX, eyeY, dolly)
                val cover = maxOf(screenW / geometry.width.toFloat(), screenH / geometry.height.toFloat())
                FrameSpec(
                    scene = scene,
                    sourceW = geometry.width.toFloat(),
                    sourceH = geometry.height.toFloat(),
                    windowW = screenW / (cover * zoom),
                    windowH = screenH / (cover * zoom),
                    slackX = slackX,
                    slackY = slackY,
                    offsetX = settings.frameX.coerceIn(-slackX, slackX),
                    offsetY = settings.frameY.coerceIn(-slackY, slackY),
                )
            }
            runOnUiThread {
                spec.onSuccess { framing = it }.onFailure { lastMessage = "Could not open the framing: ${it.message}" }
            }
        }
    }

    private fun applyFrame(scene: File, x: Float, y: Float) {
        busyTitle = "Framing"
        progress = "Fitting the scene to the new framing"
        lastMessage = null
        val bounds = windowManager.maximumWindowMetrics.bounds
        thread {
            val message = runCatching {
                val settings = followAuto(scene, Scenes.settings(this, scene).copy(frameX = x, frameY = y))
                Scenes.refit(this, scene, settings, minOf(bounds.width(), bounds.height()), maxOf(bounds.width(), bounds.height()))
            }.fold(
                { "Framing saved." + if (scene == current || scene == currentLock) " The wallpaper updates the next time it is shown." else "" },
                { "Could not change the framing: ${it.message}" },
            )
            runOnUiThread {
                progress = null
                lastMessage = message
                refresh()
            }
        }
    }

    /** Focus on what is at (u, v) of the photo; null = on the subject (ML Kit), else SHARP's default. */
    private fun adjustFocus(scene: File, point: Pair<Float, Float>?, subject: Boolean = false) {
        busyTitle = "Setting focus"
        progress = "Fitting the scene around the new focus"
        lastMessage = null
        val bounds = windowManager.maximumWindowMetrics.bounds
        thread {
            val message = runCatching {
                val full = Scenes.fullOf(this, scene) ?: error("no unpruned copy")
                val focus = when {
                    point != null -> depthAt(full, readSceneGeometry(full), point.first, point.second)
                        ?: error("nothing to focus on there")
                    subject -> Scenes.photoOf(this, scene)?.let { SubjectFocus.focusOf(this, it, full) }
                        ?: error("no clear subject found in this photo")
                    else -> null
                }
                val settings = followAuto(scene, Scenes.settings(this, scene).copy(focus = focus))
                Scenes.refit(this, scene, settings, minOf(bounds.width(), bounds.height()), maxOf(bounds.width(), bounds.height()))
                focus
            }.fold(
                { focus ->
                    (if (focus == null) "Focus reset." else "Focus set at %.1f m: that point stays still as you tilt.".format(focus)) +
                        if (scene == current || scene == currentLock) " The wallpaper updates the next time it is shown." else ""
                },
                { "Could not set the focus: ${it.message}" },
            )
            runOnUiThread {
                progress = null
                lastMessage = message
                refresh()
            }
        }
    }

    private fun applyScene(scene: File) {
        Scenes.setPending(this, scene)
        // The system's live-wallpaper preview, with its own home / lock / both choice.
        startActivity(
            Intent(WallpaperManager.ACTION_CHANGE_LIVE_WALLPAPER).putExtra(
                WallpaperManager.EXTRA_LIVE_WALLPAPER_COMPONENT,
                ComponentName(this, SpatialWallpaperService::class.java),
            ),
        )
    }
}

@Composable
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
private fun SpatialTheme(content: @Composable () -> Unit) {
    val context = LocalContext.current
    val colors = if (isSystemInDarkTheme()) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)
    // Material 3 Expressive: dynamic colour with the expressive (springier) motion scheme.
    MaterialExpressiveTheme(colorScheme = colors, motionScheme = MotionScheme.expressive(), content = content)
}

/** First run: what the app does and what to expect, and the model install. */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun Welcome(
    missing: List<String>,
    installing: Pair<String, Float>?,
    lastMessage: String?,
    onInstall: (Uri) -> Unit,
    onDone: () -> Unit,
) {
    val folderPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri: Uri? ->
        uri?.let(onInstall)
    }
    Scaffold { padding ->
        Column(
            Modifier
                .fillMaxSize()
                .padding(padding)
                .verticalScroll(rememberScrollState())
                .padding(24.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            Image(
                painterResource(R.drawable.ic_launcher_foreground),
                contentDescription = null,
                modifier = Modifier
                    .size(96.dp)
                    .clip(MaterialShapes.Cookie9Sided.toShape())
                    .background(colorResource(R.color.ic_launcher_background)),
            )
            Text("Spatial Wallpaper", style = MaterialTheme.typography.displaySmall)
            Text(
                "Turn a photo into a 3D scene that moves gently as you tilt your phone, as your wallpaper.",
                style = MaterialTheme.typography.bodyLarge,
            )
            WelcomePoint("On this phone", "Each scene is generated on the phone in about a minute. Nothing is uploaded.")
            WelcomePoint("Make it yours", "Pick the depth and what stays in focus; preview it before you set it.")
            WelcomePoint("Gentle on battery", "The wallpaper only draws while it moves, and stops when the phone is still.")
            when {
                installing != null -> {
                    Text(installing.first, style = MaterialTheme.typography.bodyMedium)
                    LinearWavyProgressIndicator(progress = { installing.second }, modifier = Modifier.fillMaxWidth())
                }
                missing.isNotEmpty() -> Card(Modifier.fillMaxWidth()) {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text("Install the model", style = MaterialTheme.typography.titleMedium)
                        Text(
                            "The app needs Apple's SHARP model (about 1.3 GB). Copy the model bundle folder to the " +
                                "phone, then pick it here. You can also do this later.",
                            style = MaterialTheme.typography.bodyMedium,
                        )
                        FilledTonalButton(onClick = { folderPicker.launch(null) }) { Text("Install model") }
                    }
                }
                else -> Text("Model installed.", style = MaterialTheme.typography.bodyMedium)
            }
            lastMessage?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
            Text(
                "Research preview. The model is under the Apple Machine Learning Research Model License: " +
                    "research use only.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Button(onClick = onDone, enabled = installing == null, modifier = Modifier.fillMaxWidth()) {
                Text("Get started")
            }
        }
    }
}

@Composable
private fun WelcomePoint(title: String, body: String) {
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(title, style = MaterialTheme.typography.titleMedium)
        Text(body, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun App(
    scenes: List<File>,
    current: File?,
    currentLock: File?,
    missing: List<String>,
    progress: String?,
    busyTitle: String,
    lastMessage: String?,
    installing: Pair<String, Float>?,
    onPicked: (Uri) -> Unit,
    onSet: (File) -> Unit,
    onDelete: (File) -> Unit,
    onInstall: (Uri) -> Unit,
    intensityOf: (File) -> Float?,
    onDepth: (File, Float) -> Unit,
    /** The scene's automatic Depth (may take seconds: call off the main thread). */
    autoDepthOf: (File) -> Float?,
    onFocus: (File, Pair<Float, Float>?) -> Unit,
    onSubjectFocus: (File) -> Unit,
    onPreview: (File) -> Unit,
    framing: FrameSpec?,
    onFrame: (File) -> Unit,
    onFrameApply: (File, Float, Float) -> Unit,
    onFrameDismiss: () -> Unit,
    onCancel: () -> Unit,
    options: Scenes.Options,
    onOptions: (Scenes.Options) -> Unit,
) {
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri: Uri? ->
        uri?.let(onPicked)
    }
    val folderPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri: Uri? ->
        uri?.let(onInstall)
    }
    var toDelete by remember { mutableStateOf<File?>(null) }
    var toAdjust by remember { mutableStateOf<Pair<File, Float>?>(null) }
    var toFocus by remember { mutableStateOf<File?>(null) }
    val scroll = TopAppBarDefaults.exitUntilCollapsedScrollBehavior()
    val busy = progress != null || installing != null
    val canGenerate = missing.isEmpty() && !busy

    Scaffold(
        modifier = Modifier.nestedScroll(scroll.nestedScrollConnection),
        topBar = { LargeTopAppBar(title = { Text("Spatial Wallpaper") }, scrollBehavior = scroll) },
        floatingActionButton = {
            if (canGenerate) {
                ExtendedFloatingActionButton(
                    onClick = { picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
                    icon = { Icon(painterResource(R.drawable.ic_add), contentDescription = null) },
                    text = { Text("New scene") },
                )
            }
        },
    ) { padding ->
        LazyVerticalGrid(
            // Two columns on a phone, more on tablets and unfolded foldables.
            columns = GridCells.Adaptive(minSize = 160.dp),
            contentPadding = PaddingValues(
                start = 16.dp, end = 16.dp,
                top = padding.calculateTopPadding() + 8.dp,
                bottom = padding.calculateBottomPadding() + 96.dp,
            ),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
            modifier = Modifier.fillMaxSize(),
        ) {
            if (installing != null) {
                item(span = { GridItemSpan(2) }) { InstallCard(installing.first, installing.second) }
            } else if (missing.isNotEmpty()) {
                item(span = { GridItemSpan(2) }) { ModelCard(onInstall = { folderPicker.launch(null) }) }
            }
            if (progress != null) {
                item(span = { GridItemSpan(2) }) {
                    ProgressCard(busyTitle, progress, onCancel = if (busyTitle == "Creating scene") onCancel else null)
                }
            } else if (lastMessage != null) {
                item(span = { GridItemSpan(2) }) { InfoCard("Last run", lastMessage) }
            }
            if (scenes.isEmpty()) {
                item(span = { GridItemSpan(2) }) {
                    InfoCard(
                        "No scenes yet",
                        "Tap New scene and pick a photo. It becomes a 3D scene that moves as you tilt the phone; " +
                            "generation runs on the phone and takes about a minute.",
                    )
                }
            }
            items(scenes, key = { it.path to it.lastModified() }) { scene ->
                val intensity = intensityOf(scene)
                SceneCard(
                    scene = scene,
                    isHome = scene == current,
                    isLock = scene == currentLock,
                    busy = busy,
                    intensity = intensity,
                    onSet = { onSet(scene) },
                    onDepth = { intensity?.let { toAdjust = scene to it } },
                    onFocus = { toFocus = scene },
                    onPreview = { onPreview(scene) },
                    onFrame = { onFrame(scene) },
                    onDelete = { toDelete = scene },
                )
            }
            item(span = { GridItemSpan(2) }) { OptionsCard(options, onOptions) }
            item(span = { GridItemSpan(2) }) {
                // A grid item stacks its children like a Box: lay them out in a column.
                Column(Modifier.padding(top = 8.dp)) {
                    Text(
                        "Model: Apple SHARP, under the Apple Machine Learning Research Model License (research use only). " +
                            "Scenes are generated on this phone; nothing is uploaded.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    if (missing.isEmpty() && !busy) {
                        TextButton(onClick = { folderPicker.launch(null) }) { Text("Reinstall model") }
                    }
                }
            }
        }
    }

    framing?.let { spec ->
        FrameDialog(
            spec = spec,
            onDismiss = onFrameDismiss,
            onApply = { x, y -> onFrameApply(spec.scene, x, y) },
        )
    }

    toFocus?.let { scene ->
        FocusDialog(
            scene = scene,
            onDismiss = { toFocus = null },
            onApply = { onFocus(scene, it); toFocus = null },
            onSubject = { onSubjectFocus(scene); toFocus = null },
        )
    }

    toAdjust?.let { (scene, initial) ->
        DepthDialog(
            initial = initial,
            autoDepth = { autoDepthOf(scene) },
            onDismiss = { toAdjust = null },
            onApply = { onDepth(scene, it); toAdjust = null },
        )
    }

    toDelete?.let { scene ->
        AlertDialog(
            onDismissRequest = { toDelete = null },
            title = { Text("Delete this scene?") },
            text = { Text("The scene and its copy of the photo are removed from the app. The photo in your gallery stays.") },
            confirmButton = { TextButton(onClick = { onDelete(scene); toDelete = null }) { Text("Delete") } },
            dismissButton = { TextButton(onClick = { toDelete = null }) { Text("Cancel") } },
        )
    }
}

@Composable
private fun InfoCard(title: String, body: String) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(title, style = MaterialTheme.typography.titleMedium)
            Text(body, style = MaterialTheme.typography.bodyMedium)
        }
    }
}

@Composable
private fun ModelCard(onInstall: () -> Unit) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Install the model", style = MaterialTheme.typography.titleMedium)
            Text(
                "Scenes are generated on this phone with Apple's SHARP model (about 1.3 GB). Copy the model " +
                    "bundle folder to the phone (USB file transfer, Drive or Files), then pick that folder.",
                style = MaterialTheme.typography.bodyMedium,
            )
            Text(
                "Apple Machine Learning Research Model License: research use only.",
                style = MaterialTheme.typography.bodySmall,
            )
            FilledTonalButton(onClick = onInstall) { Text("Install model") }
        }
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun InstallCard(text: String, fraction: Float) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Installing the model", style = MaterialTheme.typography.titleMedium)
            LinearWavyProgressIndicator(progress = { fraction }, modifier = Modifier.fillMaxWidth())
            Text("$text (${(fraction * 100).toInt()}%)", style = MaterialTheme.typography.bodyMedium)
        }
    }
}

/**
 * What the Frame editor needs, in source (photo) pixels: the photo, the window the screen
 * shows of it (at the scene's overscan zoom), how far that window may move from the
 * centre on each axis without showing the photo's edge (frameSlack), and where it is.
 */
data class FrameSpec(
    val scene: File,
    val sourceW: Float,
    val sourceH: Float,
    val windowW: Float,
    val windowH: Float,
    val slackX: Float,
    val slackY: Float,
    val offsetX: Float,
    val offsetY: Float,
)

/**
 * Drag the screen's window over the photo; a mock lock-screen clock shows where the
 * clock will sit, so the subject can stay clear of it.
 */
@Composable
private fun FrameDialog(spec: FrameSpec, onDismiss: () -> Unit, onApply: (Float, Float) -> Unit) {
    val context = LocalContext.current
    val photo by produceState<ImageBitmap?>(null, spec.scene) {
        value = withContext(Dispatchers.IO) { loadThumbnail(context, spec.scene) }
    }
    var offset by remember { mutableStateOf(spec.offsetX to spec.offsetY) }
    val canMove = spec.slackX > 0.5f || spec.slackY > 0.5f
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Frame") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    if (canMove) "Drag the frame to choose what the screen shows. The clock marks where the " +
                        "lock-screen clock sits."
                    else "This photo already fills the screen, with nothing to spare: there is no other framing.",
                    style = MaterialTheme.typography.bodyMedium,
                )
                photo?.let { image ->
                    BoxWithConstraints(
                        Modifier
                            .fillMaxWidth()
                            .aspectRatio(spec.sourceW / spec.sourceH)
                            .clipToBounds(),
                    ) {
                        val scale = constraints.maxWidth / spec.sourceW  // view px per source px
                        val density = LocalDensity.current
                        val winW = spec.windowW * scale
                        val winH = spec.windowH * scale
                        val left = (spec.sourceW / 2 + offset.first - spec.windowW / 2) * scale
                        val top = (spec.sourceH / 2 + offset.second - spec.windowH / 2) * scale
                        Image(image, contentDescription = "Scene photo", modifier = Modifier.fillMaxSize())
                        Canvas(
                            Modifier
                                .fillMaxSize()
                                .semantics {
                                    contentDescription = "Frame over the photo"
                                    val stepX = spec.slackX / 5f
                                    val stepY = spec.slackY / 5f
                                    fun move(dx: Float, dy: Float): Boolean {
                                        offset = (offset.first + dx).coerceIn(-spec.slackX, spec.slackX) to
                                            (offset.second + dy).coerceIn(-spec.slackY, spec.slackY)
                                        return true
                                    }
                                    customActions = buildList {
                                        if (spec.slackX > 0f) {
                                            add(CustomAccessibilityAction("Move frame left") { move(-stepX, 0f) })
                                            add(CustomAccessibilityAction("Move frame right") { move(stepX, 0f) })
                                        }
                                        if (spec.slackY > 0f) {
                                            add(CustomAccessibilityAction("Move frame up") { move(0f, -stepY) })
                                            add(CustomAccessibilityAction("Move frame down") { move(0f, stepY) })
                                        }
                                    }
                                }
                                .pointerInput(spec) {
                                    detectDragGestures { change, drag ->
                                        change.consume()
                                        offset = (offset.first + drag.x / scale).coerceIn(-spec.slackX, spec.slackX) to
                                            (offset.second + drag.y / scale).coerceIn(-spec.slackY, spec.slackY)
                                    }
                                },
                        ) {
                            // Dim what the screen won't show.
                            val dim = Color.Black.copy(alpha = 0.55f)
                            drawRect(dim, size = androidx.compose.ui.geometry.Size(size.width, top.coerceAtLeast(0f)))
                            drawRect(
                                dim,
                                topLeft = androidx.compose.ui.geometry.Offset(0f, top + winH),
                                size = androidx.compose.ui.geometry.Size(size.width, (size.height - top - winH).coerceAtLeast(0f)),
                            )
                            drawRect(
                                dim,
                                topLeft = androidx.compose.ui.geometry.Offset(0f, top),
                                size = androidx.compose.ui.geometry.Size(left.coerceAtLeast(0f), winH),
                            )
                            drawRect(
                                dim,
                                topLeft = androidx.compose.ui.geometry.Offset(left + winW, top),
                                size = androidx.compose.ui.geometry.Size((size.width - left - winW).coerceAtLeast(0f), winH),
                            )
                            drawRect(
                                Color.White,
                                topLeft = androidx.compose.ui.geometry.Offset(left, top),
                                size = androidx.compose.ui.geometry.Size(winW, winH),
                                style = androidx.compose.ui.graphics.drawscope.Stroke(width = 2.dp.toPx()),
                            )
                        }
                        // The lock-screen clock, roughly where Pixel draws it: a large time
                        // and the date below, in the upper fifth of the screen.
                        with(density) {
                            Column(
                                Modifier
                                    .offset(x = left.toDp(), y = (top + winH * 0.12f).toDp())
                                    .size(width = winW.toDp(), height = (winH * 0.2f).toDp()),
                                horizontalAlignment = Alignment.CenterHorizontally,
                            ) {
                                Text(
                                    "12:30",
                                    color = Color.White,
                                    fontSize = (winH * 0.075f).toSp(),
                                    lineHeight = (winH * 0.08f).toSp(),
                                )
                                Text("Thu, 6 Nov", color = Color.White, fontSize = (winH * 0.022f).toSp())
                            }
                        }
                    }
                }
            }
        },
        confirmButton = { TextButton(onClick = { onApply(offset.first, offset.second) }, enabled = canMove) { Text("Apply") } },
        dismissButton = {
            Row {
                TextButton(onClick = { offset = 0f to 0f }, enabled = canMove) { Text("Centre") }
                TextButton(onClick = onDismiss) { Text("Cancel") }
            }
        },
    )
}

@Composable
private fun FocusDialog(
    scene: File,
    onDismiss: () -> Unit,
    onApply: (Pair<Float, Float>?) -> Unit,
    onSubject: () -> Unit,
) {
    val context = LocalContext.current
    val photo by produceState<ImageBitmap?>(null, scene) {
        value = withContext(Dispatchers.IO) { loadThumbnail(context, scene) }
    }
    var point by remember { mutableStateOf<Pair<Float, Float>?>(null) }
    val marker = MaterialTheme.colorScheme.primary
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Focus") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    "Tap what should stay still as you tilt the phone; nearer and farther things move around it.",
                    style = MaterialTheme.typography.bodyMedium,
                )
                FilledTonalButton(onClick = onSubject) { Text("Focus on the subject") }
                photo?.let { image ->
                    Box(
                        Modifier
                            .fillMaxWidth()
                            .aspectRatio(image.width.toFloat() / image.height)
                            .pointerInput(Unit) {
                                detectTapGestures { tap ->
                                    point = (tap.x / size.width).coerceIn(0f, 1f) to (tap.y / size.height).coerceIn(0f, 1f)
                                }
                            },
                    ) {
                        Image(image, contentDescription = "Scene photo", modifier = Modifier.fillMaxSize())
                        point?.let { (u, v) ->
                            Canvas(Modifier.fillMaxSize()) {
                                val c = androidx.compose.ui.geometry.Offset(u * size.width, v * size.height)
                                drawCircle(Color.White, radius = 14.dp.toPx(), center = c)
                                drawCircle(marker, radius = 10.dp.toPx(), center = c)
                            }
                        }
                    }
                }
            }
        },
        confirmButton = { TextButton(onClick = { onApply(point) }, enabled = point != null) { Text("Apply") } },
        dismissButton = {
            Row {
                TextButton(onClick = { onApply(null) }) { Text("Reset") }
                TextButton(onClick = onDismiss) { Text("Cancel") }
            }
        },
    )
}

@Composable
private fun DepthDialog(initial: Float, autoDepth: () -> Float?, onDismiss: () -> Unit, onApply: (Float) -> Unit) {
    var value by remember { mutableStateOf(initial) }
    // Measured once per focus and framing (about 3 s), then remembered with the scene.
    val auto by produceState<Float?>(null) {
        this.value = withContext(Dispatchers.Default) { runCatching { autoDepth() }.getOrNull() }
    }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Depth") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("How far the view moves as you tilt the phone.", style = MaterialTheme.typography.bodyMedium)
                Slider(
                    value = value,
                    onValueChange = { value = it },
                    valueRange = Scenes.INTENSITY_RANGE,
                    steps = 14,
                )
                Text(
                    when {
                        // Bands around the default (0.3; the slider moves in 0.05 steps).
                        value < 0.275f -> "Subtle"
                        value < 0.425f -> "Default"
                        value < 0.725f -> "Strong"
                        else -> "Maximum"
                    } + " (${(value * 100).toInt()}% of the model's range)",
                    style = MaterialTheme.typography.bodySmall,
                )
                Text(
                    "More depth crops the photo a little more, so its edges stay hidden.",
                    style = MaterialTheme.typography.bodySmall,
                )
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite }) {
                    val a = auto
                    Text(
                        if (a == null) "Finding the best depth for this photo..." else "Best for this photo: ${(a * 100).toInt()}%",
                        style = MaterialTheme.typography.bodyMedium,
                        modifier = Modifier.weight(1f),
                    )
                    if (a != null && kotlin.math.abs(a - value) > 0.01f) {
                        TextButton(onClick = { value = a }) { Text("Use it") }
                    }
                }
            }
        },
        confirmButton = { TextButton(onClick = { onApply(value) }) { Text("Apply") } },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } },
    )
}

@Composable
private fun OptionsCard(options: Scenes.Options, onChange: (Scenes.Options) -> Unit) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Wallpaper", style = MaterialTheme.typography.titleMedium)
            OptionRow(
                "Save battery while moving",
                "Draw moving frames at lower resolution; the still image stays sharp.",
                options.batterySaver,
            ) { onChange(options.copy(batterySaver = it)) }
            OptionRow(
                "Ignore small hand movements",
                "The scene only moves once you tilt the phone a little more.",
                options.steadyHands,
            ) { onChange(options.copy(steadyHands = it)) }
            OptionRow(
                "Reverse left-right motion",
                "Flip which way the scene moves when you tilt the phone sideways.",
                options.reverseX,
            ) { onChange(options.copy(reverseX = it)) }
            Text(
                "Changes apply the next time the wallpaper is shown.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

@Composable
private fun OptionRow(title: String, body: String, checked: Boolean, onChecked: (Boolean) -> Unit) {
    // The whole row is one switch (TalkBack reads title, explanation and state together,
    // and the touch target is the row).
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier
            .fillMaxWidth()
            .toggleable(value = checked, role = Role.Switch, onValueChange = onChecked),
    ) {
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.bodyLarge)
            Text(body, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Switch(checked = checked, onCheckedChange = null)
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun ProgressCard(title: String, text: String, onCancel: (() -> Unit)? = null) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.secondaryContainer),
    ) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                LoadingIndicator(Modifier.size(40.dp))
                Text(title, style = MaterialTheme.typography.titleMedium)
            }
            Text(
                text,
                style = MaterialTheme.typography.bodyMedium,
                modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
            )
            Text(
                "You can leave the app; progress continues in the notification.",
                style = MaterialTheme.typography.bodySmall,
            )
            if (onCancel != null) TextButton(onClick = onCancel) { Text("Cancel") }
        }
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun SceneCard(
    scene: File,
    isHome: Boolean,
    isLock: Boolean,
    busy: Boolean,
    intensity: Float?,  // null: no unpruned copy, so the depth can't change
    onSet: () -> Unit,
    onDepth: () -> Unit,
    onFocus: () -> Unit,
    onPreview: () -> Unit,
    onFrame: () -> Unit,
    onDelete: () -> Unit,
) {
    val context = LocalContext.current
    val thumbnail by produceState<ImageBitmap?>(null, scene) {
        value = withContext(Dispatchers.IO) { loadThumbnail(context, scene) }
    }
    val date = DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT).format(Date(scene.lastModified()))
    val role = when {
        isHome && isLock -> ", home and lock screen wallpaper"
        isHome -> ", home screen wallpaper"
        isLock -> ", lock screen wallpaper"
        else -> ""
    }
    Card(
        onClick = onPreview,
        modifier = Modifier
            .fillMaxWidth()
            .semantics { onClick(label = "Preview") { onPreview(); true } },
    ) {
        Box(Modifier.fillMaxWidth().aspectRatio(0.75f)) {
            thumbnail?.let {
                Image(
                    it,
                    contentDescription = "Scene from $date$role",
                    contentScale = ContentScale.Crop,
                    modifier = Modifier.fillMaxSize(),
                )
            }
            if (isHome || isLock) {
                Surface(
                    color = MaterialTheme.colorScheme.primaryContainer,
                    shape = MaterialTheme.shapes.small,
                    modifier = Modifier.align(Alignment.TopStart).padding(8.dp),
                ) {
                    Text(
                        when {
                            isHome && isLock -> "Home + lock"
                            isHome -> "Home"
                            else -> "Lock"
                        },
                        style = MaterialTheme.typography.labelMedium,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                    )
                }
            }
        }
        Column(Modifier.padding(horizontal = 12.dp, vertical = 8.dp)) {
            Text(
                date,
                style = MaterialTheme.typography.bodySmall,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            // "Set" plus a menu for the rest. (Material 3 1.5.0-beta02's ButtonGroup crashed
            // measuring its overflow in these half-width cards: maxWidth < minWidth.)
            var menu by remember { mutableStateOf(false) }
            Row(verticalAlignment = Alignment.CenterVertically) {
                FilledTonalButton(onClick = onSet, enabled = !busy, modifier = Modifier.weight(1f)) { Text("Set") }
                Box {
                    IconButton(onClick = { menu = true }, enabled = !busy) {
                        Icon(painterResource(R.drawable.ic_more_vert), contentDescription = "More")
                    }
                    DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                        DropdownMenuItem(
                            text = { Text("Depth") },
                            onClick = { menu = false; onDepth() },
                            enabled = intensity != null,
                        )
                        DropdownMenuItem(
                            text = { Text("Frame") },
                            onClick = { menu = false; onFrame() },
                            enabled = intensity != null,
                        )
                        DropdownMenuItem(
                            text = { Text("Focus") },
                            onClick = { menu = false; onFocus() },
                            enabled = intensity != null,
                        )
                        DropdownMenuItem(
                            text = { Text("Delete") },
                            onClick = { menu = false; onDelete() },
                            enabled = !isHome && !isLock,
                        )
                    }
                }
            }
        }
    }
}

/** The scene's photo, about 512 px, upright (ImageDecoder applies EXIF orientation). */
private fun loadThumbnail(context: Context, scene: File): ImageBitmap? {
    val photo = Scenes.photoOf(context, scene) ?: return null
    return runCatching {
        ImageDecoder.decodeBitmap(ImageDecoder.createSource(photo)) { decoder, info, _ ->
            val longest = maxOf(info.size.width, info.size.height)
            decoder.setTargetSampleSize(maxOf(1, longest / 512))
        }.asImageBitmap()
    }.getOrNull()
}
