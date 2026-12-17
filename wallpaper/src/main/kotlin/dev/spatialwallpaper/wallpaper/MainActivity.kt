package dev.spatialwallpaper.wallpaper

import android.Manifest
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.foundation.layout.heightIn
import androidx.compose.material3.SegmentedButton
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.layout.width
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.isSpecified
import androidx.compose.ui.unit.sp
import androidx.compose.material3.LocalTextStyle
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.border
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.TopAppBar
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.onLongClick
import androidx.compose.ui.semantics.selected
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.ui.semantics.role
import androidx.compose.foundation.layout.widthIn
import androidx.compose.material3.ListItemDefaults
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.ExtendedFloatingActionButton
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LargeFlexibleTopAppBar
import androidx.compose.material3.LinearWavyProgressIndicator
import androidx.compose.material3.LoadingIndicator
import androidx.compose.material3.MaterialShapes
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.PlainTooltip
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.toShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.blur
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asAndroidBitmap
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.colorResource
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import java.io.File
import java.text.DateFormat
import java.util.Date
import kotlin.concurrent.thread
import kotlin.math.roundToInt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.coroutines.launch

/**
 * The app (UX_DESIGN_SPEC.md §6): the library of scenes, "Create" through the system photo
 * picker with generation in [SceneGenerationService], and Settings. A scene opens in
 * the editor ([SceneEditor]), where it is adjusted and set as wallpaper.
 */
class MainActivity : ComponentActivity() {
    private var scenes by mutableStateOf<List<File>>(emptyList())
    private var privateScenes by mutableStateOf<Set<String>>(emptySet())  // blurred thumbnails
    private var current by mutableStateOf<File?>(null)
    private var currentLock by mutableStateOf<File?>(null)
    private var missing by mutableStateOf<List<String>>(emptyList())
    private var progress by mutableStateOf<Progress?>(null)  // non-null while generating
    private var generating by mutableStateOf<File?>(null)  // the photo being turned into a scene
    private var lastMessage by mutableStateOf<String?>(null)
    private var installing by mutableStateOf<Pair<String, Float>?>(null)  // model copy status
    private var options by mutableStateOf(Scenes.Options())
    private var onboarded by mutableStateOf(true)
    private var showSettings by mutableStateOf(false)
    private var showShufflePicker by mutableStateOf(false)  // Settings > Shuffle scenes > Scenes
    private var showStorage by mutableStateOf(false)  // Settings > Storage
    private var shuffleExcluded by mutableStateOf<Set<String>>(emptySet())  // base names
    private var editor by mutableStateOf<SceneEditor?>(null)  // the open scene

    private fun open(scene: File, reveal: Boolean = false) {
        if (editor != null) return
        if (opening != null) return
        // The slow part of building the editor (scanning the unpruned scene's border
        // depths, 50-100 ms) runs here off the main thread, so the tap answers at once;
        // the tile shows that it is opening meanwhile.
        opening = scene
        val unpruned = Scenes.fullOf(this, scene) ?: scene
        Thread({
            runCatching { EdgeDepthCache.of(unpruned, readSceneGeometry(unpruned)) }
            runOnUiThread {
                opening = null
                if (editor == null && !isDestroyed) editor = SceneEditor(this, scene, reveal).also { it.setShown(true) }
            }
        }, "open-scene").start()
    }

    private var opening by mutableStateOf<File?>(null)  // a scene being opened (tile feedback)

    override fun onResume() {
        super.onResume()
        editor?.setShown(true)
    }

    /** Out of sight: free the thumbnails (about 2.5 MB each), memory generation can use. */
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= android.content.ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) TileImages.clear()
    }

    override fun onPause() {
        editor?.setShown(false)
        super.onPause()
    }

    private val receiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) {
            val text = intent.getStringExtra(SceneGenerationService.EXTRA_TEXT)
            val scene = intent.getStringExtra(SceneGenerationService.EXTRA_SCENE)
            val done = scene != null || intent.getBooleanExtra(SceneGenerationService.EXTRA_FAILED, false)
            if (done) {
                cancelRequested = false
                progress = null
                generating = null
                refresh()
                // The reveal (§5.1): a new scene opens in the editor if the app is in front.
                if (scene != null && lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) {
                    open(File(scene), reveal = true)
                } else {
                    lastMessage = text
                }
            } else if (text != null) {
                progress = progress.advance(text)
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Let the splash icon finish its tilt (900 ms) before the splash fades out.
        splashScreen.setOnExitAnimationListener { view ->
            val left = view.iconAnimationStart?.let { start ->
                (start.toEpochMilli() + (view.iconAnimationDuration?.toMillis() ?: 0L) - System.currentTimeMillis()).coerceIn(0L, 900L)
            } ?: 0L
            view.animate().alpha(0f).setStartDelay(left).setDuration(200).withEndAction { view.remove() }.start()
        }
        enableEdgeToEdge()
        // GPU programs cached for older copies of the model (up to 1.2 GB each) are never
        // used again: drop them. Only stale keys go, so a running generation is unaffected.
        thread { runCatching { dev.spatialwallpaper.generation.SharpGenerator.pruneGpuCache(Scenes.bundleDir(this), Scenes.gpuCache(this)) } }
        // For the activity's whole life, not just while it is shown: a generation that ends
        // while the phone is locked must still clear its progress (it used to stay forever,
        // and its scene was later deleted as "lost" when the generation process exited).
        registerReceiver(receiver, IntentFilter(SceneGenerationService.ACTION_PROGRESS), RECEIVER_NOT_EXPORTED)
        if (checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 0)
        }
        options = Scenes.options(this)
        onboarded = Scenes.isOnboarded(this)
        handleShare(intent)
        setContent {
            SpatialTheme {
                when {
                    !onboarded -> Welcome(
                        missing = missing,
                        installing = installing,
                        lastMessage = lastMessage,
                        onInstall = ::installModel,
                        onDone = { Scenes.setOnboarded(this); onboarded = true },
                    )
                    fetching -> FetchingPhoto(onCancel = ::cancelFetch)
                    framing != null -> FramingScreen(
                        photo = framing!!,
                        onCreate = { x, y -> framing?.let { generateFrom(it, x, y) }; framing = null },
                        onCancel = { framing?.delete(); framing = null; SceneGenerationService.release(this) },
                    )
                    showSettings && showShufflePicker -> ShufflePicker(
                        scenes = scenes,
                        current = current,
                        currentLock = currentLock,
                        privateScenes = privateScenes,
                        excluded = shuffleExcluded,
                        onExcluded = { Scenes.setShuffleExcluded(this, it); shuffleExcluded = it },
                        onBack = { showShufflePicker = false },
                    )
                    showSettings && showStorage -> StorageScreen(
                        busy = progress != null || installing != null,
                        onBack = { showStorage = false },
                    )
                    showSettings -> SettingsScreen(
                        options = options,
                        onOptions = { Scenes.setOptions(this, it); options = it },
                        shuffled = scenes.count { Scenes.baseName(it) !in shuffleExcluded },
                        sceneCount = scenes.size,
                        onPickShuffle = { showShufflePicker = true },
                        missing = missing,
                        installing = installing,
                        busy = progress != null,
                        onInstall = ::installModel,
                        onRemoveModel = ::removeModel,
                        onShowIntro = { showSettings = false; onboarded = false },
                        onStorage = { showStorage = true },
                        onBack = { showSettings = false },
                    )
                    else -> LibraryAndEditor(
                        editor = editor,
                        onEditorClosed = { editor = null; refresh() },
                    ) {
                        Library(
                            scenes = scenes,
                            current = current,
                            currentLock = currentLock,
                            missing = missing,
                            progress = progress,
                            generating = generating,
                            installing = installing,
                            message = lastMessage,
                            onMessageShown = { lastMessage = null },
                            canRetry = retryPhoto != null,
                            onRetry = ::retry,
                            onRetryDismissed = ::dropRetry,
                            onPicked = ::startGeneration,
                            onPickStarted = ::warmUp,
                            onPickCancelled = { SceneGenerationService.release(this) },
                            onOpen = { open(it) },
                            opening = opening,
                            onInstall = ::installModel,
                            onCancel = {
                                cancelRequested = true
                                SceneGenerationService.cancel(this)
                            },
                            onSettings = { showSettings = true },
                            onDelete = { files -> files.forEach { Scenes.delete(this, it) }; refresh() },
                            privateScenes = privateScenes,
                            onSetPrivate = { files, private ->
                                Scenes.setPrivate(this, files, private)
                                privateScenes = Scenes.privateScenes(this)
                            },
                        )
                    }
                }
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
            progress != null -> lastMessage = "A scene is already being created. Share the photo again when it's done."
            else -> startGeneration(uri)
        }
    }

    override fun onStart() {
        super.onStart()
        // Watch the generation process (also one started later): see generationLost.
        bindService(Intent(this, SceneGenerationService::class.java), watcher, 0)
        // It may have finished, or died, while the app was in the background.
        if (progress != null && generating != null) {
            if (finishedScene() != null) generationFinished() else if (!generatorAlive()) generationLost()
        }
        refresh()
    }

    override fun onStop() {
        unbindService(watcher)
        super.onStop()
    }

    override fun onDestroy() {
        unregisterReceiver(receiver)
        super.onDestroy()
    }

    /**
     * The scene of the generation in progress, if it is complete: the service writes the
     * fitted scene under a temporary name and renames it last, so the file existing means
     * done. The app checks this because it can miss the service's "done" broadcast.
     */
    private fun finishedScene(): File? = generating?.let { photo ->
        File(Scenes.scenesDir(this), photo.nameWithoutExtension + ".spscene").takeIf { it.isFile }
    }

    /** The scene finished while the app missed the broadcast (e.g. the phone was locked). */
    private fun generationFinished() {
        EventLog.add(this, "app: ${generating?.name} finished while the app was away")
        cancelRequested = false
        progress = null
        generating = null
        lastMessage = "Your scene is ready"
        refresh()
    }

    private var cancelRequested = false
    private var retryPhoto by mutableStateOf<File?>(null)  // a lost generation's photo, for "Retry"

    private fun retry() {
        val photo = retryPhoto?.takeIf { it.isFile } ?: return
        retryPhoto = null
        cancelRequested = false
        lastMessage = null
        progress = Progress("Getting ready", 0f)
        generateFrom(photo)
    }

    private fun dropRetry() {
        retryPhoto?.delete()
        retryPhoto = null
    }

    private val watcher = object : android.content.ServiceConnection {
        override fun onServiceConnected(name: android.content.ComponentName?, service: android.os.IBinder?) = Unit
        override fun onServiceDisconnected(name: android.content.ComponentName?) {
            // The generation process ended. Normally after reporting (done, failed or
            // cancelled, which already cleared the progress); otherwise it finished while
            // the report was missed, or it was killed.
            if (progress != null && generating != null) {
                if (finishedScene() != null) generationFinished() else generationLost()
            }
        }
    }

    private fun generatorAlive(): Boolean =
        getSystemService(android.app.ActivityManager::class.java).runningAppProcesses.orEmpty()
            .any { it.processName == "$packageName:generate" }

    /**
     * The generation process died without reporting (Android's low-memory killer, under
     * memory pressure from other apps, took it twice at 3.3-3.6 GB): end the progress,
     * remove what it left half-made, and say why.
     */
    private fun generationLost() {
        val photo = generating
        progress = null
        generating = null
        val base = photo?.nameWithoutExtension
        // Never a finished scene (finishedScene() is checked first, this is a last guard).
        if (base != null && !File(Scenes.scenesDir(this), "$base.spscene").isFile) {
            Scenes.scenesDir(this).listFiles { f -> f.name.startsWith("$base.") }?.forEach { it.delete() }
        }
        val exit = getSystemService(android.app.ActivityManager::class.java)
            .getHistoricalProcessExitReasons(packageName, 0, 5)
            .firstOrNull { it.processName == "$packageName:generate" && System.currentTimeMillis() - it.timestamp < 10 * 60_000 }
        val reason = exit?.reason
        EventLog.add(this, "app: generation process ended without a result (exit reason $reason, ${exit?.description})")
        lastMessage = when {
            cancelRequested -> "Scene creation cancelled"
            reason == android.app.ApplicationExitInfo.REASON_LOW_MEMORY ->
                "The phone ran low on memory, so Android stopped creating the scene. Close some apps, then retry."
            else -> "Creating the scene stopped unexpectedly."
        }
        // Keep the photo copy for "Retry" (deleted if the message is dismissed).
        if (cancelRequested) photo?.delete() else retryPhoto = photo
        cancelRequested = false
        refresh()
    }

    private fun refresh() {
        scenes = Scenes.library(this)
        privateScenes = Scenes.privateScenes(this)
        shuffleExcluded = Scenes.shuffleExcluded(this)
        // Badges show what Android actually uses: the user may have set another wallpaper
        // (e.g. a photo for home) since choosing a scene here.
        val wm = android.app.WallpaperManager.getInstance(this)
        val ours = android.content.ComponentName(this, SpatialWallpaperService::class.java)
        val homeOurs = wm.getWallpaperInfo(android.app.WallpaperManager.FLAG_SYSTEM)?.component == ours
        val lockInfo = wm.getWallpaperInfo(android.app.WallpaperManager.FLAG_LOCK)
        // No separate lock wallpaper: the lock screen shows the home one.
        val lockOurs = lockInfo?.component == ours || (wm.getWallpaperId(android.app.WallpaperManager.FLAG_LOCK) < 0 && homeOurs)
        current = Scenes.chosenScene(this).takeIf { homeOurs }
        currentLock = Scenes.chosenScene(this, lock = true).takeIf { lockOurs }
        missing = Scenes.missingStages(this)
    }

    private var framing by mutableStateOf<File?>(null)  // a picked photo being framed (FramingScreen)

    /** A photo is about to be chosen: load the model meanwhile, so creating starts warm. */
    private fun warmUp() {
        if (progress == null && Scenes.missingStages(this).isEmpty()) SceneGenerationService.prewarm(this)
    }

    private var fetching by mutableStateOf(false)  // a picked photo is being copied (FetchingPhoto)
    private var fetchToken = 0  // a cancelled or superseded copy is dropped when it finishes

    private fun startGeneration(uri: Uri) {
        warmUp()  // also for a photo shared from another app
        cancelRequested = false
        lastMessage = null
        val token = ++fetchToken
        // A photo only in the cloud (e.g. old ones in Google Photos) downloads while it is
        // copied, which can take a while: say so instead of showing nothing.
        fetching = true
        thread {
            // A private copy with its EXIF (orientation, focal length) intact.
            val type = runCatching { contentResolver.getType(uri) }.getOrNull()
            val ext = when (type) {
                "image/heic", "image/heif" -> "heic"
                "image/png" -> "png"
                else -> "jpg"
            }
            val photo = File(Scenes.photosDir(this), "photo-${System.currentTimeMillis()}.$ext")
            val copy = runCatching {
                contentResolver.openInputStream(uri)!!.use { input -> photo.outputStream().use { input.copyTo(it) } }
            }
            // A cloud download that failed part-way can still "copy" without an error, leaving
            // an empty or cut-off file that the frame selector then couldn't open (it waited
            // forever). Check it decodes before going on.
            val bounds = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
            if (copy.isSuccess) runCatching { android.graphics.BitmapFactory.decodeFile(photo.path, bounds) }
            val usable = copy.isSuccess && photo.length() > 0 && bounds.outWidth > 0 && bounds.outHeight > 0
            if (!usable) {
                EventLog.add(
                    this, "app: picked photo unusable (type $type, ${photo.length()} bytes, " +
                        "decoded ${bounds.outWidth}x${bounds.outHeight}, ${copy.exceptionOrNull()})",
                )
                photo.delete()
            }
            runOnUiThread {
                if (token != fetchToken) {  // cancelled meanwhile
                    photo.delete()
                    return@runOnUiThread
                }
                fetching = false
                if (!usable) {
                    lastMessage = "Couldn't open that photo. If it's only in the cloud, open it in Google Photos once to download it, then try again."
                    SceneGenerationService.release(this)
                    return@runOnUiThread
                }
                framing = photo  // choose what the wallpaper shows, then create
            }
        }
    }

    private fun cancelFetch() {
        fetchToken++
        fetching = false
        SceneGenerationService.release(this)
    }

    /** Starts generating from the app's copy of a photo (framed: offset from its centre, source px). */
    private fun generateFrom(photo: File, frameX: Float = 0f, frameY: Float = 0f) {
        dropRetry()
        progress = Progress("Getting ready", 0f)
        generating = photo
        // The wallpaper is portrait: fit the scene to the screen's portrait size.
        val bounds = windowManager.maximumWindowMetrics.bounds
        SceneGenerationService.start(
            this, photo,
            minOf(bounds.width(), bounds.height()), maxOf(bounds.width(), bounds.height()),
            frameX, frameY,
        )
    }

    /** Deletes the installed model bundle and its compiled GPU programs (about 1.3 GB). */
    private fun removeModel() {
        thread {
            runCatching {
                Scenes.bundleDir(this).deleteRecursively()
                Scenes.gpuCache(this).deleteRecursively()
            }
            runOnUiThread {
                lastMessage = "Model removed. Install it again to create scenes."
                refresh()
            }
        }
    }

    private fun installModel(tree: Uri) {
        installing = "Checking the bundle" to 0f
        lastMessage = null
        thread {
            val message = try {
                ModelInstaller.install(this, tree) { text, fraction -> runOnUiThread { installing = text to fraction } }
                "Model installed. The first scene takes a few minutes longer while the GPU programs are prepared."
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
}

/**
 * First run (UX_DESIGN_SPEC.md §6.1), two pages: the promise (a layered landscape that
 * moves in parallax, as a scene does), then the model setup with the licence notice.
 */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun Welcome(
    missing: List<String>,
    installing: Pair<String, Float>?,
    lastMessage: String?,
    onInstall: (Uri) -> Unit,
    onDone: () -> Unit,
) {
    var page by remember { androidx.compose.runtime.mutableIntStateOf(0) }
    BackHandler(enabled = page == 1) { page = 0 }
    val spatial = MaterialTheme.motionScheme.defaultSpatialSpec<androidx.compose.ui.unit.IntOffset>()
    val effects = MaterialTheme.motionScheme.defaultEffectsSpec<Float>()
    Scaffold { padding ->
        androidx.compose.animation.AnimatedContent(
            page,
            transitionSpec = {
                val dir = if (targetState > initialState) 1 else -1
                (androidx.compose.animation.slideInHorizontally(spatial) { it * dir / 3 } + androidx.compose.animation.fadeIn(effects)) togetherWith
                    (androidx.compose.animation.slideOutHorizontally(spatial) { -it * dir / 3 } + androidx.compose.animation.fadeOut(effects))
            },
            label = "welcome",
            modifier = Modifier.fillMaxSize().padding(padding),
        ) { shown ->
            if (shown == 0) WelcomePromise(onNext = { page = 1 })
            else WelcomeModel(missing, installing, lastMessage, onInstall, onDone)
        }
    }
}

/** Page 1: what the app does, shown rather than told. */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun WelcomePromise(onNext: () -> Unit) {
    OnboardingPage(
        actions = { PrimaryAction("Get started", onClick = onNext) },
    ) {
        ParallaxDemo(Modifier.fillMaxWidth().aspectRatio(0.8f))
        Text("Bring your photos to life", style = MaterialTheme.typography.displaySmallEmphasized)
        Text(
            "Turn a photo into a 3D scene that moves gently as you tilt your phone, as your wallpaper. " +
                "It's made on this phone; nothing is uploaded.",
            style = MaterialTheme.typography.bodyLarge,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

/**
 * An onboarding page: its content scrolls, its actions stay anchored at the bottom (MD3:
 * the step's action is always in the same place, not wherever the content ends). Capped at
 * 600 dp and centred on tablets and unfolded foldables, a readable single column.
 */
@Composable
private fun OnboardingPage(
    actions: @Composable androidx.compose.foundation.layout.ColumnScope.() -> Unit,
    content: @Composable androidx.compose.foundation.layout.ColumnScope.() -> Unit,
) {
    Box(Modifier.fillMaxSize(), contentAlignment = Alignment.TopCenter) {
        Column(Modifier.widthIn(max = 600.dp).fillMaxSize()) {
            Column(
                Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 24.dp, vertical = 16.dp),
                verticalArrangement = Arrangement.spacedBy(16.dp),
                content = content,
            )
            Column(
                Modifier.fillMaxWidth().padding(horizontal = 24.dp, vertical = 16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                content = actions,
            )
        }
    }
}

/** The page's primary action: a full-width expressive medium button (56 dp) from the size tokens. */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun PrimaryAction(label: String, enabled: Boolean = true, onClick: () -> Unit) {
    val size = ButtonDefaults.MediumContainerHeight
    Button(
        onClick = onClick,
        enabled = enabled,
        modifier = Modifier.fillMaxWidth().heightIn(min = size),
        contentPadding = ButtonDefaults.contentPaddingFor(size),
    ) { Text(label, style = ButtonDefaults.textStyleFor(size)) }
}

/**
 * A looping tilt demo: sky, sun and two hill layers drawn with Material colours, offset
 * in proportion to their nearness along a slow figure-eight, as a scene's parallax.
 * Still under reduce motion.
 */
@Composable
private fun ParallaxDemo(modifier: Modifier = Modifier) {
    val resolver = LocalContext.current.contentResolver
    val reduceMotion = remember { Settings.Global.getFloat(resolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) == 0f }
    val loop = rememberInfiniteTransition(label = "demo")
    val t by loop.animateFloat(0f, 1f, infiniteRepeatable(tween(6000, easing = LinearEasing), RepeatMode.Restart), label = "t")
    val phase = if (reduceMotion) 0f else t * 2f * Math.PI.toFloat()
    val sx = kotlin.math.sin(phase)
    val sy = 0.5f * kotlin.math.sin(2f * phase)
    val c = MaterialTheme.colorScheme
    androidx.compose.foundation.Canvas(
        modifier
            .clip(RoundedCornerShape(32.dp))  // the expressive extra-large-increased corner token
            .semantics { contentDescription = "A landscape whose layers shift against each other, like a spatial scene" },
    ) {
        val w = size.width
        val h = size.height
        val unit = w * 0.04f
        fun shift(depth: Float) = androidx.compose.ui.geometry.Offset(-sx * unit * depth, -sy * unit * depth)
        drawRect(androidx.compose.ui.graphics.Brush.verticalGradient(listOf(c.primaryContainer, c.surfaceContainerHighest)))
        // Sun (far), far hills, near hills (nearest moves most).
        val sun = shift(0.3f)
        drawCircle(c.tertiary, radius = w * 0.11f, center = androidx.compose.ui.geometry.Offset(w * 0.7f + sun.x, h * 0.3f + sun.y))
        fun hills(base: Float, amp: Float, depth: Float, color: Color) {
            val o = shift(depth)
            val path = androidx.compose.ui.graphics.Path().apply {
                moveTo(-unit * 3 + o.x, h)
                var x = -unit * 3
                while (x <= w + unit * 3) {
                    lineTo(x + o.x, h * base + o.y - amp * h * kotlin.math.sin(x / w * 2.6f * Math.PI.toFloat() + depth * 2f))
                    x += w / 40f
                }
                lineTo(w + unit * 3 + o.x, h)
                close()
            }
            drawPath(path, color)
        }
        hills(0.62f, 0.06f, 1f, c.secondary)
        hills(0.8f, 0.08f, 2.4f, c.primary)
    }
}

/** Page 2: the model, which the app needs before it can create scenes. */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun WelcomeModel(
    missing: List<String>,
    installing: Pair<String, Float>?,
    lastMessage: String?,
    onInstall: (Uri) -> Unit,
    onDone: () -> Unit,
) {
    val folderPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri: Uri? ->
        uri?.let(onInstall)
    }
    var licence by remember { mutableStateOf(false) }
    val ready = missing.isEmpty() && installing == null
    val import = { folderPicker.launch(null) }
    OnboardingPage(
        // One filled action at a time (MD3 emphasis): importing while the model is missing,
        // "Done" once it's ready; "Later" is the quiet way out.
        actions = {
            when {
                ready -> PrimaryAction("Done", onClick = onDone)
                installing != null -> PrimaryAction("Installing…", enabled = false, onClick = {})
                else -> {
                    PrimaryAction("Import model bundle", onClick = import)
                    TextButton(onClick = onDone) { Text("Later") }
                }
            }
        },
    ) {
        Text("Set up the model", style = MaterialTheme.typography.headlineMediumEmphasized)
        Text(
            "Scenes are made by Apple's SHARP model, running on this phone's GPU. It needs to be installed once.",
            style = MaterialTheme.typography.bodyLarge,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        // Model status: one segmented group with the licence below it, as in Settings.
        Column(verticalArrangement = Arrangement.spacedBy(ListItemDefaults.SegmentedGap)) {
            androidx.compose.material3.SegmentedListItem(
                shapes = ListItemDefaults.segmentedShapes(0, 2),
                colors = ListItemDefaults.segmentedColors(),
                trailingContent = {
                    // Status as a full-shape label: primary container once ready.
                    Surface(
                        shape = CircleShape,
                        color = if (ready) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceContainerHighest,
                        contentColor = if (ready) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurfaceVariant,
                    ) {
                        Row(
                            Modifier.heightIn(min = 28.dp).padding(horizontal = 12.dp),  // grows with large text
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            if (ready) Icon(painterResource(R.drawable.ic_check), contentDescription = null, modifier = Modifier.size(16.dp))
                            Text(
                                when {
                                    installing != null -> "Installing"
                                    ready -> "Ready"
                                    else -> "Not installed"
                                },
                                style = MaterialTheme.typography.labelLarge,
                            )
                        }
                    }
                },
                supportingContent = {
                    Column {
                        when {
                            installing != null -> {
                                Text(installing.first, modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite })
                                Spacer(Modifier.height(8.dp))
                                val shown by animateFloatAsState(installing.second, MaterialTheme.motionScheme.defaultEffectsSpec(), label = "install")
                                LinearWavyProgressIndicator(progress = { shown }, modifier = Modifier.fillMaxWidth())
                            }
                            ready -> Text("Installed. You're ready to create scenes.")
                            else -> Text("Copy the model bundle folder (about 1.3 GB) to the phone, then pick it here. You can also do this later.")
                        }
                        lastMessage?.let {
                            Spacer(Modifier.height(8.dp))
                            Text(it, modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite })
                        }
                    }
                },
            ) { Text("Apple SHARP") }
            // The licence, folded away: a disclosure row whose chevron turns, with its state for TalkBack.
            val turn by animateFloatAsState(if (licence) 180f else 0f, MaterialTheme.motionScheme.defaultSpatialSpec(), label = "chevron")
            androidx.compose.material3.SegmentedListItem(
                onClick = { licence = !licence },
                shapes = ListItemDefaults.segmentedShapes(1, 2),
                colors = ListItemDefaults.segmentedColors(),
                modifier = Modifier.semantics { stateDescription = if (licence) "Expanded" else "Collapsed" },
                trailingContent = {
                    Icon(painterResource(R.drawable.ic_expand_more), contentDescription = null, modifier = Modifier.rotate(turn))
                },
                supportingContent = {
                    androidx.compose.animation.AnimatedVisibility(
                        licence,
                        enter = androidx.compose.animation.expandVertically(MaterialTheme.motionScheme.defaultSpatialSpec()) +
                            androidx.compose.animation.fadeIn(MaterialTheme.motionScheme.defaultEffectsSpec()),
                        exit = androidx.compose.animation.shrinkVertically(MaterialTheme.motionScheme.fastSpatialSpec()) +
                            androidx.compose.animation.fadeOut(MaterialTheme.motionScheme.fastEffectsSpec()),
                    ) {
                        Text(
                            "Research preview. The SHARP model is under the Apple Machine Learning Research Model License: " +
                                "research use only. The converted model is a modified version of Apple's.",
                        )
                    }
                },
            ) { Text("About the model licence") }
        }
    }
}

/** The library (§6.2): scene tiles in the screen's own shape, "Create", and status. */
@OptIn(ExperimentalMaterial3Api::class, ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun Library(
    scenes: List<File>,
    current: File?,
    currentLock: File?,
    missing: List<String>,
    progress: Progress?,
    generating: File?,
    installing: Pair<String, Float>?,
    message: String?,
    onMessageShown: () -> Unit,
    canRetry: Boolean,
    onRetry: () -> Unit,
    onRetryDismissed: () -> Unit,
    onPicked: (Uri) -> Unit,
    onPickStarted: () -> Unit = {},
    onPickCancelled: () -> Unit = {},
    onOpen: (File) -> Unit,
    onInstall: (Uri) -> Unit,
    onCancel: () -> Unit,
    onSettings: () -> Unit,
    onDelete: (List<File>) -> Unit,
    opening: File? = null,
    privateScenes: Set<String> = emptySet(),
    onSetPrivate: (List<File>, Boolean) -> Unit = { _, _ -> },
) {
    // Selection (long-press a tile): delete several scenes at once.
    var selected by remember { mutableStateOf(emptySet<String>()) }
    val selecting = selected.isNotEmpty()
    var confirmDelete by remember { mutableStateOf(false) }
    LaunchedEffect(scenes) { selected = selected.filterTo(HashSet()) { p -> scenes.any { it.path == p } } }
    BackHandler(enabled = selecting) { selected = emptySet() }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri: Uri? ->
        if (uri != null) onPicked(uri) else onPickCancelled()
    }
    val folderPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri: Uri? ->
        uri?.let(onInstall)
    }
    val pick = {
        onPickStarted()
        picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
    }
    val scroll = TopAppBarDefaults.exitUntilCollapsedScrollBehavior()
    val grid = rememberLazyGridState()
    val snackbar = remember { SnackbarHostState() }
    LaunchedEffect(message) {
        if (message != null) {
            val retrying = canRetry
            val result = snackbar.showSnackbar(
                message,
                actionLabel = if (retrying) "Retry" else null,
                withDismissAction = retrying,
                duration = if (retrying) androidx.compose.material3.SnackbarDuration.Indefinite
                else androidx.compose.material3.SnackbarDuration.Short,
            )
            onMessageShown()
            if (retrying) {
                if (result == androidx.compose.material3.SnackbarResult.ActionPerformed) onRetry() else onRetryDismissed()
            }
        }
    }
    val canCreate = missing.isEmpty() && progress == null && installing == null
    val empty = scenes.isEmpty() && progress == null
    // "Create" with its label at the top of the list, an icon once scrolled.
    val atTop by remember { derivedStateOf { grid.firstVisibleItemIndex == 0 && grid.firstVisibleItemScrollOffset < 40 } }

    Scaffold(
        modifier = Modifier.nestedScroll(scroll.nestedScrollConnection),
        topBar = {
            // One bar for both modes, so its height (and the grid under it) never jumps:
            // selection swaps its contents and tints it.
            val effects = MaterialTheme.motionScheme.defaultEffectsSpec<Float>()
            val barColor by androidx.compose.animation.animateColorAsState(
                if (selecting) MaterialTheme.colorScheme.surfaceContainer else MaterialTheme.colorScheme.surface,
                MaterialTheme.motionScheme.defaultEffectsSpec(), label = "bar",
            )
            val barScrolledColor by androidx.compose.animation.animateColorAsState(
                if (selecting) MaterialTheme.colorScheme.surfaceContainerHigh else MaterialTheme.colorScheme.surfaceContainer,
                MaterialTheme.motionScheme.defaultEffectsSpec(), label = "barScrolled",
            )
            LargeFlexibleTopAppBar(
                title = {
                    androidx.compose.animation.AnimatedContent(
                        selecting,
                        transitionSpec = { androidx.compose.animation.fadeIn(effects) togetherWith androidx.compose.animation.fadeOut(effects) },
                        label = "title",
                    ) { inSelection -> if (inSelection) Text("${selected.size} selected") else AppLogo() }
                },
                navigationIcon = {
                    androidx.compose.animation.AnimatedVisibility(
                        selecting,
                        enter = androidx.compose.animation.fadeIn(effects) + androidx.compose.animation.expandHorizontally(),
                        exit = androidx.compose.animation.fadeOut(effects) + androidx.compose.animation.shrinkHorizontally(),
                    ) {
                        BarAction(R.drawable.ic_close, "Cancel selection") { selected = emptySet() }
                    }
                },
                actions = {
                    androidx.compose.animation.Crossfade(selecting, animationSpec = effects, label = "actions") { inSelection ->
                        if (inSelection) {
                            // Contextual actions, at most three and no overflow (MD3 top app bar):
                            // select all, private mode (blurred thumbnails), delete.
                            val chosen = scenes.filter { it.path in selected }
                            val allPrivate = chosen.isNotEmpty() && chosen.all { Scenes.isPrivate(it, privateScenes) }
                            Row {
                                if (selected.size < scenes.size) {
                                    BarAction(R.drawable.ic_select_all, "Select all") {
                                        selected = scenes.mapTo(HashSet()) { it.path }
                                    }
                                }
                                BarAction(
                                    if (allPrivate) R.drawable.ic_lock_open else R.drawable.ic_lock,
                                    if (allPrivate) "Make public" else "Make private",
                                ) {
                                    onSetPrivate(chosen, !allPrivate)
                                    selected = emptySet()
                                }
                                BarAction(R.drawable.ic_delete, "Delete") { confirmDelete = true }
                            }
                        } else {
                            BarAction(R.drawable.ic_settings, "Settings", onClick = onSettings)
                        }
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = barColor, scrolledContainerColor = barScrolledColor),
                scrollBehavior = scroll,
            )
        },
        snackbarHost = { SnackbarHost(snackbar) },
        floatingActionButton = {
            // Scales in and out (MD3 FAB motion) rather than popping when selection or a
            // generation starts and ends.
            androidx.compose.animation.AnimatedVisibility(
                visible = canCreate && !empty && !selecting,
                enter = androidx.compose.animation.scaleIn(MaterialTheme.motionScheme.fastSpatialSpec(), initialScale = 0.6f) +
                    androidx.compose.animation.fadeIn(MaterialTheme.motionScheme.fastEffectsSpec()),
                exit = androidx.compose.animation.scaleOut(MaterialTheme.motionScheme.fastSpatialSpec(), targetScale = 0.6f) +
                    androidx.compose.animation.fadeOut(MaterialTheme.motionScheme.fastEffectsSpec()),
            ) {
                ExtendedFloatingActionButton(
                    onClick = pick,
                    expanded = atTop,
                    icon = { Icon(painterResource(R.drawable.ic_add), contentDescription = null) },
                    text = { Text("Create") },
                )
            }
        },
    ) { padding ->
        if (empty && installing == null && missing.isEmpty()) {
            EmptyLibrary(onPick = pick, modifier = Modifier.padding(padding))
            return@Scaffold
        }
        LazyVerticalGrid(
            state = grid,
            // Two columns on a phone, more on tablets and unfolded foldables.
            columns = GridCells.Adaptive(minSize = 150.dp),
            contentPadding = PaddingValues(
                start = 16.dp, end = 16.dp,
                top = padding.calculateTopPadding() + 8.dp,
                bottom = padding.calculateBottomPadding() + 96.dp,
            ),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
            modifier = Modifier.fillMaxSize(),
        ) {
            if (installing != null) {
                item(span = { GridItemSpan(maxLineSpan) }) { InstallCard(installing.first, installing.second) }
            } else if (missing.isNotEmpty()) {
                item(span = { GridItemSpan(maxLineSpan) }) { ModelCard(onInstall = { folderPicker.launch(null) }) }
            }
            if (progress != null) {
                item(key = "generating") { GeneratingTile(generating, progress, onCancel) }
            }
            items(scenes, key = { it.path to it.lastModified() }) { scene ->
                val toggle = { selected = if (scene.path in selected) selected - scene.path else selected + scene.path }
                SceneTile(
                    scene, isHome = scene == current, isLock = scene == currentLock,
                    selecting = selecting, selected = scene.path in selected,
                    opening = scene == opening,
                    private = Scenes.isPrivate(scene, privateScenes),
                    onOpen = { if (selecting) toggle() else onOpen(scene) },
                    onLongPress = toggle,
                )
            }
        }
    }

    if (confirmDelete) {
        val chosen = scenes.filter { it.path in selected }
        val inUse = chosen.filter { it == current || it == currentLock }
        val deletable = chosen - inUse.toSet()
        AlertDialog(
            onDismissRequest = { confirmDelete = false },
            icon = { Icon(painterResource(if (deletable.isEmpty()) R.drawable.ic_wallpaper else R.drawable.ic_delete), contentDescription = null) },
            title = { Text(if (deletable.isEmpty()) "These scenes are your wallpaper" else if (deletable.size == 1) "Delete 1 scene?" else "Delete ${deletable.size} scenes?") },
            text = {
                Text(
                    when {
                        deletable.isEmpty() -> "Set another wallpaper first, then delete them."
                        inUse.isNotEmpty() -> "Your current wallpaper is kept. The photos stay in your gallery."
                        else -> "The photos stay in your gallery."
                    },
                )
            },
            confirmButton = {
                if (deletable.isEmpty()) TextButton(onClick = { confirmDelete = false }) { Text("OK") }
                else TextButton(onClick = {
                    confirmDelete = false
                    selected = emptySet()
                    onDelete(deletable)
                }) { Text("Delete") }
            },
            dismissButton = { if (deletable.isNotEmpty()) TextButton(onClick = { confirmDelete = false }) { Text("Cancel") } },
        )
    }
}

/** A top app bar icon button with its plain tooltip (MD3: every icon button has one). */
@Composable
private fun BarAction(icon: Int, label: String, onClick: () -> Unit) {
    Tooltipped(label) { IconButton(onClick = onClick) { Icon(painterResource(icon), contentDescription = label) } }
}

/** [content] (an icon button) with a plain tooltip naming it, shown on long press. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun Tooltipped(label: String, above: Boolean = false, content: @Composable () -> Unit) {
    androidx.compose.material3.TooltipBox(
        positionProvider = androidx.compose.material3.TooltipDefaults.rememberTooltipPositionProvider(
            if (above) androidx.compose.material3.TooltipAnchorPosition.Above else androidx.compose.material3.TooltipAnchorPosition.Below,
        ),
        tooltip = { PlainTooltip { Text(label) } },
        state = androidx.compose.material3.rememberTooltipState(),
        content = content,
    )
}

/**
 * The app's wordmark in the library's top bar: a mark of two layered Material shapes (a
 * photo with depth) and "Spatial Wallpaper" in Google Sans Flex, the first word heavy,
 * wide and fully rounded, the second light. Coloured from the dynamic scheme; sized from
 * the top bar's title style, so it shrinks with the bar as the list scrolls.
 */
@OptIn(ExperimentalMaterial3ExpressiveApi::class, androidx.compose.ui.text.ExperimentalTextApi::class)
@Composable
private fun AppLogo() {
    val size = LocalTextStyle.current.fontSize.takeIf { it.isSpecified } ?: 28.sp
    val colors = MaterialTheme.colorScheme
    fun flex(weight: Int, width: Float) = androidx.compose.ui.text.font.FontFamily(
        androidx.compose.ui.text.font.Font(
            R.font.google_sans_flex,
            weight = androidx.compose.ui.text.font.FontWeight(weight),
            variationSettings = androidx.compose.ui.text.font.FontVariation.Settings(
                androidx.compose.ui.text.font.FontVariation.weight(weight),
                androidx.compose.ui.text.font.FontVariation.width(width),
                androidx.compose.ui.text.font.FontVariation.Setting("ROND", 100f),
            ),
        ),
    )
    val heavy = remember { flex(820, 112f) }
    val light = remember { flex(380, 100f) }
    val markSize = with(LocalDensity.current) { (size * 1.45f).toDp() }
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.semantics(mergeDescendants = true) {}) {
        Box(Modifier.size(markSize)) {
            // Back layer, up and to the left; front layer over it, down and to the right.
            Box(
                Modifier.fillMaxSize(0.78f).align(Alignment.TopStart)
                    .graphicsLayer { rotationZ = -12f }
                    .clip(MaterialShapes.Cookie9Sided.toShape())
                    .background(colors.tertiaryContainer),
            )
            Box(
                Modifier.fillMaxSize(0.7f).align(Alignment.BottomEnd)
                    .clip(MaterialShapes.Sunny.toShape())
                    .background(colors.primary),
            )
            Box(
                Modifier.fillMaxSize(0.2f).align(Alignment.BottomEnd)
                    .offset(x = -markSize * 0.2f, y = -markSize * 0.22f)
                    .clip(androidx.compose.foundation.shape.CircleShape)
                    .background(colors.onPrimary),
            )
        }
        Spacer(Modifier.width(markSize * 0.28f))
        Text(
            androidx.compose.ui.text.buildAnnotatedString {
                withStyle(androidx.compose.ui.text.SpanStyle(fontFamily = heavy, color = colors.primary)) { append("Spatial") }
                append(" ")
                withStyle(androidx.compose.ui.text.SpanStyle(fontFamily = light, color = colors.onSurface)) { append("Wallpaper") }
            },
            fontSize = size,
            maxLines = 1,
            softWrap = false,
        )
    }
}

/** The screen's portrait aspect (width / height): tiles show the wallpaper's true shape. */
@Composable
private fun screenAspect(): Float {
    val bounds = LocalContext.current.getSystemService(android.view.WindowManager::class.java).maximumWindowMetrics.bounds
    return minOf(bounds.width(), bounds.height()).toFloat() / maxOf(bounds.width(), bounds.height())
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun SceneTile(
    scene: File,
    isHome: Boolean,
    isLock: Boolean,
    selecting: Boolean,
    selected: Boolean,
    opening: Boolean,
    private: Boolean,
    onOpen: () -> Unit,
    onLongPress: () -> Unit,
) {
    val haptics = LocalHapticFeedback.current
    val context = LocalContext.current
    val aspect = screenAspect()
    val thumbnail by produceState(TileImages.cached(scene), scene) {
        if (value == null) value = withContext(Dispatchers.IO) { TileImages.load(context, scene, aspect) }
    }
    val date = DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT).format(Date(scene.lastModified()))
    // Reframed (the experimental Reframe tool): marked, so it's clear why it looks different
    // and that Reframe must be on to change it back. A refit rewrites the file: re-read then.
    val reframed by produceState(false, scene, scene.lastModified()) {
        value = withContext(Dispatchers.IO) { !Scenes.settings(context, scene).view.isCentre }
    }
    val badge = when {
        isHome && isLock -> "Home & lock"
        isHome -> "Home"
        isLock -> "Lock"
        else -> null
    }
    // Corners tighten while pressed and spring back (§3.5): the extra-large shape token
    // (28 dp) at rest, large (16 dp) pressed or selected.
    val interaction = remember { MutableInteractionSource() }
    val pressed by interaction.collectIsPressedAsState()
    val corner by animateDpAsState(
        if (pressed || selected) ShapeLarge else ShapeExtraLarge, MaterialTheme.motionScheme.fastSpatialSpec(), label = "corner",
    )
    // Two independent scales, multiplied: a pressed or opening tile dips a little (fast
    // spring), a selected one shrinks inside its cell as in Photos (gentler spring). Kept
    // apart, a long press (press, then select, then release) blends instead of one value
    // being redirected mid-spring, which made the tile jump.
    val pressScale by animateFloatAsState(
        if (pressed || opening) 0.95f else 1f, MaterialTheme.motionScheme.fastSpatialSpec(), label = "press",
    )
    val selectScale by animateFloatAsState(
        if (selected) 0.9f else 1f, MaterialTheme.motionScheme.defaultSpatialSpec(), label = "select",
    )
    val scale = pressScale * selectScale
    val shape = RoundedCornerShape(corner)
    Box(Modifier.fillMaxWidth().aspectRatio(aspect)) {
    Box(
        Modifier
            .fillMaxSize()
            .graphicsLayer { scaleX = scale; scaleY = scale }
            .clip(shape)
            .background(MaterialTheme.colorScheme.surfaceContainerHigh)
            .combinedClickable(
                interactionSource = interaction,
                indication = androidx.compose.material3.ripple(),
                role = Role.Button,
                onLongClick = {
                    haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                    onLongPress()
                },
                onClick = {
                    if (!selecting) haptics.performHapticFeedback(HapticFeedbackType.ContextClick)
                    onOpen()
                },
            )
            .semantics(mergeDescendants = true) {
                if (selecting) {
                    this.selected = selected
                    onClick(label = if (selected) "Deselect" else "Select") { onOpen(); true }
                } else {
                    onClick(label = "Open") { onOpen(); true }
                    onLongClick(label = "Select") { onLongPress(); true }
                }
            },
    ) {
        // Private: the thumbnail blurred past recognition, with a lock (fades in and out).
        val blur by animateDpAsState(if (private) 36.dp else 0.dp, MaterialTheme.motionScheme.slowEffectsSpec(), label = "blur")
        thumbnail?.let {
            Image(
                it,
                contentDescription = (if (private) "Private scene from $date" else "Scene from $date") +
                    (badge?.let { b -> ", ${b.lowercase()} screen wallpaper" } ?: "") +
                    (if (reframed) ", reframed" else ""),
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize().then(
                    if (blur > 0.dp) Modifier.blur(blur, androidx.compose.ui.draw.BlurredEdgeTreatment.Rectangle) else Modifier,
                ),
            )
        }
        androidx.compose.animation.AnimatedVisibility(
            visible = private,
            enter = androidx.compose.animation.fadeIn(MaterialTheme.motionScheme.defaultEffectsSpec()),
            exit = androidx.compose.animation.fadeOut(MaterialTheme.motionScheme.defaultEffectsSpec()),
            modifier = Modifier.fillMaxSize(),
        ) {
            Box(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.scrim.copy(alpha = 0.16f)), contentAlignment = Alignment.Center) {
                Surface(
                    shape = CircleShape,
                    color = MaterialTheme.colorScheme.secondaryContainer,
                    contentColor = MaterialTheme.colorScheme.onSecondaryContainer,
                    modifier = Modifier.size(56.dp),
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Icon(painterResource(R.drawable.ic_lock), contentDescription = null, modifier = Modifier.size(24.dp))
                    }
                }
            }
        }
        // Opening: a scrim and the expressive loading indicator over the photo.
        androidx.compose.animation.AnimatedVisibility(
            visible = opening,
            enter = androidx.compose.animation.fadeIn(MaterialTheme.motionScheme.fastEffectsSpec()),
            exit = androidx.compose.animation.fadeOut(MaterialTheme.motionScheme.fastEffectsSpec()),
            modifier = Modifier.fillMaxSize(),
        ) {
            Box(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.scrim.copy(alpha = 0.32f)), contentAlignment = Alignment.Center) {
                LoadingIndicator(Modifier.size(56.dp))
            }
        }
        if (reframed && !private) {
            // Reframed: a dark see-through label, bottom left, legible on any photo, with the
            // Reframe tool's icon in the photo's own vivid colour (white for a grey photo).
            val iconColor by produceState<Color?>(null, scene, thumbnail) {
                val image = thumbnail ?: return@produceState
                value = withContext(Dispatchers.IO) { TileImages.colorOf(scene, image) }?.let { Color(it) }
            }
            Surface(
                color = Color.Black.copy(alpha = 0.62f),
                contentColor = Color.White,
                shape = CircleShape,
                modifier = Modifier.align(Alignment.BottomStart).padding(8.dp),
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                    modifier = Modifier.heightIn(min = 28.dp).padding(start = 8.dp, end = 12.dp),  // grows with large text
                ) {
                    Icon(
                        painterResource(R.drawable.ic_reframe), contentDescription = null,
                        tint = iconColor ?: Color.White, modifier = Modifier.size(16.dp),
                    )
                    Text("Reframed", style = MaterialTheme.typography.labelLargeEmphasized)
                }
            }
        }
        badge?.let {
            // Which screen it's on: a full-shape label (chip/badge shape token) with its icon.
            Surface(
                color = MaterialTheme.colorScheme.primaryContainer,
                contentColor = MaterialTheme.colorScheme.onPrimaryContainer,
                shape = CircleShape,
                modifier = Modifier.align(Alignment.TopStart).padding(8.dp),
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                    modifier = Modifier.heightIn(min = 28.dp).padding(start = 8.dp, end = 12.dp),  // grows with large text
                ) {
                    Icon(painterResource(if (isHome) R.drawable.ic_home else R.drawable.ic_lock), contentDescription = null, modifier = Modifier.size(16.dp))
                    Text(it, style = MaterialTheme.typography.labelLargeEmphasized)
                }
            }
        }
    }
    // Selection mark, top right, while selecting: a ring on the surface colour (legible over
    // any photo) that fills with primary and springs a check in when selected.
    androidx.compose.animation.AnimatedVisibility(
        visible = selecting,
        enter = androidx.compose.animation.scaleIn(MaterialTheme.motionScheme.fastSpatialSpec()) +
            androidx.compose.animation.fadeIn(MaterialTheme.motionScheme.fastEffectsSpec()),
        exit = androidx.compose.animation.scaleOut(MaterialTheme.motionScheme.fastSpatialSpec()) +
            androidx.compose.animation.fadeOut(MaterialTheme.motionScheme.fastEffectsSpec()),
        modifier = Modifier.align(Alignment.TopEnd).padding(8.dp),
    ) {
        val colors = MaterialTheme.colorScheme
        val fill by androidx.compose.animation.animateColorAsState(
            if (selected) colors.primary else colors.surface.copy(alpha = 0.7f), MaterialTheme.motionScheme.fastEffectsSpec(), label = "markFill",
        )
        val ring by androidx.compose.animation.animateColorAsState(
            if (selected) colors.primary else colors.onSurface, MaterialTheme.motionScheme.fastEffectsSpec(), label = "markRing",
        )
        Box(
            Modifier.size(28.dp).background(fill, CircleShape).border(2.dp, ring, CircleShape),
            contentAlignment = Alignment.Center,
        ) {
            androidx.compose.animation.AnimatedVisibility(
                visible = selected,
                enter = androidx.compose.animation.scaleIn(MaterialTheme.motionScheme.fastSpatialSpec()),
                exit = androidx.compose.animation.scaleOut(MaterialTheme.motionScheme.fastSpatialSpec()) +
                    androidx.compose.animation.fadeOut(MaterialTheme.motionScheme.fastEffectsSpec()),
            ) {
                Icon(painterResource(R.drawable.ic_check), contentDescription = null, tint = colors.onPrimary, modifier = Modifier.size(18.dp))
            }
        }
    }
    }
}

/** The scene being generated: its photo dimmed, with progress (§6.2). */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun GeneratingTile(photo: File?, progress: Progress, onCancel: () -> Unit) {
    val aspect = screenAspect()
    val context = LocalContext.current
    val image by produceState<ImageBitmap?>(null, photo) {
        value = photo?.let { p -> withContext(Dispatchers.IO) { cropAtSize(p, null, aspect, 0f, 0f, TileImages.tileLong(context))?.asImageBitmap() } }
    }
    // Tonal rather than white on a black scrim: the photo is faded into the container colour
    // (a fifth of its strength), so the on-surface label and the primary indicators keep
    // their contrast over any photo, in light and dark theme.
    Surface(
        color = MaterialTheme.colorScheme.surfaceContainerHighest,
        shape = RoundedCornerShape(ShapeExtraLarge),
        modifier = Modifier.fillMaxWidth().aspectRatio(aspect),
    ) {
    Box {
        image?.let {
            Image(it, contentDescription = null, contentScale = ContentScale.Crop, alpha = 0.2f, modifier = Modifier.fillMaxSize())
        }
        Column(
            Modifier.align(Alignment.Center).padding(12.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            LoadingIndicator(Modifier.size(56.dp))
            Text(
                progress.label,
                style = MaterialTheme.typography.labelLargeEmphasized,
                textAlign = TextAlign.Center,
                modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
            )
            val shown by animateFloatAsState(progress.fraction, MaterialTheme.motionScheme.defaultEffectsSpec(), label = "progress")
            LinearWavyProgressIndicator(progress = { shown }, modifier = Modifier.fillMaxWidth(0.8f))
        }
        FilledTonalButton(onClick = onCancel, modifier = Modifier.align(Alignment.BottomCenter).padding(bottom = 12.dp)) {
            Text("Cancel")
        }
    }
    }
}

/** Generation progress for the UI: a plain-language stage and the overall fraction. */
data class Progress(val label: String, val fraction: Float)

/**
 * Folds one of the generator's status lines into the progress, which only moves forward.
 * The generator reports two things at once: the patch runs and, in the background, the
 * loading of later stages ("depth_decoder: loading"); taken as they come, the text jumped
 * back and forth. Plain words only (no stage names in the UI, §3.4).
 */
fun Progress?.advance(text: String): Progress {
    val next = progressOf(text) ?: return this ?: Progress("Getting ready", 0f)
    return if (this == null || next.fraction >= fraction) next else this
}

private fun progressOf(text: String): Progress? {
    fun fractionOf(prefix: String): Float? = Regex("""^$prefix (\d+)/(\d+)""").find(text)?.let {
        val (a, b) = it.destructured
        a.toFloat() / b.toFloat().coerceAtLeast(1f)
    }
    val depth = "Understanding depth"
    val build = "Building the scene"
    val finish = "Finishing touches"
    fractionOf("depth_tta")?.let { return Progress(depth, 0.05f + 0.30f * it) }  // Steadier depth's mirrored pass
    fractionOf("patch_vit")?.let { return Progress(depth, 0.05f + 0.65f * it) }
    fractionOf("depth_tail")?.let { return Progress(depth, 0.75f + 0.08f * it) }
    val done = Regex("""^(\w+): [\d.,]+ s$""").find(text)?.groupValues?.get(1)
    return when {
        text.endsWith(": loading") -> null  // background loads say nothing about progress
        done != null -> when (done) {
            "preprocess", "patching" -> Progress("Getting ready", 0.04f)
            "patch_vit", "wait_image_vit" -> Progress(depth, 0.70f)
            "image_vit", "wait_decoders" -> Progress(depth, 0.72f)
            "depth_decoder" -> Progress(depth, 0.75f)
            "depth_tail" -> Progress(depth, 0.83f)
            "gaussian_decoder" -> Progress(build, 0.87f)
            "compose" -> Progress(build, 0.89f)
            "pack" -> Progress(build, 0.90f)
            else -> null
        }
        text.startsWith("Finding") -> Progress(finish, 0.91f)
        text.startsWith("Choosing") -> Progress(finish, 0.94f)
        text.startsWith("Fitting") -> Progress(finish, 0.97f)
        text == "Starting" -> Progress("Getting ready", 0.01f)
        else -> null
    }
}

/** No scenes yet (§6.2): one clear action. */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun EmptyLibrary(onPick: () -> Unit, modifier: Modifier = Modifier) {
    val resolver = LocalContext.current.contentResolver
    val reduceMotion = remember { Settings.Global.getFloat(resolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) == 0f }
    val spin = rememberInfiniteTransition(label = "shapes")
    val angle by spin.animateFloat(0f, 360f, infiniteRepeatable(tween(40_000, easing = LinearEasing), RepeatMode.Restart), label = "angle")
    val a = if (reduceMotion) 0f else angle
    Column(
        modifier.fillMaxSize().padding(32.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        Box(Modifier.size(200.dp)) {
            Box(
                Modifier.size(120.dp).offset(0.dp, 10.dp).rotate(a)
                    .clip(MaterialShapes.Cookie9Sided.toShape()).background(MaterialTheme.colorScheme.primaryContainer),
            )
            Box(
                Modifier.size(100.dp).offset(90.dp, 0.dp).rotate(-a * 1.5f)
                    .clip(MaterialShapes.Clover4Leaf.toShape()).background(MaterialTheme.colorScheme.tertiaryContainer),
            )
            Box(
                Modifier.size(110.dp).offset(50.dp, 85.dp).rotate(a * 0.8f)
                    .clip(MaterialShapes.Sunny.toShape()).background(MaterialTheme.colorScheme.secondaryContainer),
            )
        }
        Spacer(Modifier.height(32.dp))
        Text("Bring your photos to life", style = MaterialTheme.typography.headlineMediumEmphasized, textAlign = TextAlign.Center)
        Spacer(Modifier.height(8.dp))
        Text(
            "Pick a photo and it becomes a 3D scene that moves as you tilt your phone. It takes about a minute, on this phone.",
            style = MaterialTheme.typography.bodyLarge,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center,
        )
        Spacer(Modifier.height(24.dp))
        // Expressive medium button: height, padding, icon and label from the size tokens.
        val size = ButtonDefaults.MediumContainerHeight
        Button(
            onClick = onPick,
            modifier = Modifier.heightIn(min = size),
            contentPadding = ButtonDefaults.contentPaddingFor(size),
        ) {
            Icon(painterResource(R.drawable.ic_add), contentDescription = null, modifier = Modifier.size(ButtonDefaults.iconSizeFor(size)))
            Spacer(Modifier.size(ButtonDefaults.iconSpacingFor(size)))
            Text("Choose a photo", style = ButtonDefaults.textStyleFor(size))
        }
    }
}

/** Filled card (surfaceContainerHighest, medium shape): the screen's one action while the model is missing. */
@Composable
private fun ModelCard(onInstall: () -> Unit) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Install the model", style = MaterialTheme.typography.titleMedium)
            Text(
                "Scenes are generated on this phone with Apple's SHARP model (about 1.3 GB). Copy the model " +
                    "bundle folder to the phone (USB file transfer, Drive or Files), then pick that folder.",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Text(
                "Apple Machine Learning Research Model License: research use only.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(4.dp))
            Button(onClick = onInstall, modifier = Modifier.align(Alignment.End)) {
                Icon(painterResource(R.drawable.ic_download), contentDescription = null, modifier = Modifier.size(ButtonDefaults.IconSize))
                Spacer(Modifier.size(ButtonDefaults.IconSpacing))
                Text("Install model")
            }
        }
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun InstallCard(text: String, fraction: Float) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Text("Installing the model", style = MaterialTheme.typography.titleMedium)
            val shown by animateFloatAsState(fraction, MaterialTheme.motionScheme.defaultEffectsSpec(), label = "install")
            LinearWavyProgressIndicator(progress = { shown }, modifier = Modifier.fillMaxWidth())
            Text(
                "$text (${(fraction * 100).toInt()}%)",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
            )
        }
    }
}

/** MD3 corner tokens, as Dp so tile corners can spring between them. */
internal val ShapeLarge = 16.dp
internal val ShapeExtraLarge = 28.dp

/** Settings (§6.5): plain, grouped, Android 16 style. */
@OptIn(ExperimentalMaterial3Api::class, ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun SettingsScreen(
    options: Scenes.Options,
    onOptions: (Scenes.Options) -> Unit,
    shuffled: Int,
    sceneCount: Int,
    onPickShuffle: () -> Unit,
    missing: List<String>,
    installing: Pair<String, Float>?,
    busy: Boolean,
    onInstall: (Uri) -> Unit,
    onRemoveModel: () -> Unit,
    onShowIntro: () -> Unit,
    onStorage: () -> Unit,
    onBack: () -> Unit,
) {
    var confirmRemove by remember { mutableStateOf(false) }
    val context = LocalContext.current
    val version = remember {
        runCatching {
            val info = context.packageManager.getPackageInfo(context.packageName, 0)
            "Version ${info.versionName} (${info.longVersionCode})"
        }.getOrDefault("")
    }
    BackHandler(onBack = onBack)
    val folderPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri: Uri? ->
        uri?.let(onInstall)
    }
    // A large flexible top app bar that collapses on scroll, as in the library (one family of
    // bars across the app); the back button has its tooltip.
    val scroll = TopAppBarDefaults.exitUntilCollapsedScrollBehavior()
    Scaffold(
        modifier = Modifier.nestedScroll(scroll.nestedScrollConnection),
        topBar = {
            LargeFlexibleTopAppBar(
                title = { Text("Settings") },
                navigationIcon = { BarAction(R.drawable.ic_arrow_back, "Back", onClick = onBack) },
                scrollBehavior = scroll,
            )
        },
    ) { padding ->
        Box(Modifier.fillMaxSize().padding(padding), contentAlignment = Alignment.TopCenter) {
        // Readable width on tablets and unfolded foldables (MD3: cap content at 840 dp).
        Column(
            Modifier.widthIn(max = 840.dp).fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            GroupTitle("Wallpaper")
            SettingsGroup {
                OptionRow(0, 4, "Save battery while moving", "Draw moving frames at lower resolution. The still image stays sharp.", options.batterySaver) {
                    onOptions(options.copy(batterySaver = it))
                }
                OptionRow(1, 4, "Ignore small hand movements", "The scene only moves once you tilt the phone a little more.", options.steadyHands) {
                    onOptions(options.copy(steadyHands = it))
                }
                OptionRow(2, 4, "Reverse left-right motion", "Flip which way the scene moves when you tilt the phone sideways.", options.reverseX) {
                    onOptions(options.copy(reverseX = it))
                }
                OptionRow(3, 4, "Keep still in Battery Saver", "While Battery Saver is on, the scene stops moving with the phone, to save power.", options.stillInBatterySaver) {
                    onOptions(options.copy(stillInBatterySaver = it))
                }
            }
            SettingsGroup {
                InfoItem(0, 1, "Re-centring") {
                    Text("How quickly the scene settles back to its centre wherever you hold the phone.")
                    Spacer(Modifier.height(12.dp))
                    ChoiceButtons(listOf("Quick", "Normal", "Slow"), options.recentre, "Re-centring speed") {
                        onOptions(options.copy(recentre = it))
                    }
                }
            }
            SettingsGroup {
                val shuffling = options.shuffle != SceneShuffle.OFF
                InfoItem(0, if (shuffling) 2 else 1, "Shuffle scenes") {
                    Text("Show another of your scenes on the lock screen: each time you lock the phone, every hour or every day.")
                    Spacer(Modifier.height(12.dp))
                    ChoiceButtons(listOf("Off", "Each lock", "Hourly", "Daily"), options.shuffle, "Shuffle scenes") {
                        onOptions(options.copy(shuffle = it))
                    }
                }
                if (shuffling) {
                    androidx.compose.material3.SegmentedListItem(
                        onClick = onPickShuffle,
                        shapes = ListItemDefaults.segmentedShapes(1, 2),
                        colors = ListItemDefaults.segmentedColors(),
                        supportingContent = {
                            Text(
                                when {
                                    shuffled < 2 -> "Pick at least 2 scenes to shuffle"
                                    shuffled == sceneCount -> "All $sceneCount scenes"
                                    else -> "$shuffled of $sceneCount scenes"
                                },
                            )
                        },
                        trailingContent = { Icon(painterResource(R.drawable.ic_chevron_right), contentDescription = null) },
                    ) { Text("Scenes to shuffle") }
                }
            }
            Footnote("Changes apply the next time the wallpaper is shown.")
            var steadier by remember { mutableStateOf(Scenes.steadierDepth(context)) }
            GroupTitle("Creating scenes")
            SettingsGroup {
                OptionRow(0, 1, "Steadier depth", "Estimate depth from the photo and its mirror image, and average them: steadier depth as you tilt. Takes about 20 s longer.", steadier) {
                    steadier = it
                    Scenes.setSteadierDepth(context, it)
                }
            }
            Footnote("Applies to new scenes.")
            GroupTitle("Model")
            SettingsGroup {
                InfoItem(0, 1, "Apple SHARP") {
                    when {
                        installing != null -> {
                            val shown by animateFloatAsState(installing.second, MaterialTheme.motionScheme.defaultEffectsSpec(), label = "install")
                            Spacer(Modifier.height(4.dp))
                            LinearWavyProgressIndicator(progress = { shown }, modifier = Modifier.fillMaxWidth())
                            Spacer(Modifier.height(4.dp))
                            Text(installing.first, modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite })
                        }
                        missing.isNotEmpty() -> Text("Not installed")
                        else -> Text("Installed. Runs on this phone's GPU.")
                    }
                    Spacer(Modifier.height(12.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        FilledTonalButton(onClick = { folderPicker.launch(null) }, enabled = installing == null && !busy) {
                            Text(if (missing.isEmpty()) "Reinstall model" else "Install model")
                        }
                        if (missing.isEmpty()) {
                            TextButton(onClick = { confirmRemove = true }, enabled = installing == null && !busy) {
                                Text("Remove model")
                            }
                        }
                    }
                }
            }
            GroupTitle("Storage")
            SettingsGroup {
                val used by produceState<Long?>(null) {
                    value = withContext(Dispatchers.IO) { AppStorage.scan(context).total }
                }
                androidx.compose.material3.SegmentedListItem(
                    onClick = onStorage,
                    shapes = ListItemDefaults.segmentedShapes(0, 1),
                    colors = ListItemDefaults.segmentedColors(),
                    supportingContent = { Text(used?.let { "${AppStorage.format(it)} used" } ?: "Measuring\u2026") },
                    trailingContent = { Icon(painterResource(R.drawable.ic_chevron_right), contentDescription = null) },
                ) { Text("Storage used") }
            }
            var reframe by remember { mutableStateOf(Scenes.experimentalReframe(context)) }
            GroupTitle("Experimental")
            SettingsGroup {
                OptionRow(0, 1, "Reframe", "A tool in the editor to look at a scene from another angle, closer or further back. Still in development.", reframe) {
                    reframe = it
                    Scenes.setExperimentalReframe(context, it)
                }
            }
            Footnote("Reframed scenes keep their view, with a \u201cReframed\u201d label in the library. To change one back, turn Reframe on and use Reset.")
            GroupTitle("About")
            SettingsGroup {
                InfoItem(0, 4, "Spatial Wallpaper, research preview") {
                    if (version.isNotEmpty()) Text(version)
                    Text("Scenes are generated on this phone; nothing is uploaded.")
                }
                // A whole-row action rather than a zero-padding text button.
                androidx.compose.material3.SegmentedListItem(
                    onClick = onShowIntro,
                    shapes = ListItemDefaults.segmentedShapes(1, 4),
                    colors = ListItemDefaults.segmentedColors(),
                ) { Text("Show introduction") }
                InfoItem(2, 4, "Model") {
                    Text("Apple SHARP, under the Apple Machine Learning Research Model License (research use only).")
                }
                InfoItem(3, 4, "Font") {
                    Text("Google Sans Flex, under the SIL Open Font License 1.1.")
                }
            }
            Spacer(Modifier.height(24.dp))
        }
        }
    }
    if (confirmRemove) {
        AlertDialog(
            onDismissRequest = { confirmRemove = false },
            icon = { Icon(painterResource(R.drawable.ic_delete), contentDescription = null) },
            title = { Text("Remove the model?") },
            text = { Text("Frees about 1.3 GB. Your scenes and wallpapers keep working; creating new scenes needs the model again.") },
            confirmButton = { TextButton(onClick = { confirmRemove = false; onRemoveModel() }) { Text("Remove") } },
            dismissButton = { TextButton(onClick = { confirmRemove = false }) { Text("Cancel") } },
        )
    }
}

/**
 * Settings > Storage: how much the app takes on the phone, in groups (the app, the scene
 * model, its GPU cache, the scenes, other files), each with its files. The total is
 * Android's own count, so it matches the system's Settings.
 */
@OptIn(ExperimentalMaterial3Api::class, ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun StorageScreen(busy: Boolean, onBack: () -> Unit) {
    BackHandler(onBack = onBack)
    val context = LocalContext.current
    val scope = androidx.compose.runtime.rememberCoroutineScope()
    var scanKey by remember { androidx.compose.runtime.mutableIntStateOf(0) }
    val report by produceState<AppStorage.Report?>(null, scanKey) {
        value = withContext(Dispatchers.IO) { AppStorage.scan(context) }
    }
    var confirmClear by remember { mutableStateOf(false) }
    var clearing by remember { mutableStateOf(false) }
    val colors = MaterialTheme.colorScheme
    fun colorOf(kind: AppStorage.Kind) = when (kind) {
        AppStorage.Kind.MODEL -> colors.primary
        AppStorage.Kind.GPU_CACHE -> colors.tertiary
        AppStorage.Kind.SCENES -> colors.secondary
        AppStorage.Kind.APP -> colors.inversePrimary
        AppStorage.Kind.OTHER -> colors.outline
        AppStorage.Kind.SYSTEM -> colors.outlineVariant
    }
    val scroll = TopAppBarDefaults.exitUntilCollapsedScrollBehavior()
    Scaffold(
        modifier = Modifier.nestedScroll(scroll.nestedScrollConnection),
        topBar = {
            LargeFlexibleTopAppBar(
                title = { Text("Storage") },
                subtitle = { report?.let { Text("${AppStorage.format(it.total)} used") } },
                navigationIcon = { BarAction(R.drawable.ic_arrow_back, "Back", onClick = onBack) },
                scrollBehavior = scroll,
            )
        },
    ) { padding ->
        Box(Modifier.fillMaxSize().padding(padding), contentAlignment = Alignment.TopCenter) {
            val r = report
            if (r == null) {
                LoadingIndicator(Modifier.padding(top = 48.dp).size(56.dp))
                return@Box
            }
            Column(
                Modifier.widthIn(max = 840.dp).fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                // The share of each group, as one bar of coloured segments.
                Row(
                    Modifier.fillMaxWidth().padding(top = 8.dp, bottom = 8.dp).height(16.dp).clip(CircleShape),
                    horizontalArrangement = Arrangement.spacedBy(2.dp),
                ) {
                    r.groups.forEach { g ->
                        val share = g.bytes.toFloat() / r.total.coerceAtLeast(1)
                        if (share > 0.004f) Box(Modifier.weight(share).fillMaxHeight().background(colorOf(g.kind)))
                    }
                }
                SettingsGroup {
                    r.groups.forEachIndexed { i, g ->
                        StorageGroupItem(
                            group = g, index = i, count = r.groups.size, color = colorOf(g.kind),
                            onClear = if (g.kind == AppStorage.Kind.GPU_CACHE) ({ confirmClear = true }) else null,
                            clearEnabled = !busy && !clearing,
                        )
                    }
                }
                Footnote("Sizes as Android counts them (1 GB = 1000 MB).")
                Spacer(Modifier.height(24.dp))
            }
        }
    }
    if (confirmClear) {
        AlertDialog(
            onDismissRequest = { confirmClear = false },
            icon = { Icon(painterResource(R.drawable.ic_delete), contentDescription = null) },
            title = { Text("Clear the GPU cache?") },
            text = { Text("Your scenes and wallpapers aren't affected. The next scene you create takes a few minutes longer while the model is prepared again.") },
            confirmButton = {
                TextButton(onClick = {
                    confirmClear = false
                    clearing = true
                    scope.launch {
                        withContext(Dispatchers.IO) { runCatching { Scenes.gpuCache(context).deleteRecursively() } }
                        clearing = false
                        scanKey++
                    }
                }) { Text("Clear") }
            },
            dismissButton = { TextButton(onClick = { confirmClear = false }) { Text("Cancel") } },
        )
    }
}

/** One storage group: colour mark, name, what it is, size, and its files on demand. */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun StorageGroupItem(
    group: AppStorage.Group,
    index: Int,
    count: Int,
    color: androidx.compose.ui.graphics.Color,
    onClear: (() -> Unit)?,
    clearEnabled: Boolean,
) {
    var expanded by remember { mutableStateOf(false) }
    val (title, about) = when (group.kind) {
        AppStorage.Kind.APP -> "App" to "The app itself, with the model that paints beyond a photo’s edges for Reframe."
        AppStorage.Kind.MODEL -> "Scene model" to "Apple SHARP, which turns your photos into scenes. You can remove it in Settings; your scenes keep working."
        AppStorage.Kind.GPU_CACHE -> "GPU cache" to "The scene model prepared for this phone’s GPU, so creating a scene starts faster. Safe to clear."
        AppStorage.Kind.SCENES -> "Scenes" to "Each scene with its photo, a full copy for editing, and fits for other screens."
        AppStorage.Kind.OTHER -> "Other files" to "Logs, settings and leftovers."
        AppStorage.Kind.SYSTEM -> "System files" to "Counted by Android for this app, in places the app can’t look into."
    }
    val dateFormat = remember { DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT) }
    androidx.compose.material3.SegmentedListItem(
        shapes = ListItemDefaults.segmentedShapes(index, count),
        colors = ListItemDefaults.segmentedColors(),
        leadingContent = { Box(Modifier.size(12.dp).clip(CircleShape).background(color)) },
        trailingContent = { Text(AppStorage.format(group.bytes), style = MaterialTheme.typography.titleSmall) },
        supportingContent = {
            Column {
                Text(about)
                if (group.items.isNotEmpty() || onClear != null) {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 8.dp)) {
                        if (group.items.isNotEmpty()) {
                            val n = group.items.size
                            val noun = if (group.kind == AppStorage.Kind.SCENES) (if (n == 1) "scene" else "scenes") else (if (n == 1) "file" else "files")
                            FilledTonalButton(onClick = { expanded = !expanded }) {
                                Text(if (expanded) "Hide $noun" else "Show $n $noun")
                            }
                        }
                        if (onClear != null) TextButton(onClick = onClear, enabled = clearEnabled) { Text("Clear") }
                    }
                }
                androidx.compose.animation.AnimatedVisibility(expanded) {
                    Column(Modifier.padding(top = 8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        val shown = group.items.take(100)
                        shown.forEach { item ->
                            val name = if (group.kind == AppStorage.Kind.SCENES) {
                                AppStorage.createdAt(File(item.name))?.let { dateFormat.format(Date(it)) } ?: item.name
                            } else item.name
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(name, style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f), maxLines = 2)
                                Spacer(Modifier.width(12.dp))
                                Text(AppStorage.format(item.bytes), style = MaterialTheme.typography.bodySmall)
                            }
                        }
                        if (group.items.size > shown.size) {
                            Text("and ${group.items.size - shown.size} more", style = MaterialTheme.typography.bodySmall)
                        }
                    }
                }
            }
        },
    ) { Text(title) }
}

/**
 * Settings > Shuffle scenes > Scenes to shuffle: the library's tiles, all in selection mode;
 * a tap puts a scene in or out of the shuffle. Saved at once, like the other settings.
 */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun ShufflePicker(
    scenes: List<File>,
    current: File?,
    currentLock: File?,
    privateScenes: Set<String>,
    excluded: Set<String>,
    onExcluded: (Set<String>) -> Unit,
    onBack: () -> Unit,
) {
    BackHandler(onBack = onBack)
    val haptics = LocalHapticFeedback.current
    val names = scenes.map(Scenes::baseName)
    val shuffled = names.count { it !in excluded }
    val all = shuffled == names.size
    val scroll = TopAppBarDefaults.exitUntilCollapsedScrollBehavior()
    Scaffold(
        modifier = Modifier.nestedScroll(scroll.nestedScrollConnection),
        topBar = {
            LargeFlexibleTopAppBar(
                title = { Text("Scenes to shuffle") },
                subtitle = { Text(if (shuffled == 1) "1 scene" else "$shuffled scenes") },
                navigationIcon = { BarAction(R.drawable.ic_arrow_back, "Back", onClick = onBack) },
                actions = {
                    if (scenes.isNotEmpty()) {
                        if (all) BarAction(R.drawable.ic_close, "Clear selection") { onExcluded(names.toSet()) }
                        else BarAction(R.drawable.ic_select_all, "Select all") { onExcluded(excluded - names.toSet()) }
                    }
                },
                scrollBehavior = scroll,
            )
        },
    ) { padding ->
        LazyVerticalGrid(
            columns = GridCells.Adaptive(minSize = 150.dp),
            contentPadding = PaddingValues(
                start = 16.dp, end = 16.dp,
                top = padding.calculateTopPadding() + 8.dp,
                bottom = padding.calculateBottomPadding() + 24.dp,
            ),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
            modifier = Modifier.fillMaxSize(),
        ) {
            item(span = { GridItemSpan(maxLineSpan) }) {
                Text(
                    if (scenes.isEmpty()) "No scenes yet. Scenes you create join the shuffle by themselves."
                    else if (shuffled < 2) "Pick at least 2 scenes. They take turns on the lock screen; new scenes join by themselves."
                    else "The scenes you pick take turns on the lock screen. New scenes join by themselves.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.padding(start = 4.dp, end = 4.dp, bottom = 8.dp),
                )
            }
            items(scenes, key = { it.path to it.lastModified() }) { scene ->
                val name = Scenes.baseName(scene)
                val toggle = {
                    haptics.performHapticFeedback(HapticFeedbackType.SegmentTick)
                    onExcluded(if (name in excluded) excluded - name else excluded + name)
                }
                SceneTile(
                    scene, isHome = scene == current, isLock = scene == currentLock,
                    selecting = true, selected = name !in excluded,
                    opening = false,
                    private = Scenes.isPrivate(scene, privateScenes),
                    onOpen = toggle,
                    onLongPress = toggle,
                )
            }
        }
    }
}

/**
 * One choice from a few, as a connected button group (MD3 Expressive's replacement for
 * segmented buttons), each button read as a radio button.
 */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun ChoiceButtons(labels: List<String>, chosen: Int, description: String, onChoose: (Int) -> Unit) {
    val haptics = LocalHapticFeedback.current
    Row(
        Modifier.fillMaxWidth().semantics { contentDescription = description },
        horizontalArrangement = Arrangement.spacedBy(androidx.compose.material3.ButtonGroupDefaults.ConnectedSpaceBetween),
    ) {
        labels.forEachIndexed { i, label ->
            androidx.compose.material3.ToggleButton(
                checked = chosen == i,
                onCheckedChange = {
                    if (chosen != i) haptics.performHapticFeedback(HapticFeedbackType.SegmentTick)
                    onChoose(i)
                },
                shapes = when (i) {
                    0 -> androidx.compose.material3.ButtonGroupDefaults.connectedLeadingButtonShapes()
                    labels.lastIndex -> androidx.compose.material3.ButtonGroupDefaults.connectedTrailingButtonShapes()
                    else -> androidx.compose.material3.ButtonGroupDefaults.connectedMiddleButtonShapes()
                },
                modifier = Modifier.weight(1f).semantics { role = Role.RadioButton },
            ) { Text(label, maxLines = 1) }
        }
    }
}

/** A list subheader: title small in primary. */
@Composable
private fun GroupTitle(text: String) {
    Text(
        text,
        style = MaterialTheme.typography.titleSmall,
        color = MaterialTheme.colorScheme.primary,
        modifier = Modifier.padding(start = 16.dp, top = 16.dp, bottom = 4.dp),
    )
}

/** A note under a group, in the supporting-text style. */
@Composable
private fun Footnote(text: String) {
    Text(
        text,
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.padding(horizontal = 16.dp),
    )
}

/**
 * One group of MD3 Expressive segmented list items (Android 16 Settings): items in their own
 * containers, the outer corners large and the inner ones small, the segmented gap between.
 */
@Composable
private fun SettingsGroup(content: @Composable androidx.compose.foundation.layout.ColumnScope.() -> Unit) {
    Column(verticalArrangement = Arrangement.spacedBy(ListItemDefaults.SegmentedGap), content = content)
}

/** A segmented item that shows information (and may hold its own controls), not an action. */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun InfoItem(index: Int, count: Int, title: String, supporting: @Composable androidx.compose.foundation.layout.ColumnScope.() -> Unit) {
    androidx.compose.material3.SegmentedListItem(
        shapes = ListItemDefaults.segmentedShapes(index, count),
        colors = ListItemDefaults.segmentedColors(),
        supportingContent = { Column(content = supporting) },
    ) { Text(title) }
}

/**
 * A switch setting: the whole segmented item toggles (TalkBack reads title, explanation and
 * state together), with the switch as its trailing content.
 */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun OptionRow(index: Int, count: Int, title: String, body: String, checked: Boolean, onChecked: (Boolean) -> Unit) {
    val haptics = LocalHapticFeedback.current
    androidx.compose.material3.SegmentedListItem(
        checked = checked,
        onCheckedChange = {
            haptics.performHapticFeedback(if (it) HapticFeedbackType.ToggleOn else HapticFeedbackType.ToggleOff)
            onChecked(it)
        },
        shapes = ListItemDefaults.segmentedShapes(index, count),
        colors = ListItemDefaults.segmentedColors(),
        supportingContent = { Text(body) },
        trailingContent = {
            Switch(
                checked = checked,
                onCheckedChange = null,
                thumbContent = if (checked) {
                    { Icon(painterResource(R.drawable.ic_check), contentDescription = null, modifier = Modifier.size(16.dp)) }
                } else null,
            )
        },
    ) { Text(title) }
}

/**
 * Scene images: library tiles, and the editor's full-resolution photo. Keyed by file and
 * modification time: a refit changes both.
 */
object TileImages {
    // Tiles at screen resolution are about 2.5 MB each: cache by size, not count.
    private val cache = object : android.util.LruCache<String, ImageBitmap>(64 * 1024 * 1024) {
        override fun sizeOf(key: String, value: ImageBitmap) = value.width * value.height * 4
    }
    private fun key(scene: File) = "${scene.path}@${scene.lastModified()}"

    fun cached(scene: File): ImageBitmap? = cache.get(key(scene))

    /** Frees every cached image (the app went to the background). */
    fun clear() {
        cache.evictAll()
        full.evictAll()
    }

    // Full-resolution versions for the editor's back gesture (screen sized, about 10 MB each).
    private val full = android.util.LruCache<String, ImageBitmap>(2)

    fun cachedFull(scene: File): ImageBitmap? = full.get(key(scene))

    /**
     * Loads (blocking) and caches the editor's photo: the tile's crop at screen resolution
     * (`screenLong` px on its long side), as a hardware bitmap so its first draw doesn't stall.
     */
    fun loadFull(context: Context, scene: File, aspect: Float, screenLong: Int): ImageBitmap? {
        cachedFull(scene)?.let { return it }
        val photo = Scenes.photoOf(context, scene) ?: return null
        val settings = Scenes.settings(context, scene)
        val image = cropAtSize(photo, scene, aspect, settings.frameX, settings.frameY, screenLong)?.asImageBitmap() ?: return null
        full.put(key(scene), image)
        return image
    }

    /**
     * Loads (blocking) and caches the tile image at the size a tile shows it: half the
     * screen's height on its long side (two columns of screen-shaped tiles), so it is never
     * enlarged. It was decoded at 640 px, a portrait crop of a landscape photo about
     * 207 x 466 px stretched over a 490 x 1100 px tile: visibly pixelated.
     */
    fun load(context: Context, scene: File, aspect: Float): ImageBitmap? {
        cached(scene)?.let { return it }
        val photo = Scenes.photoOf(context, scene) ?: return null
        val settings = Scenes.settings(context, scene)
        val image = cropAtSize(photo, scene, aspect, settings.frameX, settings.frameY, tileLong(context))?.asImageBitmap()
            ?: return null
        cache.put(key(scene), image)
        android.util.Log.d("SpatialApp", "tile ${scene.name}: ${image.width}x${image.height}")
        return image
    }

    // Each tile image's vivid colour (see vividColor), worked out once; 0 = it has none.
    private val colors = android.util.LruCache<String, Int>(256)

    /**
     * The tile image's vivid colour, or null (a grey photo). Blocking: the hardware bitmap is
     * copied back and shrunk to 32 px across first.
     */
    fun colorOf(scene: File, image: ImageBitmap): Int? {
        val k = key(scene)
        colors.get(k)?.let { return it.takeIf { c -> c != 0 } }
        val c = runCatching {
            val soft = image.asAndroidBitmap().copy(Bitmap.Config.ARGB_8888, false)
            val w = 32
            val h = maxOf(1, w * soft.height / soft.width)
            val small = Bitmap.createScaledBitmap(soft, w, h, true)
            val pixels = IntArray(w * h).also { small.getPixels(it, 0, w, 0, 0, w, h) }
            if (small !== soft) small.recycle()
            soft.recycle()
            vividColor(pixels)
        }.getOrNull()
        colors.put(k, c ?: 0)
        return c
    }

    /** A tile's long side in px: half the screen's long side (two columns), plus margin. */
    fun tileLong(context: Context): Int {
        val b = context.getSystemService(android.view.WindowManager::class.java).maximumWindowMetrics.bounds
        return (maxOf(b.width(), b.height()) * 0.55f).toInt()
    }
}

/**
 * `photo` cropped to `aspect` (width / height) around the framing offset (frameX, frameY,
 * in the scene's source px; `scene` null = centred), exactly `longPx` on its long side
 * (or less if the photo is smaller). Decoded at the coarsest sampling that keeps the
 * crop at least that large, then scaled down with filtering; a hardware bitmap. Blocking.
 */
fun cropAtSize(photo: File, scene: File?, aspect: Float, frameX: Float, frameY: Float, longPx: Int): Bitmap? {
    val bitmap = runCatching {
        android.graphics.ImageDecoder.decodeBitmap(android.graphics.ImageDecoder.createSource(photo)) { decoder, info, _ ->
            val w = info.size.width.toFloat()
            val h = info.size.height.toFloat()
            val cropLong = maxOf(minOf(w, h * aspect), minOf(h, w / aspect))
            decoder.setTargetSampleSize(maxOf(1, (cropLong / longPx).toInt()))
            decoder.allocator = android.graphics.ImageDecoder.ALLOCATOR_SOFTWARE
        }
    }.getOrNull() ?: return null
    // The 3D view is SDR: show the photo's SDR image too, without an Ultra HDR gain map.
    if (bitmap.hasGainmap()) bitmap.gainmap = null
    // Framing offsets are in the scene's (full photo) pixels.
    val sourceW = scene?.let { runCatching { readSceneGeometry(it).width.toFloat() }.getOrNull() } ?: bitmap.width.toFloat()
    val k = bitmap.width / sourceW
    var cropped = crop(bitmap, aspect, frameX * k, frameY * k)
    val long = maxOf(cropped.width, cropped.height)
    if (long > longPx) {
        val s = longPx.toFloat() / long
        cropped = Bitmap.createScaledBitmap(cropped, (cropped.width * s).roundToInt().coerceAtLeast(1), (cropped.height * s).roundToInt().coerceAtLeast(1), true)
    }
    return cropped.copy(Bitmap.Config.HARDWARE, false) ?: cropped
}

/** The largest `aspect` (width / height) window of `photo`, centred and shifted by (dx, dy) px. */
private fun crop(photo: Bitmap, aspect: Float, dx: Float, dy: Float): Bitmap {
    val w = minOf(photo.width.toFloat(), photo.height * aspect)
    val h = minOf(photo.height.toFloat(), photo.width / aspect)
    val x = (photo.width / 2f + dx - w / 2f).coerceIn(0f, photo.width - w)
    val y = (photo.height / 2f + dy - h / 2f).coerceIn(0f, photo.height - h)
    return Bitmap.createBitmap(photo, x.roundToInt(), y.roundToInt(), w.roundToInt().coerceAtMost(photo.width), h.roundToInt().coerceAtMost(photo.height))
}
