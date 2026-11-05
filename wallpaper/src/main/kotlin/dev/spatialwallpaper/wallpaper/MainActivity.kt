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
import androidx.compose.foundation.Image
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
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExtendedFloatingActionButton
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.LargeTopAppBar
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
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
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.nestedscroll.nestedScroll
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
    private var missing by mutableStateOf<List<String>>(emptyList())
    private var progress by mutableStateOf<String?>(null)  // non-null while generating
    private var lastMessage by mutableStateOf<String?>(null)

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
        setContent {
            SpatialTheme {
                App(
                    scenes = scenes,
                    current = current,
                    missing = missing,
                    progress = progress,
                    lastMessage = lastMessage,
                    onPicked = ::startGeneration,
                    onSet = ::applyScene,
                    onDelete = { Scenes.delete(this, it); refresh() },
                )
            }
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
private fun SpatialTheme(content: @Composable () -> Unit) {
    val context = LocalContext.current
    val colors = if (isSystemInDarkTheme()) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)
    MaterialTheme(colorScheme = colors, content = content)
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun App(
    scenes: List<File>,
    current: File?,
    missing: List<String>,
    progress: String?,
    lastMessage: String?,
    onPicked: (Uri) -> Unit,
    onSet: (File) -> Unit,
    onDelete: (File) -> Unit,
) {
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri: Uri? ->
        uri?.let(onPicked)
    }
    var toDelete by remember { mutableStateOf<File?>(null) }
    val scroll = TopAppBarDefaults.exitUntilCollapsedScrollBehavior()
    val canGenerate = missing.isEmpty() && progress == null

    Scaffold(
        modifier = Modifier.nestedScroll(scroll.nestedScrollConnection),
        topBar = { LargeTopAppBar(title = { Text("Spatial Wallpaper") }, scrollBehavior = scroll) },
        floatingActionButton = {
            if (canGenerate) {
                ExtendedFloatingActionButton(
                    onClick = { picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
                    icon = {},
                    text = { Text("New scene") },
                )
            }
        },
    ) { padding ->
        LazyVerticalGrid(
            columns = GridCells.Fixed(2),
            contentPadding = PaddingValues(
                start = 16.dp, end = 16.dp,
                top = padding.calculateTopPadding() + 8.dp,
                bottom = padding.calculateBottomPadding() + 96.dp,
            ),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
            modifier = Modifier.fillMaxSize(),
        ) {
            if (missing.isNotEmpty()) {
                item(span = { GridItemSpan(2) }) {
                    InfoCard(
                        "Model not installed",
                        "Missing: ${missing.joinToString()}. Install the bundle with tools/app/install_models.sh (adb).",
                    )
                }
            }
            if (progress != null) {
                item(span = { GridItemSpan(2) }) { ProgressCard(progress) }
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
            items(scenes, key = { it.path }) { scene ->
                SceneCard(
                    scene = scene,
                    isCurrent = scene == current,
                    busy = progress != null,
                    onSet = { onSet(scene) },
                    onDelete = { toDelete = scene },
                )
            }
            item(span = { GridItemSpan(2) }) {
                Text(
                    "Model: Apple SHARP, under the Apple Machine Learning Research Model License (research use only). " +
                        "Scenes are generated on this phone; nothing is uploaded.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.padding(top = 8.dp),
                )
            }
        }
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
private fun ProgressCard(text: String) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.secondaryContainer),
    ) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Creating scene", style = MaterialTheme.typography.titleMedium)
            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
            Text(text, style = MaterialTheme.typography.bodyMedium)
            Text(
                "You can leave the app; progress continues in the notification.",
                style = MaterialTheme.typography.bodySmall,
            )
        }
    }
}

@Composable
private fun SceneCard(scene: File, isCurrent: Boolean, busy: Boolean, onSet: () -> Unit, onDelete: () -> Unit) {
    val context = LocalContext.current
    val thumbnail by produceState<ImageBitmap?>(null, scene) {
        value = withContext(Dispatchers.IO) { loadThumbnail(context, scene) }
    }
    Card(modifier = Modifier.fillMaxWidth()) {
        Box(Modifier.fillMaxWidth().aspectRatio(0.75f)) {
            thumbnail?.let {
                Image(it, contentDescription = "Scene photo", contentScale = ContentScale.Crop, modifier = Modifier.fillMaxSize())
            }
            if (isCurrent) {
                Surface(
                    color = MaterialTheme.colorScheme.primaryContainer,
                    shape = MaterialTheme.shapes.small,
                    modifier = Modifier.align(Alignment.TopStart).padding(8.dp),
                ) {
                    Text(
                        "Wallpaper",
                        style = MaterialTheme.typography.labelMedium,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                    )
                }
            }
        }
        Column(Modifier.padding(horizontal = 12.dp, vertical = 8.dp)) {
            Text(
                DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT).format(Date(scene.lastModified())),
                style = MaterialTheme.typography.bodySmall,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                FilledTonalButton(onClick = onSet, enabled = !busy) { Text("Set") }
                TextButton(onClick = onDelete, enabled = !isCurrent && !busy) { Text("Delete") }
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
