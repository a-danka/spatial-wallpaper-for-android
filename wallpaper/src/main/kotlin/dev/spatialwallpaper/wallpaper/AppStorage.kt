package dev.spatialwallpaper.wallpaper

import android.content.Context
import java.io.File

/**
 * What the app keeps on the phone, grouped for Settings > Storage, and what a scene's files
 * are (the editor's Info). Blocking: walks the app's folders.
 */
object AppStorage {
    data class Item(val name: String, val bytes: Long)

    enum class Kind { APP, MODEL, GPU_CACHE, SCENES, OTHER, SYSTEM }

    data class Group(val kind: Kind, val bytes: Long, val items: List<Item>)

    /** The groups, largest first, and Android's own total for the app (null if unavailable). */
    data class Report(val groups: List<Group>, val androidTotal: Long?) {
        val total: Long get() = androidTotal ?: groups.sumOf { it.bytes }
    }

    fun scan(context: Context): Report {
        val groups = mutableListOf<Group>()
        val counted = mutableSetOf<String>()  // canonical paths already in a group
        fun files(root: File): List<File> =
            root.walkTopDown().filter { it.isFile }.toList().onEach { counted += it.canonicalPath }

        // The installed app: its APK and any splits.
        val info = context.applicationInfo
        val apks = (listOf(info.sourceDir) + info.splitSourceDirs.orEmpty()).map(::File).filter { it.isFile }
        groups += Group(Kind.APP, apks.sumOf { it.length() }, apks.map { Item(it.name, it.length()) })

        val external = context.getExternalFilesDir(null)
        val model = File(external, "models")
        groups += Group(Kind.MODEL, 0, files(model).map { Item(it.relativeTo(model).path, it.length()) }).sized()

        val gpu = Scenes.gpuCache(context)
        groups += Group(Kind.GPU_CACHE, 0, files(gpu).map { Item(it.relativeTo(gpu).path, it.length()) }).sized()

        // Scenes: each library scene with its companions and photo, as one item.
        val scenes = Scenes.library(context).map { scene ->
            val parts = sceneFiles(context, scene)
            parts.forEach { counted += it.file.canonicalPath }
            Item(Scenes.baseName(scene), parts.sumOf { it.file.length() })
        }.sortedByDescending { it.bytes }
        groups += Group(Kind.SCENES, scenes.sumOf { it.bytes }, scenes)

        // Everything else the app owns: logs, leftovers, settings, caches.
        val others = listOfNotNull(external, context.filesDir.parentFile, context.externalCacheDir)
            .flatMap { root ->
                root.walkTopDown().filter { it.isFile && it.canonicalPath !in counted }
                    .map { root to it }.toList()
            }
            .filter { (_, f) -> counted.add(f.canonicalPath) }
            .map { (root, f) -> Item(f.relativeTo(root).path, f.length()) }
            .sortedByDescending { it.bytes }
        groups += Group(Kind.OTHER, others.sumOf { it.bytes }, others)

        // What Android counts for the app, so the screen matches its Settings; the part this
        // app can't see (system-managed files) is shown as such.
        val androidTotal = runCatching {
            val stats = context.getSystemService(android.app.usage.StorageStatsManager::class.java)
                .queryStatsForPackage(android.os.storage.StorageManager.UUID_DEFAULT, context.packageName, android.os.Process.myUserHandle())
            stats.appBytes + stats.dataBytes
        }.getOrNull()
        val seen = groups.sumOf { it.bytes }
        if (androidTotal != null && androidTotal - seen > 1_000_000) {
            groups += Group(Kind.SYSTEM, androidTotal - seen, emptyList())
        }
        return Report(groups.filter { it.bytes > 0 }.sortedByDescending { it.bytes }, androidTotal)
    }

    private fun Group.sized() = copy(bytes = items.sumOf { it.bytes }, items = items.sortedByDescending { it.bytes })

    /** One of a scene's files, with what it is. */
    data class SceneFile(val file: File, val role: String)

    /** All of a scene's files: the scene, its unpruned copy, other fits, its settings and photo. */
    fun sceneFiles(context: Context, scene: File): List<SceneFile> {
        val base = Scenes.baseName(scene)
        val companions = Scenes.scenesDir(context).listFiles { f -> f.name.startsWith("$base.") }.orEmpty()
            .sortedByDescending { it.length() }
            .map { f ->
                val rest = f.name.removePrefix("$base.")
                SceneFile(f, when {
                    rest == "spscene" -> "Scene"
                    rest == "full.spscene" -> "Unpruned copy, for edits"
                    rest == "wide.spscene" -> "Reframe preview"
                    rest.startsWith("v") && rest.endsWith(".spscene") -> "Fit for a ${rest.removePrefix("v").removeSuffix(".spscene")} screen"
                    rest == "json" -> "Settings"
                    else -> "Other"
                })
            }
        val photo = Scenes.photoOf(context, scene)?.let { SceneFile(it, "Photo") }
        return companions + listOfNotNull(photo)
    }

    /** Splats in a .spscene file (64-byte header, 32 bytes each). */
    fun splatCount(scene: File): Long = ((scene.length() - 64) / 32).coerceAtLeast(0)

    /** When the scene was created: its photo was imported at the time in its name. */
    fun createdAt(scene: File): Long? = Scenes.baseName(scene).removePrefix("photo-").toLongOrNull()

    /** "1.3 GB", "452 MB", "12 KB": decimal units, as Android's Settings shows them. */
    fun format(bytes: Long): String = when {
        bytes >= 1_000_000_000 -> "%.1f GB".format(bytes / 1e9)
        bytes >= 10_000_000 -> "%.0f MB".format(bytes / 1e6)
        bytes >= 1_000_000 -> "%.1f MB".format(bytes / 1e6)
        bytes >= 1_000 -> "%.0f KB".format(bytes / 1e3)
        else -> "$bytes B"
    }
}
