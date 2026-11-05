package dev.spatialwallpaper.wallpaper

import android.content.Context
import android.net.Uri
import android.provider.DocumentsContract
import java.io.File
import java.security.MessageDigest
import org.json.JSONObject

/**
 * Installs a model bundle (`spconv bundle`: stage .tflite files, manifest.json,
 * LICENSE_MODEL) from a folder the user picks with the system folder picker, so the
 * app works without adb (PLAN.md §4.5). The folder can be anywhere the picker reaches:
 * Downloads after a USB copy, a Drive folder, an SD card.
 *
 * Every stage is copied to a .part file while hashing it, and checked against the
 * manifest's byte count and SHA-256 before it replaces the installed file, so a failed
 * or cancelled install leaves the previous model intact.
 */
object ModelInstaller {
    private const val FORMAT = 1
    private const val MODEL_ID = "sharp_2572gikvuh"

    class InstallException(message: String) : Exception(message)

    /** A file in the picked folder. */
    private class Entry(val uri: Uri, val size: Long)

    /**
     * Copies the bundle in `tree` into the app's model folder. `progress` gets a status
     * line and the fraction of bytes done. Blocking; run it off the main thread.
     */
    fun install(context: Context, tree: Uri, progress: (String, Float) -> Unit) {
        val files = listFolder(context, tree)
        val manifestEntry = files["manifest.json"] ?: throw InstallException("No manifest.json in that folder.")
        val manifest = JSONObject(readText(context, manifestEntry.uri))
        if (manifest.optInt("format") != FORMAT) throw InstallException("Unsupported bundle format ${manifest.optInt("format")}.")
        val model = manifest.getJSONObject("model")
        if (model.optString("id") != MODEL_ID) throw InstallException("This bundle is for another model (${model.optString("id")}).")

        val stages = manifest.getJSONArray("stages")
        val wanted = (0 until stages.length()).map { stages.getJSONObject(it) }
        val names = wanted.map { it.getString("name") }
        val missingStages = Scenes.STAGES.filter { it !in names }
        if (missingStages.isNotEmpty()) throw InstallException("The bundle has no ${missingStages.joinToString()} stage.")
        for (stage in wanted) {
            val entry = files[stage.getString("file")] ?: throw InstallException("${stage.getString("file")} is missing.")
            if (entry.size >= 0 && entry.size != stage.getLong("bytes")) {
                throw InstallException("${stage.getString("file")} has the wrong size: ${entry.size} instead of ${stage.getLong("bytes")} bytes.")
            }
        }
        if ("LICENSE_MODEL" !in files) throw InstallException("LICENSE_MODEL is missing: the bundle must carry the model licence.")

        val dir = Scenes.bundleDir(context)
        val total = wanted.sumOf { it.getLong("bytes") }.toFloat()
        var done = 0L
        val parts = mutableListOf<Pair<File, File>>()
        try {
            for (stage in wanted) {
                val name = stage.getString("file")
                val part = File(dir, "$name.part")
                val digest = MessageDigest.getInstance("SHA-256")
                val buffer = ByteArray(1 shl 20)
                context.contentResolver.openInputStream(files.getValue(name).uri)!!.use { input ->
                    part.outputStream().use { output ->
                        var lastReport = 0L
                        while (true) {
                            val n = input.read(buffer)
                            if (n < 0) break
                            digest.update(buffer, 0, n)
                            output.write(buffer, 0, n)
                            done += n
                            if (done - lastReport > 16 shl 20) {
                                lastReport = done
                                progress("Copying $name", done / total)
                            }
                        }
                    }
                }
                val sha = digest.digest().joinToString("") { "%02x".format(it) }
                if (part.length() != stage.getLong("bytes") || sha != stage.getString("sha256")) {
                    throw InstallException("$name is damaged (checksum mismatch). Copy the bundle again.")
                }
                parts += part to File(dir, name)
            }
            progress("Finishing", 1f)
            for ((part, target) in parts) {
                if (!part.renameTo(target)) throw InstallException("Could not install ${target.name}.")
            }
            for (name in listOf("manifest.json", "LICENSE_MODEL")) {
                context.contentResolver.openInputStream(files.getValue(name).uri)!!.use { input ->
                    File(dir, name).outputStream().use { input.copyTo(it) }
                }
            }
        } finally {
            parts.forEach { it.first.delete() }
            dir.listFiles { f -> f.name.endsWith(".part") }?.forEach { it.delete() }
        }
    }

    /** The picked folder's files by name (size -1 if the provider doesn't say). */
    private fun listFolder(context: Context, tree: Uri): Map<String, Entry> {
        val children = DocumentsContract.buildChildDocumentsUriUsingTree(tree, DocumentsContract.getTreeDocumentId(tree))
        val out = HashMap<String, Entry>()
        context.contentResolver.query(
            children,
            arrayOf(
                DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                DocumentsContract.Document.COLUMN_SIZE,
            ),
            null, null, null,
        )?.use { c ->
            while (c.moveToNext()) {
                val uri = DocumentsContract.buildDocumentUriUsingTree(tree, c.getString(0))
                out[c.getString(1)] = Entry(uri, if (c.isNull(2)) -1 else c.getLong(2))
            }
        }
        return out
    }

    private fun readText(context: Context, uri: Uri): String =
        context.contentResolver.openInputStream(uri)!!.use { it.readBytes().toString(Charsets.UTF_8) }
}
