package dev.spatialwallpaper.wallpaper

import android.content.Context
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * A small persistent log of the wallpaper's lifecycle and recovery events (engine
 * visibility, lock-screen gating, renderer failures), kept across hours where logcat
 * keeps minutes: a frozen wallpaper reported "sometimes, during the day" left no trace.
 * Read with: adb shell cat /sdcard/Android/data/dev.spatialwallpaper.wallpaper/files/events.log
 * About 256 KB, then the older half moves to events.1.log.
 */
object EventLog {
    private const val MAX_BYTES = 256 * 1024
    private val time = SimpleDateFormat("MM-dd HH:mm:ss.SSS", Locale.ROOT)

    @Synchronized
    fun add(context: Context, text: String) {
        runCatching {
            val dir = context.getExternalFilesDir(null) ?: return
            val file = File(dir, "events.log")
            if (file.length() > MAX_BYTES) file.renameTo(File(dir, "events.1.log"))
            file.appendText("${time.format(Date())} $text\n")
        }
    }
}
