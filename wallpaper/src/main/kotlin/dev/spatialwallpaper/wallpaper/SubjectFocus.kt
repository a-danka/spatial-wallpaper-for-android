package dev.spatialwallpaper.wallpaper

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.util.Half
import android.util.Log
import com.google.android.gms.common.moduleinstall.ModuleInstall
import com.google.android.gms.common.moduleinstall.ModuleInstallRequest
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.common.MlKit
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.segmentation.subject.SubjectSegmentation
import com.google.mlkit.vision.segmentation.subject.SubjectSegmenterOptions
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.util.concurrent.TimeUnit

/**
 * Automatic focus on the photo's main subject (PLAN.md §5.3: "ML Kit Subject
 * Segmentation could auto-pick the focus"): segments the photo, then takes the depth
 * of the scene's splats inside the subject mask, as tap-to-focus does for a point
 * ([depthAt]): the 20th-percentile depth of the opaque ones, so the subject's front
 * surface, not what's behind it. Null when there is no clear subject.
 *
 * ML Kit's segmentation model comes through Google Play services and is downloaded on
 * first use. Blocking; call off the main thread.
 */
object SubjectFocus {
    private const val TAG = "SpatialSubject"
    private const val MASK_SIZE = 512  // longest side of the photo copy that gets segmented
    private const val MIN_CONFIDENCE = 0.5f
    private const val MIN_SUBJECT_FRACTION = 0.01f  // of the photo; less is not a subject

    fun focusOf(context: Context, photo: File, fullScene: File): Float? = runCatching {
        val mask = subjectMask(context, photo) ?: return null
        val scene = readSceneGeometry(fullScene)
        depthInMask(fullScene, scene, mask)
    }.onFailure { Log.w(TAG, "no subject focus", it) }.getOrNull()

    /** Foreground confidence per pixel of an upright copy of the photo. */
    private class Mask(val width: Int, val height: Int, val confidence: FloatArray) {
        fun at(u: Float, v: Float): Float {
            val x = (u * width).toInt()
            val y = (v * height).toInt()
            if (x !in 0 until width || y !in 0 until height) return 0f
            return confidence[y * width + x]
        }
    }

    private fun subjectMask(context: Context, photo: File): Mask? {
        // ML Kit initialises itself (a content provider) in the app's main process only;
        // generation runs in its own :generate process, where it must be done here.
        runCatching { MlKit.initialize(context.applicationContext) }  // throws if already done
        // Upright (ImageDecoder applies EXIF orientation), as SHARP saw the photo.
        val bitmap = ImageDecoder.decodeBitmap(ImageDecoder.createSource(photo)) { decoder, info, _ ->
            val longest = maxOf(info.size.width, info.size.height)
            decoder.setTargetSampleSize(maxOf(1, longest / MASK_SIZE))
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
        }.copy(Bitmap.Config.ARGB_8888, false)
        val segmenter = SubjectSegmentation.getClient(
            SubjectSegmenterOptions.Builder().enableForegroundConfidenceMask().build(),
        )
        try {
            // The model is an optional Play services module: fetch it if needed.
            val install = ModuleInstall.getClient(context)
            Tasks.await(install.installModules(ModuleInstallRequest.newBuilder().addApi(segmenter).build()), 60, TimeUnit.SECONDS)
            // installModules can return before the model is on the device; ML Kit then says
            // it is "waiting for the ... module to be downloaded". Retry for up to 30 s.
            val image = InputImage.fromBitmap(bitmap, 0)
            var attempt = 0
            val result = generateSequence {
                runCatching { Tasks.await(segmenter.process(image), 30, TimeUnit.SECONDS) }
            }.first { r ->
                val waiting = r.exceptionOrNull()?.message?.contains("downloaded", ignoreCase = true) == true
                if (waiting && attempt++ < 15) {
                    Log.i(TAG, "waiting for the segmentation model download")
                    Thread.sleep(2000)
                    false
                } else {
                    true
                }
            }.getOrThrow()
            val buffer = result.foregroundConfidenceMask ?: return null
            val confidence = FloatArray(bitmap.width * bitmap.height)
            buffer.rewind()
            buffer.get(confidence)
            val subject = confidence.count { it >= MIN_CONFIDENCE }
            Log.i(TAG, "subject covers %.1f%% of the photo".format(100f * subject / confidence.size))
            if (subject < MIN_SUBJECT_FRACTION * confidence.size) return null
            return Mask(bitmap.width, bitmap.height, confidence)
        } finally {
            segmenter.close()
            bitmap.recycle()
        }
    }

    // Lint HalfFloat: a false positive. Half.toFloat decodes the stored fp16 bits correctly.
    @android.annotation.SuppressLint("HalfFloat")
    private fun depthInMask(file: File, scene: SceneGeometry, mask: Mask): Float? {
        val depths = ArrayList<Float>()
        RandomAccessFile(file, "r").use { raf ->
            val buf = raf.channel.map(FileChannel.MapMode.READ_ONLY, 0, raf.length()).order(ByteOrder.LITTLE_ENDIAN)
            val count = buf.getInt(8)
            for (i in 0 until count) {
                val o = 64 + 32 * i
                val z = buf.getFloat(o + 8)
                if (z <= 0.01f) continue
                if (Half.toFloat(buf.getShort(o + 30)) < 0.3f) continue
                // Centre eye: OpenCV pinhole with the principal point at the image centre.
                val u = (scene.focalPx * buf.getFloat(o) / z + scene.width / 2f) / scene.width
                val v = (scene.focalPx * buf.getFloat(o + 4) / z + scene.height / 2f) / scene.height
                if (mask.at(u, v) >= MIN_CONFIDENCE) depths.add(z)
            }
        }
        if (depths.size < 100) return null
        depths.sort()
        return depths[(depths.size * 0.2f).toInt()]
    }
}
