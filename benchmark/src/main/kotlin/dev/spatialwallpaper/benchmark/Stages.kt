package dev.spatialwallpaper.benchmark

/** Input sizes (in floats) of each exported SHARP stage; mirrors spconv/stages.py. */
object Stages {
    private const val VIT = 3 * 384 * 384
    private const val TOKENS = 1024 * 24 * 24
    private const val IMG = 1536 * 1536

    val inputs: Map<String, List<Int>> = mapOf(
        "patch_vit" to listOf(VIT),
        "image_vit" to listOf(VIT),
        "depth_decoder" to listOf(35 * TOKENS, 25 * TOKENS, 25 * TOKENS, TOKENS),
        // One 208x208 window of the 768 grid (192 tile + 8 px halo): decoder state at
        // 384 scale, merged latent at 96 scale.
        "depth_tail" to listOf(256 * 104 * 104, 1024 * 26 * 26),
        "gaussian_decoder" to listOf(
            3 * IMG,
            2 * IMG,
            1,
            1024 * 96 * 96,
            256 * 384 * 384,
            512 * 192 * 192,
            1024 * 96 * 96,
            1024 * 48 * 48,
        ),
        // Base values + deltas -> metric Gaussians [1179648, 13]; weightless, CPU.
        "compose" to listOf(3 * IMG, 2 * IMG, 1, 28 * 768 * 768, 2),
    )

    /**
     * Output read back after each run. run() can return before the GPU finishes, so
     * reading forces the wait; this picks each stage's smallest output.
     */
    val syncOutput: Map<String, Int> = mapOf("depth_decoder" to 5)

    /** How often the app calls the stage per photo. */
    val callsPerPhoto: Map<String, Int> = mapOf("patch_vit" to 35, "depth_tail" to 16)

    /**
     * Inputs larger than this aren't filled from Kotlin: a 600 MB FloatArray would
     * exhaust the Java heap, and kernel timing doesn't depend on the values.
     */
    const val MAX_FILLED_FLOATS = 16 * 1024 * 1024
}
