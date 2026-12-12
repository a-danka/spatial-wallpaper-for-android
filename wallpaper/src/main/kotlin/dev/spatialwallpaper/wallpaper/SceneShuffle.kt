package dev.spatialwallpaper.wallpaper

import java.time.Instant
import java.time.ZoneId
import kotlin.random.Random

/**
 * Scene shuffle (as iOS's Photo Shuffle with spatial scenes): the lock screen moves on to
 * another scene from the library each time the phone locks, hourly or daily. The change
 * is made when the screen turns off, so the new scene is loaded and drawn before it is
 * next seen (see SpatialWallpaperService).
 *
 * The order is a shuffled deck: every scene is shown once before any repeats, and the
 * scene on screen is never picked again straight away.
 */
object SceneShuffle {
    const val OFF = 0
    const val EACH_LOCK = 1
    const val HOURLY = 2
    const val DAILY = 3

    private const val HOUR_MS = 60 * 60 * 1000L

    /**
     * Whether the scene is due to change at `now`, last changed at `last` (ms; 0 = never):
     * each lock always; hourly once an hour has passed; daily once the calendar day in
     * `zone` has changed (a new scene each morning, not 24 h after the last one).
     */
    fun isDue(mode: Int, last: Long, now: Long, zone: ZoneId = ZoneId.systemDefault()): Boolean = when (mode) {
        EACH_LOCK -> true
        HOURLY -> last <= 0L || now - last >= HOUR_MS || now < last
        DAILY -> last <= 0L || Instant.ofEpochMilli(now).atZone(zone).toLocalDate() != Instant.ofEpochMilli(last).atZone(zone).toLocalDate()
        else -> false
    }

    /**
     * The next scene from the deck, and the deck left after it. `scenes` is the library
     * (base names), `current` the scene on screen, `deck` the names not yet shown this
     * round. Null when there is nothing else to show (fewer than two scenes).
     */
    fun next(scenes: List<String>, current: String?, deck: Set<String>, random: Random = Random): Pair<String, Set<String>>? {
        if (scenes.none { it != current }) return null
        // Names deleted from the library drop out; a round with nothing but the current
        // scene left starts a new one (the current scene stays in it, for later).
        var round = scenes.filter { it in deck }
        if (round.none { it != current }) round = scenes
        val candidates = round.filter { it != current }
        val pick = candidates[random.nextInt(candidates.size)]
        return pick to (round.toSet() - pick)
    }
}
