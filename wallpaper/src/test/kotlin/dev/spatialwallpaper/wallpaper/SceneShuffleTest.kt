package dev.spatialwallpaper.wallpaper

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.time.LocalDateTime
import java.time.ZoneId
import kotlin.random.Random

/** When the shuffle moves on (SceneShuffle.isDue) and which scene comes next (SceneShuffle.next). */
class SceneShuffleTest {
    private val zone = ZoneId.of("Europe/Budapest")
    private fun at(text: String) = LocalDateTime.parse(text).atZone(zone).toInstant().toEpochMilli()

    @Test
    fun offIsNeverDue() {
        assertFalse(SceneShuffle.isDue(SceneShuffle.OFF, 0L, at("2026-12-12T10:00"), zone))
    }

    @Test
    fun eachLockIsAlwaysDue() {
        val now = at("2026-12-12T10:00")
        assertTrue(SceneShuffle.isDue(SceneShuffle.EACH_LOCK, now - 1000, now, zone))
    }

    @Test
    fun hourlyNeedsAnHour() {
        val last = at("2026-12-12T10:00")
        assertTrue(SceneShuffle.isDue(SceneShuffle.HOURLY, 0L, last, zone))
        assertFalse(SceneShuffle.isDue(SceneShuffle.HOURLY, last, at("2026-12-12T10:59"), zone))
        assertTrue(SceneShuffle.isDue(SceneShuffle.HOURLY, last, at("2026-12-12T11:00"), zone))
        assertTrue("clock set back", SceneShuffle.isDue(SceneShuffle.HOURLY, last, at("2026-12-12T09:00"), zone))
    }

    @Test
    fun dailyFollowsTheCalendarDay() {
        val last = at("2026-12-12T23:30")
        assertFalse(SceneShuffle.isDue(SceneShuffle.DAILY, at("2026-12-12T00:10"), last, zone))
        assertTrue("past midnight", SceneShuffle.isDue(SceneShuffle.DAILY, last, at("2026-12-13T00:05"), zone))
    }

    @Test
    fun nothingToShuffleWithOneScene() {
        assertNull(SceneShuffle.next(listOf("a"), "a", emptySet()))
        assertNull(SceneShuffle.next(emptyList(), null, emptySet()))
        assertEquals("b", SceneShuffle.next(listOf("a", "b"), "a", emptySet())?.first)
    }

    @Test
    fun everySceneOnceBeforeRepeats() {
        val scenes = listOf("a", "b", "c", "d", "e")
        val random = Random(7)
        var current = "a"
        var deck = emptySet<String>()
        val shown = mutableListOf<String>()
        repeat(20) {
            val (pick, left) = SceneShuffle.next(scenes, current, deck, random)!!
            assertNotEquals("never the scene on screen", current, pick)
            shown += pick
            current = pick
            deck = left
        }
        // Each run of rounds covers the library: no scene waits more than two rounds.
        for (window in shown.windowed(2 * scenes.size - 1)) {
            assertEquals(scenes.toSet(), window.toSet())
        }
    }

    @Test
    fun deletedScenesDropOut() {
        val (pick, left) = SceneShuffle.next(listOf("a", "b"), "a", setOf("x", "y"))!!
        assertEquals("b", pick)
        assertFalse("x" in left)
    }
}
