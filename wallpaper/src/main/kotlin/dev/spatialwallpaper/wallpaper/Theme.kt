package dev.spatialwallpaper.wallpaper

import android.annotation.SuppressLint
import android.graphics.Bitmap
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.AnimationSpec
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.MaterialExpressiveTheme
import androidx.compose.material3.MotionScheme
import androidx.compose.material3.Typography
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontVariation
import androidx.compose.ui.text.font.FontWeight
import com.google.android.material.color.utilities.DynamicColor
import com.google.android.material.color.utilities.Hct
import com.google.android.material.color.utilities.MaterialDynamicColors
import com.google.android.material.color.utilities.QuantizerCelebi
import com.google.android.material.color.utilities.SchemeContent
import com.google.android.material.color.utilities.Score

/**
 * The app's Material 3 Expressive theme (UX_DESIGN_SPEC.md §3): dynamic colour from the
 * user's wallpaper, or a scheme from a scene's own photo while that scene is open; the
 * expressive motion scheme; Google Sans Flex (bundled variable font, SIL OFL).
 */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
fun SpatialTheme(
    /** A scene's photo scheme ([sceneColorScheme]); null = the wallpaper's dynamic colours. */
    sceneScheme: ColorScheme? = null,
    content: @Composable () -> Unit,
) {
    val context = LocalContext.current
    val base = if (isSystemInDarkTheme()) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)
    val motion = MotionScheme.expressive()
    MaterialExpressiveTheme(
        // Colour changes never overshoot: the effects spec, not the spatial one.
        colorScheme = animated(sceneScheme ?: base, motion.defaultEffectsSpec()),
        motionScheme = motion,
        typography = SpatialTypography,
        content = content,
    )
}

/** Google Sans Flex at the weights the type scale uses (one variable font file). */
private val GoogleSansFlex = FontFamily(
    listOf(400, 500, 600, 700).map { w ->
        Font(
            R.font.google_sans_flex,
            weight = FontWeight(w),
            variationSettings = FontVariation.Settings(FontVariation.weight(w)),
        )
    },
)

private fun TextStyle.flex() = copy(fontFamily = GoogleSansFlex)

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
private val SpatialTypography = Typography().let { t ->
    Typography(
        displayLarge = t.displayLarge.flex(), displayMedium = t.displayMedium.flex(), displaySmall = t.displaySmall.flex(),
        headlineLarge = t.headlineLarge.flex(), headlineMedium = t.headlineMedium.flex(), headlineSmall = t.headlineSmall.flex(),
        titleLarge = t.titleLarge.flex(), titleMedium = t.titleMedium.flex(), titleSmall = t.titleSmall.flex(),
        bodyLarge = t.bodyLarge.flex(), bodyMedium = t.bodyMedium.flex(), bodySmall = t.bodySmall.flex(),
        labelLarge = t.labelLarge.flex(), labelMedium = t.labelMedium.flex(), labelSmall = t.labelSmall.flex(),
        displayLargeEmphasized = t.displayLargeEmphasized.flex(),
        displayMediumEmphasized = t.displayMediumEmphasized.flex(),
        displaySmallEmphasized = t.displaySmallEmphasized.flex(),
        headlineLargeEmphasized = t.headlineLargeEmphasized.flex(),
        headlineMediumEmphasized = t.headlineMediumEmphasized.flex(),
        headlineSmallEmphasized = t.headlineSmallEmphasized.flex(),
        titleLargeEmphasized = t.titleLargeEmphasized.flex(),
        titleMediumEmphasized = t.titleMediumEmphasized.flex(),
        titleSmallEmphasized = t.titleSmallEmphasized.flex(),
        bodyLargeEmphasized = t.bodyLargeEmphasized.flex(),
        bodyMediumEmphasized = t.bodyMediumEmphasized.flex(),
        bodySmallEmphasized = t.bodySmallEmphasized.flex(),
        labelLargeEmphasized = t.labelLargeEmphasized.flex(),
        labelMediumEmphasized = t.labelMediumEmphasized.flex(),
        labelSmallEmphasized = t.labelSmallEmphasized.flex(),
    )
}

/** Every role of `target`, each animated with `spec` (a scheme change fades, role by role). */
@Composable
private fun animated(target: ColorScheme, spec: AnimationSpec<Color>): ColorScheme {
    @Composable fun a(c: Color) = animateColorAsState(c, spec, label = "scheme").value
    return target.copy(
        primary = a(target.primary), onPrimary = a(target.onPrimary),
        primaryContainer = a(target.primaryContainer), onPrimaryContainer = a(target.onPrimaryContainer),
        inversePrimary = a(target.inversePrimary),
        secondary = a(target.secondary), onSecondary = a(target.onSecondary),
        secondaryContainer = a(target.secondaryContainer), onSecondaryContainer = a(target.onSecondaryContainer),
        tertiary = a(target.tertiary), onTertiary = a(target.onTertiary),
        tertiaryContainer = a(target.tertiaryContainer), onTertiaryContainer = a(target.onTertiaryContainer),
        background = a(target.background), onBackground = a(target.onBackground),
        surface = a(target.surface), onSurface = a(target.onSurface),
        surfaceVariant = a(target.surfaceVariant), onSurfaceVariant = a(target.onSurfaceVariant),
        surfaceTint = a(target.surfaceTint),
        inverseSurface = a(target.inverseSurface), inverseOnSurface = a(target.inverseOnSurface),
        outline = a(target.outline), outlineVariant = a(target.outlineVariant),
        surfaceBright = a(target.surfaceBright), surfaceDim = a(target.surfaceDim),
        surfaceContainer = a(target.surfaceContainer), surfaceContainerHigh = a(target.surfaceContainerHigh),
        surfaceContainerHighest = a(target.surfaceContainerHighest), surfaceContainerLow = a(target.surfaceContainerLow),
        surfaceContainerLowest = a(target.surfaceContainerLowest),
    )
}

/** The lock-screen clock's colour for a wallpaper photo: tone 75 of its primary palette. */
@SuppressLint("RestrictedApi")
fun lockClockColor(photo: Bitmap): Color {
    val scheme = SchemeContent(Hct.fromInt(seedColor(photo)), true, 0.0)
    return Color(scheme.primaryPalette.tone(75))
}

/** The photo's dominant, most suitable colour (Celebi quantizer + score). */
@SuppressLint("RestrictedApi")
private fun seedColor(photo: Bitmap): Int {
    val small = Bitmap.createScaledBitmap(photo, 128, (128f * photo.height / photo.width).toInt().coerceAtLeast(1), true)
    val pixels = IntArray(small.width * small.height).also { small.getPixels(it, 0, small.width, 0, 0, small.width, small.height) }
    if (small !== photo) small.recycle()
    return Score.score(QuantizerCelebi.quantize(pixels, 128)).first()
}

/**
 * A colour scheme made from a photo, as Pixel's wallpaper picker does: the photo's
 * dominant, most suitable colour (Celebi quantizer + score) as the seed of a
 * SchemeContent scheme, which stays close to the image's own colours. `base` supplies
 * the roles the content scheme doesn't set (error colours). Blocking; call off the main thread.
 */
@SuppressLint("RestrictedApi")  // Material Color Utilities, shipped inside Material Components
fun sceneColorScheme(photo: Bitmap, dark: Boolean, base: ColorScheme): ColorScheme {
    val scheme = SchemeContent(Hct.fromInt(seedColor(photo)), dark, 0.0)
    val m = MaterialDynamicColors()
    fun c(d: DynamicColor) = Color(d.getArgb(scheme))
    return base.copy(
        primary = c(m.primary()), onPrimary = c(m.onPrimary()),
        primaryContainer = c(m.primaryContainer()), onPrimaryContainer = c(m.onPrimaryContainer()),
        inversePrimary = c(m.inversePrimary()),
        secondary = c(m.secondary()), onSecondary = c(m.onSecondary()),
        secondaryContainer = c(m.secondaryContainer()), onSecondaryContainer = c(m.onSecondaryContainer()),
        tertiary = c(m.tertiary()), onTertiary = c(m.onTertiary()),
        tertiaryContainer = c(m.tertiaryContainer()), onTertiaryContainer = c(m.onTertiaryContainer()),
        background = c(m.background()), onBackground = c(m.onBackground()),
        surface = c(m.surface()), onSurface = c(m.onSurface()),
        surfaceVariant = c(m.surfaceVariant()), onSurfaceVariant = c(m.onSurfaceVariant()),
        surfaceTint = c(m.surfaceTint()),
        inverseSurface = c(m.inverseSurface()), inverseOnSurface = c(m.inverseOnSurface()),
        outline = c(m.outline()), outlineVariant = c(m.outlineVariant()),
        surfaceBright = c(m.surfaceBright()), surfaceDim = c(m.surfaceDim()),
        surfaceContainer = c(m.surfaceContainer()), surfaceContainerHigh = c(m.surfaceContainerHigh()),
        surfaceContainerHighest = c(m.surfaceContainerHighest()), surfaceContainerLow = c(m.surfaceContainerLow()),
        surfaceContainerLowest = c(m.surfaceContainerLowest()),
    )
}
