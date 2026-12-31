package com.nova.screencontrol.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val NovaNavy = Color(0xFF050B16)
private val NovaPanel = Color(0xFF0D1728)
private val NovaBlue = Color(0xFF3B82F6)
private val NovaText = Color(0xFFE8F0FF)
private val NovaMuted = Color(0xFF91A2BD)

@Composable
fun NovaNativeTheme(content: @Composable () -> Unit) {
    val colors = darkColorScheme(
        primary = NovaBlue,
        onPrimary = Color.White,
        secondary = Color(0xFF60A5FA),
        background = NovaNavy,
        onBackground = NovaText,
        surface = NovaPanel,
        onSurface = NovaText,
        surfaceVariant = Color(0xFF142238),
        onSurfaceVariant = NovaMuted
    )
    MaterialTheme(colorScheme = colors, content = content)
}
