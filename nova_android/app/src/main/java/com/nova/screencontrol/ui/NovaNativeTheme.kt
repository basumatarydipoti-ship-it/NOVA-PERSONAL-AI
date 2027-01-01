package com.nova.screencontrol.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val NovaNavy = Color(0xFF050505)
private val NovaPanel = Color(0xFF111111)
private val NovaBlue = Color(0xFFE5E5E5)
private val NovaText = Color(0xFFF0F0F0)
private val NovaMuted = Color(0xFF9A9A9A)

@Composable
fun NovaNativeTheme(content: @Composable () -> Unit) {
    val colors = darkColorScheme(
        primary = NovaBlue,
        onPrimary = Color.White,
        secondary = Color(0xFFBDBDBD),
        background = NovaNavy,
        onBackground = NovaText,
        surface = NovaPanel,
        onSurface = NovaText,
        surfaceVariant = Color(0xFF1B1B1B),
        onSurfaceVariant = NovaMuted
    )
    MaterialTheme(colorScheme = colors, content = content)
}
