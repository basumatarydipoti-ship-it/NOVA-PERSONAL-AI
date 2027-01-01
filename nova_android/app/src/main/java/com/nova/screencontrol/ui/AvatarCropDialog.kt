package com.nova.screencontrol.ui

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Rect
import android.net.Uri
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.size
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import java.io.File
import java.io.FileOutputStream
import kotlin.math.max
import kotlin.math.min

@Composable
fun AvatarCropDialog(sourceUri: String, onDismiss: () -> Unit, onSave: (String) -> Unit) {
    val context = LocalContext.current
    val bitmap = remember(sourceUri) {
        try { context.contentResolver.openInputStream(Uri.parse(sourceUri))?.use { BitmapFactory.decodeStream(it) } }
        catch (_: Exception) { null }
    }
    var zoom by remember(sourceUri) { mutableFloatStateOf(1f) }
    var horizontal by remember(sourceUri) { mutableFloatStateOf(0f) }
    var vertical by remember(sourceUri) { mutableFloatStateOf(0f) }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Crop profile picture") },
        text = {
            if (bitmap == null) {
                Text("This image could not be opened. Please choose another image.")
            } else {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                    val side = min(bitmap.width, bitmap.height).toFloat() / zoom
                    val maxX = max(0f, bitmap.width - side)
                    val maxY = max(0f, bitmap.height - side)
                    val left = (maxX * (horizontal + 1f) / 2f).toInt().coerceIn(0, max(0, bitmap.width - side.toInt()))
                    val top = (maxY * (vertical + 1f) / 2f).toInt().coerceIn(0, max(0, bitmap.height - side.toInt()))
                    val cropSize = side.toInt().coerceAtLeast(1).coerceAtMost(min(bitmap.width, bitmap.height))
                    val preview = remember(bitmap, zoom, horizontal, vertical) {
                        Bitmap.createBitmap(bitmap, left, top, cropSize, cropSize).asImageBitmap()
                    }
                    Image(
                        bitmap = preview,
                        contentDescription = "Cropped profile picture preview",
                        contentScale = ContentScale.Crop,
                        modifier = Modifier.size(220.dp).clip(RoundedCornerShape(18.dp))
                    )
                    Text("Zoom")
                    Slider(value = zoom, onValueChange = { zoom = it }, valueRange = 1f..3f)
                    Text("Move left / right")
                    Slider(value = horizontal, onValueChange = { horizontal = it }, valueRange = -1f..1f)
                    Text("Move up / down")
                    Slider(value = vertical, onValueChange = { vertical = it }, valueRange = -1f..1f)
                }
            }
        },
        confirmButton = {
            Button(
                onClick = {
                    val source = bitmap ?: return@Button
                    val side = min(source.width, source.height).toFloat() / zoom
                    val cropSize = side.toInt().coerceAtLeast(1).coerceAtMost(min(source.width, source.height))
                    val maxX = max(0f, source.width - cropSize.toFloat())
                    val maxY = max(0f, source.height - cropSize.toFloat())
                    val left = (maxX * (horizontal + 1f) / 2f).toInt().coerceIn(0, max(0, source.width - cropSize))
                    val top = (maxY * (vertical + 1f) / 2f).toInt().coerceIn(0, max(0, source.height - cropSize))
                    val cropped = Bitmap.createBitmap(source, left, top, cropSize, cropSize)
                    val output = Bitmap.createScaledBitmap(cropped, 512, 512, true)
                    val file = File(context.filesDir, "avatar_${System.currentTimeMillis()}.png")
                    FileOutputStream(file).use { output.compress(Bitmap.CompressFormat.PNG, 100, it) }
                    if (cropped !== source) cropped.recycle()
                    if (output !== cropped) output.recycle()
                    onSave(Uri.fromFile(file).toString())
                },
                enabled = bitmap != null
            ) { Text("Save crop") }
        },
        dismissButton = { OutlinedButton(onClick = onDismiss) { Text("Cancel") } }
    )
}
