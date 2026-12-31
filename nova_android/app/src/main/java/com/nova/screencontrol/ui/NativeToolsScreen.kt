package com.nova.screencontrol.ui

import android.accessibilityservice.AccessibilityService
import android.content.Intent
import android.provider.Settings
import android.os.Handler
import android.os.Looper
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.nova.screencontrol.NovaApiClient
import com.nova.screencontrol.NovaTapController

@Composable
fun NativeToolsScreen(authenticated: Boolean) {
    val context = LocalContext.current
    val handler = remember { Handler(Looper.getMainLooper()) }
    var busy by remember { mutableStateOf(false) }
    var snapshot by remember { mutableStateOf<String?>(null) }
    var screenSummary by remember { mutableStateOf("No screen has been read yet.") }
    var analysis by remember { mutableStateOf("") }
    var status by remember { mutableStateOf("Screen actions only run when you tap a control.") }

    fun readScreen() {
        if (!authenticated) {
            status = "Unlock NOVA in Chat first."
            return
        }
        if (!NovaTapController.isAvailable()) {
            status = "Enable NOVA Accessibility Service, then return here."
            return
        }
        val result = NovaTapController.readCurrentScreenSnapshot()
        if (result.isNullOrBlank()) {
            status = "Could not read the active screen."
            return
        }
        try {
            val root = org.json.JSONObject(result)
            if (!root.optBoolean("ok")) {
                status = root.optString("error", "Screen read failed.")
                return
            }
            snapshot = result
            analysis = ""
            screenSummary = "Read \${root.optInt("nodeCount")} screen elements from " +
                root.optString("package", "the active app") + "."
            status = "One-time screen snapshot ready on this phone."
        } catch (error: Exception) {
            status = error.message ?: "Could not parse the screen snapshot."
        }
    }

    fun askNova() {
        val current = snapshot
        if (!authenticated) {
            status = "Unlock NOVA in Chat first."
            return
        }
        if (current.isNullOrBlank()) {
            status = "Read the current screen first."
            return
        }
        if (busy) return
        busy = true
        status = "Sending the requested screen snapshot to NOVA..."
        Thread {
            try {
                val result = NovaApiClient.understandScreenStructure(current)
                handler.post {
                    analysis = result
                    busy = false
                    status = "NOVA finished analysing the screen."
                }
            } catch (error: Exception) {
                handler.post {
                    busy = false
                    status = error.message ?: "Screen understanding failed."
                }
            }
        }.start()
    }

    fun navigation(action: Int, label: String) {
        if (!authenticated) {
            status = "Unlock NOVA in Chat first."
        } else if (!NovaTapController.isAvailable()) {
            status = "Enable NOVA Accessibility Service first."
        } else {
            val done = NovaTapController.performNavigationAction(action)
            status = if (done) "\$label action sent to Android." else "Android could not complete \$label."
        }
    }

    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(top = 18.dp, bottom = 20.dp),
        verticalArrangement = Arrangement.spacedBy(13.dp)
    ) {
        Row(verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) {
            NovaOrb(size = 52.dp)
            Spacer(Modifier.width(12.dp))
            Column {
                Text("Tools", color = Color(0xFFEAF2FF), fontSize = 24.sp, fontWeight = FontWeight.SemiBold)
                Text("Native phone controls", color = Color(0xFF8CA2C0), fontSize = 11.sp)
            }
        }

        if (!authenticated) {
            ToolsCard {
                Text("Unlock NOVA in Chat to use your private phone tools.", color = Color(0xFFB2C4DC), fontSize = 14.sp)
            }
        } else {
            ToolsCard {
                Text("SCREEN UNDERSTANDING", color = Color(0xFF83B9FF), fontSize = 10.sp, letterSpacing = 1.6.sp, fontWeight = FontWeight.Bold)
                Spacer(Modifier.height(6.dp))
                Text("Read the app currently on screen, then explicitly ask NOVA to explain it.", color = Color(0xFFB2C4DC), fontSize = 13.sp, lineHeight = 19.sp)
                Spacer(Modifier.height(12.dp))
                Button(
                    onClick = { readScreen() },
                    modifier = Modifier.fillMaxWidth().height(47.dp),
                    shape = RoundedCornerShape(13.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF246CC1))
                ) { Text("READ CURRENT SCREEN") }
                Spacer(Modifier.height(7.dp))
                OutlinedButton(
                    onClick = { askNova() },
                    enabled = snapshot != null && !busy,
                    modifier = Modifier.fillMaxWidth().height(47.dp),
                    shape = RoundedCornerShape(13.dp)
                ) { Text(if (busy) "ANALYSING..." else "ASK NOVA TO UNDERSTAND") }
                Text(screenSummary, color = Color(0xFF8ABEFF), fontSize = 11.sp, modifier = Modifier.padding(top = 9.dp))
                if (analysis.isNotBlank()) {
                    Spacer(Modifier.height(8.dp))
                    Text(analysis, color = Color(0xFFE3EDFC), fontSize = 13.sp, lineHeight = 20.sp)
                }
            }

            ToolsCard {
                Text("PHONE NAVIGATION", color = Color(0xFF83B9FF), fontSize = 10.sp, letterSpacing = 1.6.sp, fontWeight = FontWeight.Bold)
                Spacer(Modifier.height(6.dp))
                Text("Use Android navigation actions through the enabled accessibility service.", color = Color(0xFFB2C4DC), fontSize = 13.sp, lineHeight = 19.sp)
                Spacer(Modifier.height(12.dp))
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = { navigation(AccessibilityService.GLOBAL_ACTION_BACK, "Back") }, modifier = Modifier.weight(1f)) { Text("← Back") }
                    OutlinedButton(onClick = { navigation(AccessibilityService.GLOBAL_ACTION_HOME, "Home") }, modifier = Modifier.weight(1f)) { Text("⌂ Home") }
                    OutlinedButton(onClick = { navigation(AccessibilityService.GLOBAL_ACTION_RECENTS, "Recents") }, modifier = Modifier.weight(1f)) { Text("▢ Recents") }
                }
            }

            ToolsCard {
                Text("ACCESSIBILITY PERMISSION", color = Color(0xFF83B9FF), fontSize = 10.sp, letterSpacing = 1.6.sp, fontWeight = FontWeight.Bold)
                Spacer(Modifier.height(6.dp))
                Text(
                    if (NovaTapController.isAvailable()) "NOVA Accessibility Service is connected."
                    else "Enable NOVA Accessibility Service in Android Settings to allow one-time screen reading and navigation.",
                    color = Color(0xFFB2C4DC), fontSize = 13.sp, lineHeight = 19.sp
                )
                Spacer(Modifier.height(10.dp))
                OutlinedButton(
                    onClick = { context.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)) },
                    modifier = Modifier.fillMaxWidth()
                ) { Text("OPEN ACCESSIBILITY SETTINGS") }
            }
        }

        Text(status, color = Color(0xFF7892B5), fontSize = 11.sp, lineHeight = 16.sp, modifier = Modifier.padding(horizontal = 3.dp))
        Text(
            "Privacy: screen reading is one-time and user-triggered. NOVA only receives a snapshot after you tap Ask NOVA. Password-field contents are redacted by Android's accessibility reader.",
            color = Color(0xFF657F9F), fontSize = 10.sp, lineHeight = 15.sp,
            modifier = Modifier.padding(horizontal = 3.dp)
        )
    }
}

@Composable
private fun ToolsCard(content: @Composable androidx.compose.foundation.layout.ColumnScope.() -> Unit) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        color = Color(0xE60B1A2E),
        shape = RoundedCornerShape(20.dp),
        border = BorderStroke(1.dp, Color(0xFF1B3A60))
    ) {
        Column(Modifier.padding(16.dp), content = content)
    }
}
