package com.nova.screencontrol.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Switch
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.nova.screencontrol.NovaReminderScheduler

@Composable
fun NativeReminderSettingsCard() {
    val context = LocalContext.current
    var morning by remember { mutableStateOf(NovaReminderScheduler.isEnabled(context, NovaReminderScheduler.MORNING)) }
    var workout by remember { mutableStateOf(NovaReminderScheduler.isEnabled(context, NovaReminderScheduler.WORKOUT)) }

    Surface(
        modifier = Modifier.fillMaxWidth(),
        color = Color(0xE60B1A2E),
        shape = RoundedCornerShape(20.dp),
        border = BorderStroke(1.dp, Color(0xFF1B3A60))
    ) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("DAILY REMINDERS", color = Color(0xFF83B9FF), fontSize = 10.sp, letterSpacing = 1.6.sp, fontWeight = FontWeight.Bold)
            Text("Native Android reminders run on this device. They do not depend on the browser or a network connection.", color = Color(0xFF9DB1CB), fontSize = 12.sp, lineHeight = 18.sp)
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("Morning check-in", color = Color(0xFFEAF2FF), fontSize = 14.sp, fontWeight = FontWeight.Medium)
                    Text("Every day · 7:00 AM", color = Color(0xFF91A7C4), fontSize = 11.sp)
                }
                Switch(checked = morning, onCheckedChange = {
                    morning = it
                    NovaReminderScheduler.setEnabled(context, NovaReminderScheduler.MORNING, it)
                })
            }
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("Workout reminder", color = Color(0xFFEAF2FF), fontSize = 14.sp, fontWeight = FontWeight.Medium)
                    Text("Every day · 1:00 PM", color = Color(0xFF91A7C4), fontSize = 11.sp)
                }
                Switch(checked = workout, onCheckedChange = {
                    workout = it
                    NovaReminderScheduler.setEnabled(context, NovaReminderScheduler.WORKOUT, it)
                })
            }
        }
    }
}
