package com.nova.screencontrol.ui

import android.content.ComponentName
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import android.content.Intent
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.app.NotificationManager
import android.net.Uri
import android.provider.Settings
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
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.nova.screencontrol.NovaApiClient
import com.nova.screencontrol.NovaAccessibilityService
import com.nova.screencontrol.NovaSecurityManager

@Composable
fun NativeSettingsScreen(authenticated: Boolean, avatarUri: String?, novaAvatarUri: String?, onAvatarChanged: (String) -> Unit, onNovaAvatarChanged: (String) -> Unit, onSignOut: () -> Unit) {
    val context = LocalContext.current
    var cropSource by remember { androidx.compose.runtime.mutableStateOf<String?>(null) }
    var backupCheckBusy by remember { androidx.compose.runtime.mutableStateOf(false) }
    var backupCheckResult by remember { androidx.compose.runtime.mutableStateOf("Verify the existing NOVA backup stored in Google Drive. This check is read-only.") }
    var cropForNova by remember { androidx.compose.runtime.mutableStateOf(false) }
    var pickerForNova by remember { androidx.compose.runtime.mutableStateOf(false) }
    val avatarPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            try { context.contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION) } catch (_: Exception) { }
            cropSource = uri.toString()
            cropForNova = pickerForNova
        }
    }
    val lifecycleOwner = LocalLifecycleOwner.current
    var refreshKey by remember { mutableIntStateOf(0) }
    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) refreshKey++
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }
    val version = try {
        context.packageManager.getPackageInfo(context.packageName, 0).versionName ?: "Native preview"
    } catch (_: Exception) { "Native preview" }
    val notificationsEnabled = remember(refreshKey) { try {
        context.getSystemService(NotificationManager::class.java)?.areNotificationsEnabled() == true
    } catch (_: Exception) { false } }
    val accessibilityEnabled = remember(refreshKey) { try {
        val enabled = Settings.Secure.getString(context.contentResolver, Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES).orEmpty()
        val serviceName = ComponentName(context, NovaAccessibilityService::class.java).flattenToString()
        enabled.split(':').any { it.equals(serviceName, ignoreCase = true) }
    } catch (_: Exception) { false } }
    val deviceName = Build.MANUFACTURER + " " + Build.MODEL

    cropSource?.let { source ->
        AvatarCropDialog(
            sourceUri = source,
            onDismiss = { cropSource = null },
            onSave = { cropped ->
                if (cropForNova) onNovaAvatarChanged(cropped) else onAvatarChanged(cropped)
                cropSource = null
            }
        )
    }
    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(top = 18.dp, bottom = 24.dp),
        verticalArrangement = Arrangement.spacedBy(13.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            NovaOrb(size = 52.dp)
            Spacer(Modifier.width(12.dp))
            Column {
                Text("Settings", color = Color(0xFFEAF2FF), fontSize = 24.sp, fontWeight = FontWeight.SemiBold)
                Text("Your NOVA workspace controls", color = Color(0xFF8CA2C0), fontSize = 11.sp)
            }
        }

        SettingsCard {
            Text("MASTER PROFILE PICTURE", color = Color(0xFF83B9FF), fontSize = 10.sp, letterSpacing = 1.6.sp, fontWeight = FontWeight.Bold)
            Spacer(Modifier.height(10.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                NovaAvatar(size = 64.dp, imageUri = avatarUri)
                Spacer(Modifier.width(12.dp))
                Text("Your photo · Master", color = Color(0xFFEAEAEA), fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
            }
            Spacer(Modifier.height(8.dp))
            Text(if (avatarUri.isNullOrBlank()) "Add your own photo to the Master profile." else "Your Master profile photo is saved on this device.", color = Color(0xFFB2C4DC), fontSize = 12.sp)
            Spacer(Modifier.height(10.dp))
            OutlinedButton(onClick = { pickerForNova = false; avatarPicker.launch(arrayOf("image/*")) }, modifier = Modifier.fillMaxWidth()) {
                Text(if (avatarUri.isNullOrBlank()) "CHOOSE MY PHOTO" else "CHANGE MY PHOTO")
            }
            if (!avatarUri.isNullOrBlank()) {
                Spacer(Modifier.height(4.dp))
                OutlinedButton(onClick = { onAvatarChanged("") }, modifier = Modifier.fillMaxWidth()) { Text("REMOVE MY PHOTO") }
            }
        }

        SettingsCard {
            Text("NOVA PROFILE PICTURE", color = Color(0xFF83B9FF), fontSize = 10.sp, letterSpacing = 1.6.sp, fontWeight = FontWeight.Bold)
            Spacer(Modifier.height(10.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                NovaAvatar(size = 64.dp, imageUri = novaAvatarUri)
                Spacer(Modifier.width(12.dp))
                Text("NOVA's own avatar", color = Color(0xFFEAEAEA), fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
            }
            Spacer(Modifier.height(8.dp))
            Text("Keep NOVA's picture separate from your Master profile photo.", color = Color(0xFFB2C4DC), fontSize = 12.sp)
            Spacer(Modifier.height(10.dp))
            OutlinedButton(onClick = { pickerForNova = true; avatarPicker.launch(arrayOf("image/*")) }, modifier = Modifier.fillMaxWidth()) {
                Text(if (novaAvatarUri.isNullOrBlank()) "CHOOSE NOVA'S PHOTO" else "CHANGE NOVA'S PHOTO")
            }
            if (!novaAvatarUri.isNullOrBlank()) {
                Spacer(Modifier.height(4.dp))
                OutlinedButton(onClick = { onNovaAvatarChanged("") }, modifier = Modifier.fillMaxWidth()) { Text("REMOVE NOVA'S PHOTO") }
            }
        }

        SettingsCard {
            Text("ACCOUNT", color = Color(0xFF83B9FF), fontSize = 10.sp, letterSpacing = 1.6.sp, fontWeight = FontWeight.Bold)
            Spacer(Modifier.height(8.dp))
            Text(if (authenticated) "Connected to NOVA" else "Not signed in", color = Color(0xFFEAF2FF), fontSize = 17.sp, fontWeight = FontWeight.SemiBold)
            Text(
                if (authenticated) "Your current session is active. Sign out here when you finish using this device."
                else "Open Chat and unlock NOVA with your existing password.",
                color = Color(0xFF9DB1CB), fontSize = 12.sp, lineHeight = 18.sp
            )
            if (authenticated) {
                Spacer(Modifier.height(12.dp))
                Button(
                    onClick = onSignOut,
                    modifier = Modifier.fillMaxWidth().height(46.dp),
                    shape = RoundedCornerShape(13.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF87364A))
                ) { Text("SIGN OUT OF NOVA") }
            }
        }

        SettingsCard {
            Text("GOOGLE DRIVE BACKUP", color = Color(0xFF83B9FF), fontSize = 10.sp, letterSpacing = 1.6.sp, fontWeight = FontWeight.Bold)
            Spacer(Modifier.height(7.dp))
            Text("Check that NOVA's existing cloud backup can be opened and that its records are valid. This does not restore or overwrite anything.", color = Color(0xFFB2C4DC), fontSize = 12.sp, lineHeight = 18.sp)
            Spacer(Modifier.height(10.dp))
            Button(
                onClick = {
                    if (!backupCheckBusy && authenticated) {
                        backupCheckBusy = true
                        backupCheckResult = "Checking Google Drive backup…"
                        Thread {
                            try {
                                val result = NovaApiClient.verifyGoogleDriveBackup()
                                val summary = "Verified · ${result.optString("file", "NOVA backup")}\n" +
                                    "Backup version: ${result.optInt("backup_version")}\n" +
                                    "Messages: ${result.optInt("valid_messages")}/${result.optInt("message_records")} valid\n" +
                                    "Memories: ${result.optInt("valid_memories")}/${result.optInt("memory_records")} valid\n" +
                                    "Last backup: ${result.optString("modified_at", "Unknown")}"
                                Handler(Looper.getMainLooper()).post {
                                    backupCheckResult = summary
                                    backupCheckBusy = false
                                }
                            } catch (error: Exception) {
                                Handler(Looper.getMainLooper()).post {
                                    backupCheckResult = error.message ?: "Backup verification failed."
                                    backupCheckBusy = false
                                }
                            }
                        }.start()
                    }
                },
                enabled = authenticated && !backupCheckBusy,
                modifier = Modifier.fillMaxWidth().height(46.dp),
                shape = RoundedCornerShape(13.dp),
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF333333))
            ) { Text(if (backupCheckBusy) "VERIFYING…" else "VERIFY GOOGLE DRIVE BACKUP") }
            Spacer(Modifier.height(8.dp))
            Text(backupCheckResult, color = Color(0xFFB2C4DC), fontSize = 11.sp, lineHeight = 17.sp)
            if (!authenticated) {
                Text("Sign in to NOVA before verifying.", color = Color(0xFF9DB1CB), fontSize = 10.sp)
            }
        }

        SettingsCard {
            Text("ANDROID APP SETTINGS", color = Color(0xFF83B9FF), fontSize = 10.sp, letterSpacing = 1.6.sp, fontWeight = FontWeight.Bold)
            Spacer(Modifier.height(6.dp))
            Text("Manage Android permissions and notification preferences for NOVA.", color = Color(0xFFB2C4DC), fontSize = 13.sp, lineHeight = 19.sp)
            Spacer(Modifier.height(10.dp))
            OutlinedButton(
                onClick = {
                    context.startActivity(Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS).putExtra(Settings.EXTRA_APP_PACKAGE, context.packageName))
                },
                modifier = Modifier.fillMaxWidth()
            ) { Text("NOTIFICATION SETTINGS") }
            Spacer(Modifier.height(5.dp))
            OutlinedButton(
                onClick = { context.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)) },
                modifier = Modifier.fillMaxWidth()
            ) { Text("ACCESSIBILITY SETTINGS") }
            Spacer(Modifier.height(5.dp))
            OutlinedButton(
                onClick = {
                    context.startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:${context.packageName}")))
                },
                modifier = Modifier.fillMaxWidth()
            ) { Text("APP PERMISSIONS & DETAILS") }
        }

        SettingsCard {
            Text("SECURITY & ACTIVITY", color = Color(0xFF83B9FF), fontSize = 10.sp, letterSpacing = 1.6.sp, fontWeight = FontWeight.Bold)
            Spacer(Modifier.height(8.dp))
            Text("Automatic lock after 5 minutes away. Five rejected password attempts pause sign-in for 60 seconds.", color = Color(0xFFB2C4DC), fontSize = 12.sp, lineHeight = 18.sp)
            Spacer(Modifier.height(8.dp))
            SettingsInfoRow("Recent failed attempts", NovaSecurityManager.failedLoginCount().toString())
            Spacer(Modifier.height(6.dp))
            NovaSecurityManager.recentEvents().take(8).forEach { entry ->
                Text(entry, color = Color(0xFF9DB1CB), fontSize = 10.sp, lineHeight = 15.sp, modifier = Modifier.padding(vertical = 3.dp))
            }
            if (NovaSecurityManager.recentEvents().isEmpty()) {
                Text("No security events recorded yet.", color = Color(0xFF9DB1CB), fontSize = 11.sp)
            }
        }

        NativeReminderSettingsCard()

        SettingsCard {
            Text("DEVICE & PERMISSIONS", color = Color(0xFF83B9FF), fontSize = 10.sp, letterSpacing = 1.6.sp, fontWeight = FontWeight.Bold)
            Spacer(Modifier.height(9.dp))
            SettingsInfoRow("Device", deviceName)
            SettingsInfoRow("Android", Build.VERSION.RELEASE + " (API " + Build.VERSION.SDK_INT + ")")
            SettingsInfoRow("Notifications", if (notificationsEnabled) "Enabled" else "Disabled")
            SettingsInfoRow("Accessibility service", if (accessibilityEnabled) "Enabled" else "Not enabled")
            Spacer(Modifier.height(10.dp))
            OutlinedButton(
                onClick = { context.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)) },
                modifier = Modifier.fillMaxWidth()
            ) { Text("REVIEW ACCESSIBILITY ACCESS") }
        }

        SettingsCard {
            Text("PRIVACY", color = Color(0xFF83B9FF), fontSize = 10.sp, letterSpacing = 1.6.sp, fontWeight = FontWeight.Bold)
            Spacer(Modifier.height(7.dp))
            Text(
                "NOVA does not read your screen in the background. Screen understanding starts only when you choose a screen action in Tools. A snapshot is sent to NOVA only after you ask it to understand the screen.",
                color = Color(0xFFB2C4DC), fontSize = 13.sp, lineHeight = 20.sp
            )
        }

        SettingsCard {
            Text("ABOUT", color = Color(0xFF83B9FF), fontSize = 10.sp, letterSpacing = 1.6.sp, fontWeight = FontWeight.Bold)
            Spacer(Modifier.height(7.dp))
            Text("NOVA Native", color = Color(0xFFEAF2FF), fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
            Text("Version $version", color = Color(0xFF91A7C4), fontSize = 11.sp)
            Text("Android " + Build.VERSION.RELEASE + " · API " + Build.VERSION.SDK_INT, color = Color(0xFF91A7C4), fontSize = 11.sp)
            Text("Connected to your existing NOVA backend and AI brain.", color = Color(0xFF91A7C4), fontSize = 11.sp)
        }
    }
}

@Composable
private fun SettingsCard(content: @Composable androidx.compose.foundation.layout.ColumnScope.() -> Unit) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        color = Color(0xE60B1A2E),
        shape = RoundedCornerShape(20.dp),
        border = BorderStroke(1.dp, Color(0xFF1B3A60))
    ) {
        Column(Modifier.padding(16.dp), content = content)
    }
}

 
@Composable
private fun SettingsInfoRow(label: String, value: String) {
    Row(
        modifier = Modifier.fillMaxWidth().padding(vertical = 5.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(label, color = Color(0xFF91A7C4), fontSize = 12.sp)
        Text(value, color = Color(0xFFEAF2FF), fontSize = 12.sp, fontWeight = FontWeight.Medium)
    }
}
