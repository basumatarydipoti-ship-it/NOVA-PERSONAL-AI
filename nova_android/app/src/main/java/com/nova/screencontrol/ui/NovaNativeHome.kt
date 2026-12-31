package com.nova.screencontrol.ui

import android.os.Handler
import android.os.Looper
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.getValue
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.nova.screencontrol.NovaApiClient
import java.util.UUID

private data class NativeChatMessage(val text: String, val fromUser: Boolean)

@Composable
fun NovaNativeHome() {
    var selectedTab by remember { mutableIntStateOf(0) }
    var authenticated by remember { mutableStateOf(false) }
    var password by remember { mutableStateOf("") }
    var draft by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("Sign in to connect to your NOVA account.") }
    val messages = remember { mutableStateListOf<NativeChatMessage>() }
    val conversationId = remember { UUID.randomUUID().toString() }
    val mainHandler = remember { Handler(Looper.getMainLooper()) }

    fun signIn() {
        if (password.isBlank() || busy) return
        val submittedPassword = password
        busy = true
        status = "Connecting securely..."
        Thread {
            try {
                NovaApiClient.login(submittedPassword)
                mainHandler.post {
                    authenticated = true
                    password = ""
                    busy = false
                    status = "Connected to your NOVA account."
                }
            } catch (error: Exception) {
                mainHandler.post {
                    busy = false
                    status = error.message ?: "Could not connect to NOVA."
                }
            }
        }.start()
    }

    fun sendMessage() {
        val prompt = draft.trim()
        if (prompt.isEmpty() || busy || !authenticated) return
        draft = ""
        messages.add(NativeChatMessage(prompt, true))
        busy = true
        status = "NOVA is thinking..."
        Thread {
            try {
                val reply = NovaApiClient.sendChat(prompt, conversationId)
                mainHandler.post {
                    messages.add(NativeChatMessage(reply, false))
                    busy = false
                    status = "Connected"
                }
            } catch (error: Exception) {
                mainHandler.post {
                    messages.add(NativeChatMessage(error.message ?: "Message failed. Please try again.", false))
                    busy = false
                    status = "Connection issue"
                }
            }
        }.start()
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        bottomBar = {
            NavigationBar(
                containerColor = Color(0xFF081222),
                contentColor = MaterialTheme.colorScheme.onSurface,
                modifier = Modifier.navigationBarsPadding()
            ) {
                val tabs = listOf("Chat", "Memory", "Tools", "Settings")
                val symbols = listOf("✦", "◈", "⌘", "⚙")
                tabs.forEachIndexed { index, label ->
                    NavigationBarItem(
                        selected = selectedTab == index,
                        onClick = { selectedTab = index },
                        icon = { Text(symbols[index], fontSize = 20.sp) },
                        label = { Text(label, fontSize = 11.sp) },
                        colors = NavigationBarItemDefaults.colors(
                            selectedIconColor = Color(0xFF75AEFF),
                            selectedTextColor = Color(0xFF9BC4FF),
                            indicatorColor = Color(0xFF172D4B),
                            unselectedIconColor = Color(0xFF71839F),
                            unselectedTextColor = Color(0xFF71839F)
                        )
                    )
                }
            }
        }
    ) { insets ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(insets)
                .imePadding()
                .background(
                    Brush.verticalGradient(
                        listOf(Color(0xFF071326), Color(0xFF040914), Color(0xFF030711))
                    )
                )
                .padding(horizontal = 18.dp, vertical = 14.dp)
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Surface(
                    shape = RoundedCornerShape(14.dp),
                    color = Color(0xFF10294A),
                    modifier = Modifier.size(44.dp)
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Text("N", color = Color(0xFF9CC7FF), fontSize = 24.sp, fontWeight = FontWeight.Bold)
                    }
                }
                Spacer(Modifier.width(12.dp))
                Column {
                    Text("NOVA", color = MaterialTheme.colorScheme.onBackground, fontSize = 21.sp, fontWeight = FontWeight.SemiBold, letterSpacing = 2.sp)
                    Text("PERSONAL AI", color = MaterialTheme.colorScheme.onSurfaceVariant, fontSize = 10.sp, letterSpacing = 2.sp)
                }
                Spacer(Modifier.weight(1f))
                Surface(color = Color(0xFF102238), shape = CircleShape) {
                    Text(
                        if (authenticated) "CONNECTED" else "NATIVE",
                        color = if (authenticated) Color(0xFF79D6B0) else Color(0xFF9BC4FF),
                        fontSize = 9.sp,
                        fontWeight = FontWeight.Medium,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp)
                    )
                }
            }

            Spacer(Modifier.height(22.dp))
            Text(
                when (selectedTab) {
                    0 -> "Your space, Master."
                    1 -> "Your memories"
                    2 -> "NOVA tools"
                    else -> "Settings"
                },
                color = MaterialTheme.colorScheme.onBackground,
                fontSize = 25.sp,
                fontWeight = FontWeight.SemiBold
            )
            Spacer(Modifier.height(6.dp))
            Text(
                when (selectedTab) {
                    0 -> if (authenticated) "Talk to NOVA." else "Sign in to your existing NOVA account."
                    1 -> "Memory integration is the next migration stage."
                    2 -> "Native phone capabilities will live here."
                    else -> "Your NOVA preferences will live here."
                },
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                fontSize = 13.sp
            )
            Spacer(Modifier.height(16.dp))

            if (selectedTab == 0) {
                if (!authenticated) {
                    Spacer(Modifier.weight(1f))
                    NativeCard {
                        Text("WELCOME BACK", color = Color(0xFF8ABEFF), fontSize = 10.sp, letterSpacing = 1.8.sp, fontWeight = FontWeight.Bold)
                        Spacer(Modifier.height(10.dp))
                        Text("Unlock NOVA", color = Color(0xFFEAF2FF), fontSize = 21.sp, fontWeight = FontWeight.SemiBold)
                        Spacer(Modifier.height(6.dp))
                        Text("Use the same NOVA password you already use. This native sign-in uses the existing backend login and does not change your current app.", color = Color(0xFF9AACC4), fontSize = 13.sp, lineHeight = 19.sp)
                        Spacer(Modifier.height(16.dp))
                        OutlinedTextField(
                            value = password,
                            onValueChange = { password = it },
                            modifier = Modifier.fillMaxWidth(),
                            label = { Text("NOVA password") },
                            singleLine = true,
                            enabled = !busy,
                            visualTransformation = PasswordVisualTransformation(),
                            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password)
                        )
                        Spacer(Modifier.height(12.dp))
                        Button(
                            onClick = { signIn() },
                            enabled = password.isNotBlank() && !busy,
                            modifier = Modifier.fillMaxWidth(),
                            colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF2367B7))
                        ) {
                            Text(if (busy) "Connecting..." else "Unlock NOVA")
                        }
                        Spacer(Modifier.height(8.dp))
                        Text(status, color = Color(0xFF91A8C6), fontSize = 12.sp)
                    }
                    Spacer(Modifier.weight(1f))
                } else {
                    LazyColumn(
                        modifier = Modifier.weight(1f).fillMaxWidth(),
                        verticalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        if (messages.isEmpty()) {
                            item {
                                NativeCard {
                                    Text("NOVA IS READY", color = Color(0xFF8ABEFF), fontSize = 10.sp, letterSpacing = 1.8.sp, fontWeight = FontWeight.Bold)
                                    Spacer(Modifier.height(8.dp))
                                    Text("What shall we work on?", color = Color(0xFFEAF2FF), fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
                                    Text("Your messages are sent to your existing NOVA brain.", color = Color(0xFF9AACC4), fontSize = 13.sp)
                                }
                            }
                        }
                        items(messages) { message ->
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = if (message.fromUser) Arrangement.End else Arrangement.Start
                            ) {
                                Surface(
                                    modifier = Modifier.fillMaxWidth(0.9f),
                                    color = if (message.fromUser) Color(0xFF14345A) else Color(0xCC0C1A2D),
                                    shape = RoundedCornerShape(18.dp),
                                    border = BorderStroke(1.dp, if (message.fromUser) Color(0xFF28558A) else Color(0xFF1A3558))
                                ) {
                                    Text(
                                        message.text,
                                        modifier = Modifier.padding(14.dp),
                                        color = Color(0xFFE6F0FF),
                                        fontSize = 14.sp,
                                        lineHeight = 21.sp
                                    )
                                }
                            }
                        }
                        if (busy) {
                            item {
                                Text("NOVA is thinking...", color = Color(0xFF8ABEFF), fontSize = 12.sp, modifier = Modifier.padding(6.dp))
                            }
                        }
                    }
                    Spacer(Modifier.height(8.dp))
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        OutlinedTextField(
                            value = draft,
                            onValueChange = { draft = it },
                            modifier = Modifier.weight(1f),
                            placeholder = { Text("Message NOVA...") },
                            maxLines = 4,
                            enabled = !busy
                        )
                        Spacer(Modifier.width(8.dp))
                        Button(
                            onClick = { sendMessage() },
                            enabled = draft.isNotBlank() && !busy,
                            modifier = Modifier.size(54.dp),
                            contentPadding = androidx.compose.foundation.layout.PaddingValues(0.dp),
                            colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF2367B7))
                        ) {
                            Text("↑", fontSize = 23.sp)
                        }
                    }
                    Text(status, color = Color(0xFF7189A8), fontSize = 11.sp, modifier = Modifier.padding(top = 5.dp))
                }
            } else {
                NativeCard {
                    Text(
                        when (selectedTab) {
                            1 -> "MEMORY"
                            2 -> "TOOLS"
                            else -> "SETTINGS"
                        },
                        color = Color(0xFF8ABEFF),
                        fontSize = 10.sp,
                        letterSpacing = 1.8.sp,
                        fontWeight = FontWeight.Bold
                    )
                    Spacer(Modifier.height(9.dp))
                    Text(
                        when (selectedTab) {
                            1 -> "Your existing memories will be connected here next."
                            2 -> "Screen understanding and approved phone actions will be migrated here."
                            else -> "Native preferences and account controls will be added here."
                        },
                        color = Color(0xFFE6F0FF),
                        fontSize = 15.sp,
                        lineHeight = 22.sp
                    )
                }
                Spacer(Modifier.weight(1f))
            }
            Text(
                "NOVA • NATIVE ANDROID",
                color = Color(0xFF536985),
                fontSize = 10.sp,
                letterSpacing = 1.5.sp,
                modifier = Modifier.align(Alignment.CenterHorizontally).padding(top = 8.dp)
            )
        }
    }
}

@Composable
private fun NativeCard(content: @Composable ColumnScope.() -> Unit) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        color = Color(0xCC0C1A2D),
        shape = RoundedCornerShape(22.dp),
        border = BorderStroke(1.dp, Color(0xFF1A3558))
    ) {
        Column(Modifier.padding(18.dp), content = content)
    }
}
