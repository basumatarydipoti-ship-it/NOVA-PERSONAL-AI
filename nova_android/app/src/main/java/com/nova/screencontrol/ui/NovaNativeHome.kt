package com.nova.screencontrol.ui

import android.os.Handler
import android.os.Looper
import android.graphics.BitmapFactory
import android.net.Uri
import android.content.Intent
import android.content.ClipData
import android.content.ClipboardManager
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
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
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.DrawerValue
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalDrawerSheet
import androidx.compose.material3.ModalNavigationDrawer
import androidx.compose.material3.NavigationDrawerItem
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberDrawerState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.nova.screencontrol.NovaApiClient
import java.util.UUID
import kotlinx.coroutines.launch

private data class NativeChatMessage(val text: String, val fromUser: Boolean, val id: Int? = null)

private data class NativeNavItem(val title: String, val symbol: String)

@Composable
fun NovaNativeHome() {
    val appContext = LocalContext.current
    var avatarUri by rememberSaveable { mutableStateOf(appContext.getSharedPreferences("nova_profile", android.content.Context.MODE_PRIVATE).getString("avatar_uri", null)) }
    var masterAvatarUri by rememberSaveable { mutableStateOf(appContext.getSharedPreferences("nova_profile", android.content.Context.MODE_PRIVATE).getString("master_avatar_uri", null)) }
    var selectedTab by rememberSaveable { mutableStateOf("Chat") }
    var authenticated by remember { mutableStateOf(NovaApiClient.accessToken != null) }
    var password by remember { mutableStateOf("") }
    var draft by rememberSaveable { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("Sign in to connect to your NOVA account.") }
    val messages = rememberSaveable(
        saver = androidx.compose.runtime.saveable.listSaver(
            save = { state -> state.map { listOf(it.text, it.fromUser, it.id) } },
            restore = { restored ->
                mutableStateListOf<NativeChatMessage>().apply {
                    restored.forEach { item ->
                        val values = item as? List<*> ?: return@forEach
                        val text = values.getOrNull(0) as? String ?: return@forEach
                        val fromUser = values.getOrNull(1) as? Boolean ?: false
                        add(NativeChatMessage(text, fromUser, values.getOrNull(2) as? Int))
                    }
                }
            }
        )
    ) { mutableStateListOf<NativeChatMessage>() }
    val memories = remember { mutableStateListOf<NovaApiClient.SavedMemory>() }
    val conversations = remember { mutableStateListOf<NovaApiClient.ConversationSummary>() }
    var historyBusy by remember { mutableStateOf(false) }
    var historyStatus by remember { mutableStateOf("Your previous conversations appear here.") }
    var conversationPendingDelete by remember { mutableStateOf<NovaApiClient.ConversationSummary?>(null) }
    var viewingHistory by rememberSaveable { mutableStateOf(false) }
    var historyTitle by rememberSaveable { mutableStateOf("") }
    var memoryDraft by rememberSaveable { mutableStateOf("") }
    var memoryBusy by remember { mutableStateOf(false) }
    var memoryStatus by remember { mutableStateOf("Your saved memories stay in NOVA’s database.") }
    var conversationId by rememberSaveable { mutableStateOf(UUID.randomUUID().toString()) }
    val mainHandler = remember { Handler(Looper.getMainLooper()) }
    val drawerState = rememberDrawerState(DrawerValue.Closed)
    val scope = rememberCoroutineScope()
    val chatListState = rememberLazyListState()
    val navItems = listOf(
        NativeNavItem("Chat", "◈"),
        NativeNavItem("Memory", "✧"),
        NativeNavItem("History", "◷"),
        NativeNavItem("Tools", "⌘"),
        NativeNavItem("Settings", "⚙"),
        NativeNavItem("Voice", "♫"),
        NativeNavItem("Files", "▤")
    )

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


    fun refreshMemories() {
        if (!authenticated || memoryBusy) return
        memoryBusy = true
        memoryStatus = "Loading saved memories..."
        Thread {
            try {
                val loaded = NovaApiClient.listMemories()
                mainHandler.post {
                    memories.clear()
                    memories.addAll(loaded)
                    memoryBusy = false
                    memoryStatus = if (loaded.isEmpty()) "No saved memories yet." else "${loaded.size} saved memories"
                }
            } catch (error: Exception) {
                mainHandler.post {
                    memoryBusy = false
                    memoryStatus = error.message ?: "Could not load memories."
                }
            }
        }.start()
    }

    fun addMemory() {
        val content = memoryDraft.trim()
        if (content.isEmpty() || memoryBusy || !authenticated) return
        memoryBusy = true
        memoryStatus = "Saving memory..."
        Thread {
            try {
                val result = NovaApiClient.saveMemory(content)
                val loaded = NovaApiClient.listMemories()
                mainHandler.post {
                    memories.clear()
                    memories.addAll(loaded)
                    memoryDraft = ""
                    memoryBusy = false
                    memoryStatus = if (result == "already_saved") "That memory is already saved." else "Memory saved permanently."
                }
            } catch (error: Exception) {
                mainHandler.post {
                    memoryBusy = false
                    memoryStatus = error.message ?: "Could not save memory."
                }
            }
        }.start()
    }

    fun removeMemory(memoryId: Int) {
        if (memoryBusy || !authenticated) return
        memoryBusy = true
        memoryStatus = "Deleting memory..."
        Thread {
            try {
                NovaApiClient.deleteMemory(memoryId)
                val loaded = NovaApiClient.listMemories()
                mainHandler.post {
                    memories.clear()
                    memories.addAll(loaded)
                    memoryBusy = false
                    memoryStatus = "Memory deleted."
                }
            } catch (error: Exception) {
                mainHandler.post {
                    memoryBusy = false
                    memoryStatus = error.message ?: "Could not delete memory."
                }
            }
        }.start()
    }

    fun refreshHistory() {
        if (!authenticated || historyBusy) return
        historyBusy = true
        historyStatus = "Loading conversation history..."
        Thread {
            try {
                val loaded = NovaApiClient.listConversations()
                mainHandler.post {
                    conversations.clear()
                    conversations.addAll(loaded)
                    historyBusy = false
                    historyStatus = if (loaded.isEmpty()) "No saved conversations yet." else "${loaded.size} conversations"
                }
            } catch (error: Exception) {
                mainHandler.post {
                    historyBusy = false
                    historyStatus = error.message ?: "Could not load conversation history."
                }
            }
        }.start()
    }

    fun deleteConversation(item: NovaApiClient.ConversationSummary) {
        if (historyBusy || !authenticated) return
        historyBusy = true
        historyStatus = "Deleting conversation..."
        Thread {
            try {
                NovaApiClient.deleteConversation(item.conversationId)
                mainHandler.post {
                    conversations.removeAll { it.conversationId == item.conversationId }
                    if (conversationId == item.conversationId) {
                        messages.clear()
                        conversationId = UUID.randomUUID().toString()
                        viewingHistory = false
                        historyTitle = ""
                    }
                    historyBusy = false
                    historyStatus = if (conversations.isEmpty()) "No saved conversations yet." else "Conversation permanently deleted."
                }
            } catch (error: Exception) {
                mainHandler.post {
                    historyBusy = false
                    historyStatus = error.message ?: "Could not delete conversation."
                }
            }
        }.start()
    }

    fun openConversation(item: NovaApiClient.ConversationSummary) {
        if (historyBusy) return
        historyBusy = true
        historyStatus = "Opening conversation..."
        Thread {
            try {
                val loaded = NovaApiClient.getConversation(item.conversationId)
                mainHandler.post {
                    conversationId = item.conversationId
                    messages.clear()
                    loaded.forEach { messages.add(NativeChatMessage(it.content, it.role == "user", it.id)) }
                    historyTitle = item.title
                    viewingHistory = true
                    selectedTab = "Chat"
                    historyBusy = false
                    status = "Previous conversation loaded."
                    scope.launch { drawerState.close() }
                }
            } catch (error: Exception) {
                mainHandler.post {
                    historyBusy = false
                    historyStatus = error.message ?: "Could not open conversation."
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
                NovaApiClient.sendChat(prompt, conversationId)
                val saved = NovaApiClient.getConversation(conversationId)
                mainHandler.post {
                    messages.clear()
                    saved.forEach { messages.add(NativeChatMessage(it.content, it.role == "user", it.id)) }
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

    conversationPendingDelete?.let { item ->
        AlertDialog(
            onDismissRequest = { conversationPendingDelete = null },
            title = { Text("Delete conversation?") },
            text = { Text("This permanently deletes “${item.title}” and all its saved messages. This cannot be undone.") },
            confirmButton = {
                TextButton(onClick = {
                    conversationPendingDelete = null
                    deleteConversation(item)
                }) { Text("Delete", color = Color(0xFFFF91A3)) }
            },
            dismissButton = { TextButton(onClick = { conversationPendingDelete = null }) { Text("Cancel") } },
            containerColor = Color(0xFF171717),
            titleContentColor = Color(0xFFEAEAEA),
            textContentColor = Color(0xFFBDBDBD)
        )
    }

    ModalNavigationDrawer(
        drawerState = drawerState,
        drawerContent = {
            ModalDrawerSheet(
                drawerContainerColor = Color(0xFF050505),
                drawerContentColor = Color(0xFFF4F4F4)
            ) {
                Spacer(Modifier.height(24.dp))
                Row(
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    NovaBrandMark(size = 42.dp)
                    Spacer(Modifier.width(12.dp))
                    Column {
                        Text("NOVA", fontSize = 19.sp, letterSpacing = 2.sp, fontWeight = FontWeight.ExtraBold)
                        Text("PERSONAL AI", color = Color(0xFF9A9A9A), fontSize = 9.sp, letterSpacing = 2.sp)
                    }
                }
                Spacer(Modifier.height(22.dp))
                Text("YOUR WORKSPACE", color = Color(0xFF9A9A9A), fontSize = 10.sp, letterSpacing = 1.8.sp, fontWeight = FontWeight.Bold, modifier = Modifier.padding(start = 22.dp, bottom = 8.dp))
                navItems.forEach { item ->
                    if (item.title == "Voice") {
                        Spacer(Modifier.height(14.dp))
                        Text("MORE FEATURES", color = Color(0xFF9A9A9A), fontSize = 10.sp, letterSpacing = 1.8.sp, fontWeight = FontWeight.Bold, modifier = Modifier.padding(start = 22.dp, bottom = 8.dp))
                    }
                    NavigationDrawerItem(
                        label = { Text(item.title, fontWeight = if (selectedTab == item.title) FontWeight.SemiBold else FontWeight.Normal) },
                        icon = { Text(item.symbol, fontSize = 19.sp, color = if (selectedTab == item.title) Color(0xFFE5E5E5) else Color(0xFF9A9A9A)) },
                        selected = selectedTab == item.title,
                        onClick = {
                            selectedTab = item.title
                            if (item.title == "Memory") refreshMemories()
                            if (item.title == "History") refreshHistory()
                            scope.launch { drawerState.close() }
                        },
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 3.dp).height(58.dp),
                        colors = androidx.compose.material3.NavigationDrawerItemDefaults.colors(
                            selectedContainerColor = Color(0xFF252525),
                            unselectedContainerColor = Color.Transparent,
                            selectedTextColor = Color(0xFFEAEAEA),
                            unselectedTextColor = Color(0xFFB8B8B8)
                        )
                    )
                }
                Spacer(Modifier.weight(1f))
                androidx.compose.material3.HorizontalDivider(color = Color(0xFF383838), modifier = Modifier.padding(horizontal = 18.dp, vertical = 10.dp))
                Row(
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 18.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    NovaAvatar(size = 38.dp, imageUri = masterAvatarUri)
                    Spacer(Modifier.width(10.dp))
                    Column {
                        Text("Master", color = Color(0xFFEAEAEA), fontSize = 12.sp, fontWeight = FontWeight.Bold)
                        Text("● Private workspace", color = Color(0xFFCCCCCC), fontSize = 10.sp)
                    }
                }
                Spacer(Modifier.height(18.dp))
            }
        }
    ) {
        Scaffold(
            containerColor = Color(0xFF050505),
            topBar = { if (authenticated || selectedTab != "Chat") {
                Row(
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 10.dp, vertical = 8.dp).background(Color(0xFF111111), RoundedCornerShape(30.dp)).padding(horizontal = 12.dp, vertical = 12.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Surface(
                        onClick = { scope.launch { drawerState.open() } },
                        color = Color(0xFF171717),
                        shape = RoundedCornerShape(13.dp),
                        modifier = Modifier.size(42.dp)
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Text("☰", color = Color(0xFFE8E8E8), fontSize = 20.sp)
                        }
                    }
                    NovaAvatar(size = 46.dp, imageUri = avatarUri)
                    Spacer(Modifier.width(10.dp))
                    Column {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text("NOVA", color = Color(0xFFEAEAEA), fontSize = 16.sp, fontWeight = FontWeight.ExtraBold, letterSpacing = 1.8.sp)
                            Spacer(Modifier.width(5.dp))
                            Surface(shape = CircleShape, color = Color(0xFFEAEAEA), modifier = Modifier.size(17.dp)) { Box(contentAlignment = Alignment.Center) { Text("✓", color = Color(0xFF080808), fontSize = 11.sp, fontWeight = FontWeight.ExtraBold) } }
                        }
                        
                    }
                    Spacer(Modifier.weight(1f))
                    Surface(onClick = { selectedTab = "Voice" }, color = Color(0xFF171717), shape = RoundedCornerShape(18.dp), border = BorderStroke(1.dp, Color(0xFF555555))) {
                        Row(Modifier.padding(horizontal = 9.dp, vertical = 7.dp), verticalAlignment = Alignment.CenterVertically) {
                            Box(Modifier.size(6.dp).background(if (authenticated) Color(0xFFBDBDBD) else Color(0xFFBDBDBD), CircleShape))
                            Spacer(Modifier.width(6.dp))
                            Text("Live", color = Color(0xFFEAEAEA), fontSize = 11.sp, letterSpacing = 1.sp, fontWeight = FontWeight.SemiBold)
                        }
                    }
                    Spacer(Modifier.width(7.dp))
                    Surface(
                        onClick = {
                            messages.clear()
                            conversationId = UUID.randomUUID().toString()
                            viewingHistory = false
                            historyTitle = ""
                            draft = ""
                            status = "New conversation"
                        },
                        color = Color(0xFF171717),
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier.size(48.dp)
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Text("＋", color = Color(0xFFE8E8E8), fontSize = 25.sp)
                        }
                    }
                }
            } }
        ) { insets ->
            Column(
                modifier = Modifier.fillMaxSize().padding(insets).imePadding()
                    .background(Brush.verticalGradient(listOf(Color(0xFF101010), Color(0xFF080808), Color(0xFF050505))))
                    .padding(horizontal = 16.dp)
            ) {
                when (selectedTab) {
                    "Chat" -> {
                        if (!authenticated) {
                            Column(
                                modifier = Modifier.fillMaxSize().padding(bottom = 20.dp),
                                horizontalAlignment = Alignment.CenterHorizontally,
                                verticalArrangement = Arrangement.Center
                            ) {
                                NovaAvatar(size = 86.dp, imageUri = avatarUri)
                                Spacer(Modifier.height(26.dp))
                                Row(verticalAlignment = Alignment.CenterVertically) { Text("NOVA", color = Color(0xFFEAEAEA), fontSize = 29.sp, fontWeight = FontWeight.ExtraBold, letterSpacing = 2.sp); Spacer(Modifier.width(6.dp)); Surface(shape = CircleShape, color = Color(0xFFEAEAEA), modifier = Modifier.size(18.dp)) { Box(contentAlignment = Alignment.Center) { Text("✓", color = Color(0xFF080808), fontSize = 12.sp, fontWeight = FontWeight.ExtraBold) } } }
                                Spacer(Modifier.height(7.dp))
                                Text("PERSONAL AI", color = Color(0xFFAAAAAA), fontSize = 10.sp, letterSpacing = 2.4.sp)
                                Spacer(Modifier.height(28.dp))
                                NativeCard {
                                    
                                    Spacer(Modifier.height(8.dp))
                                    Text("Unlock NOVA", color = Color(0xFFEAEAEA), fontSize = 21.sp, fontWeight = FontWeight.SemiBold)
                                    
                                    Spacer(Modifier.height(14.dp))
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
                                        modifier = Modifier.fillMaxWidth().height(50.dp),
                                        shape = RoundedCornerShape(14.dp),
                                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF333333))
                                    ) {
                                        Text(if (busy) "Connecting..." else "UNLOCK NOVA", letterSpacing = 1.sp, fontWeight = FontWeight.SemiBold)
                                    }
                                    Text(status, color = Color(0xFFAAAAAA), fontSize = 11.sp, modifier = Modifier.padding(top = 8.dp))
                                }
                            }
                        } else {
                            if (viewingHistory) {
                                Row(Modifier.fillMaxWidth().padding(top = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                                    TextButton(onClick = {
                                        viewingHistory = false
                                        messages.clear()
                                        conversationId = UUID.randomUUID().toString()
                                        historyTitle = ""
                                    }) { Text("← New chat", color = Color(0xFFD8D8D8)) }
                                    Spacer(Modifier.weight(1f))
                                    Text("HISTORY", color = Color(0xFF9A9A9A), fontSize = 9.sp, letterSpacing = 1.4.sp)
                                }
                                Text(historyTitle, color = Color(0xFFEAEAEA), fontSize = 14.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.padding(start = 8.dp, bottom = 4.dp))
                            }
                            if (messages.isEmpty()) {
                                Column(
                                    modifier = Modifier.weight(1f).fillMaxWidth(),
                                    horizontalAlignment = Alignment.CenterHorizontally,
                                    verticalArrangement = Arrangement.Center
                                ) {
                                    NovaAvatar(size = 86.dp, imageUri = avatarUri)
                                    Spacer(Modifier.height(22.dp))
                                    Text("Hey, Master.", color = Color(0xFFEFEFEF), fontSize = 25.sp, fontWeight = FontWeight.Bold)
                                    Spacer(Modifier.height(8.dp))
                                    Text("Your personal AI.", color = Color(0xFFAAAAAA), fontSize = 14.sp, lineHeight = 20.sp)
                                    Spacer(Modifier.height(25.dp))
                                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                        listOf("Plan my day", "Content ideas").forEachIndexed { index, label ->
                                            Surface(
                                                onClick = {
                                                    draft = if (index == 0) "Help me plan my day." else "Give me ideas for content creation."
                                                    sendMessage()
                                                },
                                                color = Color(0xFF111111),
                                                shape = RoundedCornerShape(24.dp),
                                                border = BorderStroke(1.dp, Color(0xFF3B3B3B))
                                            ) {
                                                Text(label, color = Color(0xFFE0E0E0), fontSize = 11.sp, modifier = Modifier.padding(horizontal = 13.dp, vertical = 10.dp))
                                            }
                                        }
                                    }
                                    Spacer(Modifier.height(9.dp))
                                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                        listOf("Business thinking", "Teach me something").forEachIndexed { index, label ->
                                            Surface(
                                                onClick = {
                                                    draft = if (index == 0) "Help me think through a business idea." else "Explain something I'm trying to learn."
                                                    sendMessage()
                                                },
                                                color = Color(0xFF111111),
                                                shape = RoundedCornerShape(24.dp),
                                                border = BorderStroke(1.dp, Color(0xFF3B3B3B))
                                            ) {
                                                Text(label, color = Color(0xFFE0E0E0), fontSize = 11.sp, modifier = Modifier.padding(horizontal = 13.dp, vertical = 10.dp))
                                            }
                                        }
                                    }
                                }
                            } else {
                                LaunchedEffect(messages.size, busy) {
                                    if (messages.isNotEmpty()) {
                                        chatListState.animateScrollToItem(messages.lastIndex)
                                    }
                                }
                                LazyColumn(
                                    state = chatListState,
                                    modifier = Modifier.weight(1f).fillMaxWidth().padding(top = 16.dp),
                                    verticalArrangement = Arrangement.spacedBy(12.dp)
                                ) {
                                    items(messages) { message ->
                                        Column(
                                            modifier = Modifier.fillMaxWidth(),
                                            horizontalAlignment = if (message.fromUser) Alignment.End else Alignment.Start
                                        ) {
                                            Text(
                                                if (message.fromUser) "Master" else "NOVA",
                                                color = Color(0xFF929292),
                                                fontSize = 11.sp,
                                                modifier = Modifier.padding(
                                                    start = if (message.fromUser) 0.dp else 50.dp,
                                                    end = if (message.fromUser) 50.dp else 0.dp,
                                                    bottom = 5.dp
                                                )
                                            )
                                            var showMessageMenu by remember(message.id, message.text) { mutableStateOf(false) }
                                            Row(
                                                modifier = Modifier.fillMaxWidth(),
                                                horizontalArrangement = if (message.fromUser) Arrangement.End else Arrangement.Start,
                                                verticalAlignment = Alignment.Top
                                            ) {
                                                if (!message.fromUser) {
                                                    NovaAvatar(size = 38.dp, imageUri = avatarUri)
                                                    Spacer(Modifier.width(8.dp))
                                                }
                                                Surface(
                                                    modifier = Modifier.fillMaxWidth(if (message.fromUser) 0.78f else 0.84f),
                                                    color = if (message.fromUser) Color(0xFF1C1C1C) else Color(0xFF151515),
                                                    shape = RoundedCornerShape(22.dp),
                                                    border = BorderStroke(1.dp, if (message.fromUser) Color(0xFF484848) else Color(0xFF383838))
                                                ) {
                                                    Text(message.text, modifier = Modifier.padding(horizontal = 15.dp, vertical = 15.dp), color = Color(0xFFE6E6E6), fontSize = 14.sp, lineHeight = 22.sp)
                                                }
                                                if (message.fromUser) {
                                                    Spacer(Modifier.width(8.dp))
                                                    NovaAvatar(size = 38.dp, imageUri = masterAvatarUri)
                                                }
                                            }
                                            Row(
                                                modifier = Modifier.padding(
                                                    start = if (message.fromUser) 0.dp else 46.dp,
                                                    end = if (message.fromUser) 46.dp else 0.dp,
                                                    top = 4.dp
                                                ),
                                                horizontalArrangement = if (message.fromUser) Arrangement.End else Arrangement.Start,
                                                verticalAlignment = Alignment.CenterVertically
                                            ) {
                                                TextButton(onClick = {
                                                    val clipboard = appContext.getSystemService(android.content.Context.CLIPBOARD_SERVICE) as ClipboardManager
                                                    clipboard.setPrimaryClip(ClipData.newPlainText("NOVA message", message.text))
                                                    status = "Message copied."
                                                }) { Text("Copy", color = Color(0xFFAAAAAA), fontSize = 10.sp) }
                                                TextButton(onClick = {
                                                    val share = Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, message.text)
                                                    appContext.startActivity(Intent.createChooser(share, "Share message").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
                                                }) { Text("Share", color = Color(0xFFAAAAAA), fontSize = 10.sp) }
                                                TextButton(onClick = {
                                                    val id = message.id
                                                    if (id == null) status = "This message is not synced yet."
                                                    else Thread {
                                                        try {
                                                            NovaApiClient.deleteMessage(conversationId, id)
                                                            mainHandler.post {
                                                                messages.remove(message)
                                                                status = "Message permanently deleted."
                                                            }
                                                        } catch (error: Exception) {
                                                            mainHandler.post { status = error.message ?: "Could not delete message." }
                                                        }
                                                    }.start()
                                                }) { Text("Delete", color = Color(0xFFAAAAAA), fontSize = 10.sp) }
                                                Box {
                                                    TextButton(onClick = { showMessageMenu = true }) { Text("More ⋯", color = Color(0xFFAAAAAA), fontSize = 10.sp) }
                                                    DropdownMenu(expanded = showMessageMenu, onDismissRequest = { showMessageMenu = false }) {
                                                        DropdownMenuItem(text = { Text("Copy message") }, onClick = {
                                                            showMessageMenu = false
                                                            val clipboard = appContext.getSystemService(android.content.Context.CLIPBOARD_SERVICE) as ClipboardManager
                                                            clipboard.setPrimaryClip(ClipData.newPlainText("NOVA message", message.text))
                                                            status = "Message copied."
                                                        })
                                                        DropdownMenuItem(text = { Text("Share message") }, onClick = {
                                                            showMessageMenu = false
                                                            val share = Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, message.text)
                                                            appContext.startActivity(Intent.createChooser(share, "Share message").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
                                                        })
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if (busy) item { NovaTypingIndicator(modifier = Modifier.padding(start = 46.dp, top = 5.dp)) }
                                }
                            }
                            Surface(
                                color = Color(0xFF151515),
                                shape = RoundedCornerShape(24.dp),
                                border = BorderStroke(1.dp, Color(0xFF484848)),
                                modifier = Modifier.fillMaxWidth().padding(top = 10.dp, bottom = 8.dp)
                            ) {
                                Row(Modifier.padding(start = 8.dp, end = 7.dp, top = 7.dp, bottom = 7.dp), verticalAlignment = Alignment.CenterVertically) {
                                    Surface(onClick = { selectedTab = "Files" }, color = Color(0xFF171717), shape = CircleShape, border = BorderStroke(1.dp, Color(0xFF555555)), modifier = Modifier.size(48.dp)) { Box(contentAlignment = Alignment.Center) { Text("＋", color = Color.White, fontSize = 25.sp) } }
                                    Spacer(Modifier.width(7.dp))
                                    OutlinedTextField(
                                        value = draft,
                                        onValueChange = { draft = it },
                                        modifier = Modifier.weight(1f),
                                        placeholder = { Text("Message NOVA…", color = Color(0xFF999999)) },
                                        maxLines = 4,
                                        enabled = !busy,
                                        colors = androidx.compose.material3.OutlinedTextFieldDefaults.colors(
                                            focusedBorderColor = Color.Transparent,
                                            unfocusedBorderColor = Color.Transparent,
                                            disabledBorderColor = Color.Transparent,
                                            focusedContainerColor = Color.Transparent,
                                            unfocusedContainerColor = Color.Transparent
                                        )
                                    )
                                    Spacer(Modifier.width(5.dp))
                                    Surface(
                                        onClick = { selectedTab = "Voice" },
                                        color = Color(0xFF171717),
                                        shape = RoundedCornerShape(13.dp),
                                        modifier = Modifier.size(43.dp)
                                    ) {
                                        Box(contentAlignment = Alignment.Center) {
                                            Text("♩", color = Color(0xFFEAEAEA), fontSize = 21.sp)
                                        }
                                    }
                                    Spacer(Modifier.width(5.dp))
                                    Button(
                                        onClick = { sendMessage() },
                                        enabled = draft.isNotBlank() && !busy,
                                        modifier = Modifier.size(48.dp),
                                        contentPadding = androidx.compose.foundation.layout.PaddingValues(0.dp),
                                        shape = CircleShape,
                                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFE6E6E6))
                                    ) { Text("➤", color = Color(0xFF111111), fontSize = 22.sp, fontWeight = FontWeight.Bold) }
                                }
                            }
                            Text(status, color = Color(0xFF888888), fontSize = 10.sp, modifier = Modifier.align(Alignment.CenterHorizontally).padding(bottom = 6.dp))
                        }
                    }
                    "Memory" -> {
                        Column(Modifier.fillMaxSize().padding(top = 18.dp, bottom = 10.dp)) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                NovaAvatar(size = 52.dp, imageUri = avatarUri)
                                Spacer(Modifier.width(12.dp))
                                Column {
                                    Text("Memory", color = Color(0xFFEAEAEA), fontSize = 24.sp, fontWeight = FontWeight.SemiBold)
                                    Text("Permanent memories from your NOVA database", color = Color(0xFFAAAAAA), fontSize = 11.sp)
                                }
                            }
                            Spacer(Modifier.height(16.dp))
                            if (!authenticated) {
                                NativeCard { Text("Unlock NOVA in Chat to access your private saved memories.", color = Color(0xFFC7C7C7), fontSize = 14.sp) }
                            } else {
                                NativeCard {
                                    Text("SAVE A MEMORY", color = Color(0xFFE0E0E0), fontSize = 10.sp, letterSpacing = 1.7.sp, fontWeight = FontWeight.Bold)
                                    Spacer(Modifier.height(8.dp))
                                    OutlinedTextField(
                                        value = memoryDraft,
                                        onValueChange = { memoryDraft = it },
                                        modifier = Modifier.fillMaxWidth(),
                                        placeholder = { Text("Write something NOVA should remember…") },
                                        minLines = 2,
                                        maxLines = 4,
                                        enabled = !memoryBusy
                                    )
                                    Spacer(Modifier.height(9.dp))
                                    Button(
                                        onClick = { addMemory() },
                                        enabled = memoryDraft.isNotBlank() && !memoryBusy,
                                        modifier = Modifier.fillMaxWidth().height(46.dp),
                                        shape = RoundedCornerShape(13.dp),
                                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF333333))
                                    ) { Text(if (memoryBusy) "PLEASE WAIT…" else "SAVE MEMORY") }
                                }
                                Spacer(Modifier.height(12.dp))
                                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                                    Text("SAVED MEMORIES", color = Color(0xFFE0E0E0), fontSize = 10.sp, letterSpacing = 1.7.sp, fontWeight = FontWeight.Bold)
                                    Spacer(Modifier.weight(1f))
                                    TextButton(onClick = { refreshMemories() }, enabled = !memoryBusy) { Text("Refresh", color = Color(0xFFD8D8D8)) }
                                }
                                Text(memoryStatus, color = Color(0xFF9A9A9A), fontSize = 11.sp, modifier = Modifier.padding(bottom = 8.dp))
                                if (memories.isEmpty()) {
                                    NativeCard { Text(if (memoryBusy) "Loading…" else "No saved memories to show yet.", color = Color(0xFFC7C7C7), fontSize = 13.sp) }
                                } else {
                                    LazyColumn(verticalArrangement = Arrangement.spacedBy(9.dp), modifier = Modifier.weight(1f)) {
                                        items(memories, key = { it.id }) { memory ->
                                            NativeCard {
                                                Row(verticalAlignment = Alignment.CenterVertically) {
                                                    Text(memory.category.uppercase(), color = Color(0xFFE0E0E0), fontSize = 9.sp, letterSpacing = 1.2.sp, fontWeight = FontWeight.Bold)
                                                    Spacer(Modifier.weight(1f))
                                                    TextButton(onClick = { removeMemory(memory.id) }, enabled = !memoryBusy) {
                                                        Text("Delete", color = Color(0xFFFF91A3), fontSize = 11.sp)
                                                    }
                                                }
                                                Text(memory.content, color = Color(0xFFE5E5E5), fontSize = 13.sp, lineHeight = 19.sp)
                                                memory.createdAt?.let { Text(it.take(10), color = Color(0xFF888888), fontSize = 9.sp, modifier = Modifier.padding(top = 7.dp)) }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "History" -> {
                        Column(Modifier.fillMaxSize().padding(top = 18.dp, bottom = 10.dp)) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                NovaAvatar(size = 52.dp, imageUri = avatarUri)
                                Spacer(Modifier.width(12.dp))
                                Column {
                                    Text("History", color = Color(0xFFEAEAEA), fontSize = 24.sp, fontWeight = FontWeight.SemiBold)
                                    Text("Your saved conversations", color = Color(0xFFAAAAAA), fontSize = 11.sp)
                                }
                                Spacer(Modifier.weight(1f))
                                TextButton(onClick = { refreshHistory() }, enabled = !historyBusy) { Text("Refresh", color = Color(0xFFD8D8D8)) }
                            }
                            Spacer(Modifier.height(12.dp))
                            if (!authenticated) {
                                NativeCard { Text("Unlock NOVA in Chat to access your conversation history.", color = Color(0xFFC7C7C7), fontSize = 14.sp) }
                            } else {
                                Text(historyStatus, color = Color(0xFF9A9A9A), fontSize = 11.sp, modifier = Modifier.padding(bottom = 9.dp))
                                if (conversations.isEmpty()) {
                                    NativeCard { Text(if (historyBusy) "Loading…" else "No saved conversations to show yet.", color = Color(0xFFC7C7C7), fontSize = 13.sp) }
                                } else {
                                    LazyColumn(verticalArrangement = Arrangement.spacedBy(9.dp)) {
                                        items(conversations, key = { it.conversationId }) { item ->
                                            Surface(
                                                modifier = Modifier.fillMaxWidth().clickable { openConversation(item) },
                                                color = Color(0xFF111111),
                                                shape = RoundedCornerShape(19.dp),
                                                border = BorderStroke(1.dp, Color(0xFF3B3B3B))
                                            ) {
                                                Column(Modifier.padding(16.dp)) {
                                                    Row(verticalAlignment = Alignment.CenterVertically) {
                                                        Text(item.title, color = Color(0xFFEAEAEA), fontSize = 14.sp, fontWeight = FontWeight.SemiBold, maxLines = 2, modifier = Modifier.weight(1f))
                                                        TextButton(onClick = { conversationPendingDelete = item }, enabled = !historyBusy) {
                                                            Text("Delete", color = Color(0xFFFF91A3), fontSize = 11.sp)
                                                        }
                                                    }
                                                    Spacer(Modifier.height(5.dp))
                                                    Text(item.lastMessage, color = Color(0xFFAAAAAA), fontSize = 11.sp, maxLines = 2)
                                                    Spacer(Modifier.height(8.dp))
                                                    Text("${item.messageCount} messages", color = Color(0xFFBBBBBB), fontSize = 10.sp)
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "Voice" -> {
                        NativeVoiceScreen(authenticated = authenticated)
                    }
                    "Tools" -> {
                        NativeToolsScreen(authenticated = authenticated)
                    }
                    "Files" -> {
                        NativeFileManagerScreen(authenticated = authenticated)
                    }
                    "Settings" -> {
                        NativeSettingsScreen(
                            authenticated = authenticated,
                            avatarUri = masterAvatarUri,
                            novaAvatarUri = avatarUri,
                            onNovaAvatarChanged = { selected ->
                                avatarUri = selected
                                appContext.getSharedPreferences("nova_profile", android.content.Context.MODE_PRIVATE).edit().putString("avatar_uri", selected).apply()
                            },
                            onAvatarChanged = { selected ->
                                masterAvatarUri = selected
                                appContext.getSharedPreferences("nova_profile", android.content.Context.MODE_PRIVATE).edit().putString("master_avatar_uri", selected).apply()
                            },
                            onSignOut = {
                                NovaApiClient.clearSession()
                                authenticated = false
                                password = ""
                                messages.clear()
                                memories.clear()
                                conversations.clear()
                                viewingHistory = false
                                historyTitle = ""
                                conversationId = UUID.randomUUID().toString()
                                status = "Signed out of NOVA."
                                selectedTab = "Chat"
                            }
                        )
                    }
                    else -> {
                        Column(Modifier.fillMaxSize().padding(top = 26.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                            NovaAvatar(size = 94.dp, imageUri = avatarUri)
                            Spacer(Modifier.height(20.dp))
                            Text(selectedTab, color = Color(0xFFEAEAEA), fontSize = 25.sp, fontWeight = FontWeight.SemiBold)
                            Spacer(Modifier.height(8.dp))
                            NativeCard {
                                Text("This section is not available yet.", color = Color(0xFFC7C7C7), fontSize = 14.sp, lineHeight = 21.sp)
                            }
                            Spacer(Modifier.height(12.dp))
                            TextButton(onClick = { selectedTab = "Chat" }) { Text("Back to chat", color = Color(0xFFD8D8D8)) }
                        }
                    }
                }
            }
        }
    }
}

@Composable
fun NovaAvatar(size: androidx.compose.ui.unit.Dp, imageUri: String?) {
    val context = LocalContext.current
    val bitmap = remember(imageUri) {
        if (imageUri.isNullOrBlank()) null else try {
            context.contentResolver.openInputStream(Uri.parse(imageUri))?.use { BitmapFactory.decodeStream(it)?.asImageBitmap() }
        } catch (_: Exception) { null }
    }
    Surface(modifier = Modifier.size(size), shape = CircleShape, color = Color(0xFF171717), border = BorderStroke(1.dp, Color(0xFF777777))) {
        Box(contentAlignment = Alignment.Center) {
            if (bitmap != null) Image(bitmap = bitmap, contentDescription = "NOVA profile picture", modifier = Modifier.fillMaxSize())
            else Text("＋", color = Color(0xFFBDBDBD), fontSize = (size.value * 0.42f).sp, fontWeight = FontWeight.Light)
        }
    }
}

@Composable
private fun NovaBrandMark(size: androidx.compose.ui.unit.Dp) {
    Box(
        Modifier.size(size).background(
            Brush.linearGradient(listOf(Color(0xFF333333), Color(0xFF777777))),
            RoundedCornerShape(14.dp)
        ),
        contentAlignment = Alignment.Center
    ) {
        Text("N", color = Color.White, fontSize = (size.value * 0.48f).sp, fontWeight = FontWeight.ExtraBold)
    }
}

@Composable
fun NovaOrb(size: androidx.compose.ui.unit.Dp) {
    val transition = rememberInfiniteTransition(label = "nova-orb")
    val pulse by transition.animateFloat(
        initialValue = 0.88f,
        targetValue = 1.06f,
        animationSpec = infiniteRepeatable(animation = tween(2200, easing = FastOutSlowInEasing), repeatMode = RepeatMode.Reverse),
        label = "orb-pulse"
    )
    Box(Modifier.size(size), contentAlignment = Alignment.Center) {
        Canvas(Modifier.fillMaxSize()) {
            drawCircle(brush = Brush.radialGradient(listOf(Color(0x663B9CFF), Color(0x22316ED0), Color.Transparent)), radius = this.size.minDimension * 0.5f * pulse)
            drawCircle(brush = Brush.radialGradient(listOf(Color(0xFFEDEDED), Color(0xFF777777), Color(0xFF222222))), radius = this.size.minDimension * 0.34f * pulse)
            drawCircle(color = Color(0xFFFFFFFF).copy(alpha = 0.75f), radius = this.size.minDimension * 0.055f, center = center.copy(x = center.x - this.size.width * 0.07f, y = center.y - this.size.height * 0.08f))
        }
        Text("N", color = Color(0xFFE5F3FF), fontSize = (size.value * 0.27f).sp, fontWeight = FontWeight.Light)
    }
}

@Composable
private fun NativeCard(content: @Composable androidx.compose.foundation.layout.ColumnScope.() -> Unit) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        color = Color(0xFF111111),
        shape = RoundedCornerShape(22.dp),
        border = BorderStroke(1.dp, Color(0xFF3B3B3B))
    ) {
        Column(Modifier.padding(18.dp), content = content)
    }
}


@Composable
private fun NovaTypingIndicator(modifier: Modifier = Modifier) {
    val transition = rememberInfiniteTransition(label = "nova-typing-dots")
    Row(
        modifier = modifier,
        horizontalArrangement = Arrangement.spacedBy(5.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        repeat(3) { index ->
            val glow by transition.animateFloat(
                initialValue = 0.28f,
                targetValue = 1f,
                animationSpec = infiniteRepeatable(
                    animation = tween(durationMillis = 720, delayMillis = index * 170, easing = FastOutSlowInEasing),
                    repeatMode = RepeatMode.Reverse
                ),
                label = "typing-dot-$index"
            )
            Canvas(Modifier.size(15.dp)) {
                drawCircle(
                    color = Color.White.copy(alpha = glow * 0.22f),
                    radius = size.minDimension * 0.48f
                )
                drawCircle(
                    color = Color.White.copy(alpha = 0.55f + glow * 0.45f),
                    radius = size.minDimension * 0.23f
                )
            }
        }
    }
}
