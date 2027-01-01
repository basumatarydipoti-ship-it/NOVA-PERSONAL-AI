package com.nova.screencontrol.ui

import android.content.Context
import android.net.Uri
import com.nova.screencontrol.NovaFileCrypto
import com.nova.screencontrol.NovaSecurityManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.io.File
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

private data class NativeFileEntry(val file: File, val isDirectory: Boolean)

@Composable
fun NativeFileManagerScreen(authenticated: Boolean) {
    val context = LocalContext.current
    val root = remember { File(context.filesDir, "nova_workspace").apply { mkdirs() } }
    var currentFolder by remember { mutableStateOf(root) }
    var refreshKey by remember { mutableIntStateOf(0) }
    var editingFile by remember { mutableStateOf<File?>(null) }
    var draft by remember { mutableStateOf("") }
    var status by remember { mutableStateOf("Files are stored privately on this device.") }
    var dialogTarget by remember { mutableStateOf<File?>(null) }
    var renameValue by remember { mutableStateOf("") }
    var showRename by remember { mutableStateOf(false) }
    var showDelete by remember { mutableStateOf(false) }
    var versionsFile by remember { mutableStateOf<File?>(null) }
    var versionItems by remember { mutableStateOf<List<File>>(emptyList()) }

    fun relative(file: File): String = file.relativeTo(root).path.replace(File.separatorChar, '/')
    fun versionFolder(file: File): File {
        val key = relative(file).replace("/", "__").replace("\\", "_")
        return File(File(context.filesDir, "nova_versions"), key)
    }
    fun refresh() { refreshKey++ }
    fun uniqueName(base: String, directory: Boolean): File {
        var candidate = File(currentFolder, base)
        var index = 2
        while (candidate.exists()) {
            val dot = if (!directory) base.lastIndexOf('.') else -1
            val name = if (dot > 0) base.substring(0, dot) + " ($index)" + base.substring(dot) else "$base ($index)"
            candidate = File(currentFolder, name)
            index++
        }
        return candidate
    }
    fun saveVersion(file: File) {
        if (!file.isFile) return
        val folder = versionFolder(file)
        folder.mkdirs()
        val versions = folder.listFiles()?.filter { it.isFile }?.sortedBy { it.lastModified() }.orEmpty()
        val snapshot = File(folder, "v-${System.currentTimeMillis()}.txt")
        NovaFileCrypto.write(snapshot, NovaFileCrypto.read(file))
        val updated = folder.listFiles()?.filter { it.isFile }?.sortedBy { it.lastModified() }.orEmpty()
        updated.take((updated.size - 10).coerceAtLeast(0)).forEach { it.delete() }
    }
    fun exportZip(uri: Uri) {
        Thread {
            try {
                context.contentResolver.openOutputStream(uri)?.use { output ->
                    ZipOutputStream(output).use { zip ->
                        root.walkTopDown().filter { it.isFile }.forEach { file ->
                            val entryName = relative(file)
                            zip.putNextEntry(ZipEntry(entryName))
                            zip.write(NovaFileCrypto.read(file))
                            zip.closeEntry()
                        }
                    }
                } ?: throw IllegalStateException("Could not open the selected destination.")
            } catch (error: Exception) {
                android.util.Log.e("NOVA-Files", "ZIP export failed", error)
            }
        }.start()
        status = "ZIP export started. Check the selected save location."
    }

    val exportLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) { uri ->
        if (uri != null) exportZip(uri)
    }

    val entries = remember(currentFolder, refreshKey) {
        currentFolder.listFiles()?.filterNot { it.name.startsWith(".") }
            ?.sortedWith(compareBy<File> { !it.isDirectory }.thenBy { it.name.lowercase() })
            ?.map { NativeFileEntry(it, it.isDirectory) }.orEmpty()
    }

    Column(Modifier.fillMaxSize().padding(top = 16.dp, bottom = 8.dp)) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Column(Modifier.weight(1f)) {
                Text("File Manager", color = Color(0xFFEAF2FF), fontSize = 24.sp, fontWeight = FontWeight.SemiBold)
                Text("Native files · private device storage", color = Color(0xFF8CA2C0), fontSize = 11.sp)
            }
            TextButton(onClick = { exportLauncher.launch("NOVA-workspace.zip") }) {
                Text("Export ZIP", color = Color(0xFF8ABEFF), fontSize = 12.sp)
            }
        }
        Spacer(Modifier.height(10.dp))
        Surface(color = Color(0xFF0B1A2E), shape = RoundedCornerShape(13.dp), border = BorderStroke(1.dp, Color(0xFF1B3A60))) {
            Text(
                if (currentFolder == root) "NOVA / Workspace" else "NOVA / ${relative(currentFolder)}",
                color = Color(0xFF9FC8F5), fontSize = 11.sp, modifier = Modifier.fillMaxWidth().padding(12.dp)
            )
        }
        Spacer(Modifier.height(8.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = {
                val file = uniqueName("New file.txt", false)
                NovaFileCrypto.write(file, ByteArray(0))
                NovaSecurityManager.record("File created", "Encrypted workspace file created: ${file.name.take(48)}.")
                editingFile = file
                draft = ""
                refresh()
            }, colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF1C5FA8))) { Text("+ File") }
            Button(onClick = {
                uniqueName("New folder", true).mkdirs()
                NovaSecurityManager.record("Folder created", "Workspace folder created.")
                status = "Folder created."
                refresh()
            }, colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF153B63))) { Text("+ Folder") }
            if (currentFolder != root) {
                TextButton(onClick = { currentFolder = currentFolder.parentFile ?: root }) { Text("↑ Up", color = Color(0xFF8ABEFF)) }
            }
        }
        Text(status, color = Color(0xFF7892B5), fontSize = 10.sp, modifier = Modifier.padding(vertical = 6.dp))
        if (editingFile != null) {
            val file = editingFile!!
            Surface(Modifier.fillMaxSize(), color = Color(0xE60B1A2E), shape = RoundedCornerShape(18.dp), border = BorderStroke(1.dp, Color(0xFF1B3A60))) {
                Column(Modifier.padding(14.dp)) {
                    Text(file.name, color = Color(0xFFEAF2FF), fontSize = 16.sp, fontWeight = FontWeight.SemiBold)
                    Text("Text editor · up to 10 saved versions", color = Color(0xFF7892B5), fontSize = 10.sp)
                    Spacer(Modifier.height(8.dp))
                    OutlinedTextField(
                        value = draft, onValueChange = { draft = it }, modifier = Modifier.weight(1f).fillMaxWidth(),
                        placeholder = { Text("Write your file…") }, minLines = 8, maxLines = 30
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(onClick = {
                            try {
                                if (file.exists()) saveVersion(file)
                                NovaFileCrypto.write(file, draft.toByteArray(Charsets.UTF_8))
                                NovaSecurityManager.record("File saved", "Encrypted workspace file updated: ${file.name.take(48)}.")
                                status = "Saved ${file.name}."
                                editingFile = null
                                refresh()
                            } catch (error: Exception) { status = error.message ?: "Save failed." }
                        }, colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF246CC1))) { Text("Save") }
                        TextButton(onClick = {
                            val folder = versionFolder(file)
                            versionItems = folder.listFiles()?.filter { it.isFile }?.sortedByDescending { it.lastModified() }.orEmpty()
                            versionsFile = file
                        }) { Text("Versions", color = Color(0xFF8ABEFF)) }
                        TextButton(onClick = { editingFile = null }) { Text("Close", color = Color(0xFF9AAEC8)) }
                    }
                }
            }
        } else {
            if (entries.isEmpty()) {
                Surface(color = Color(0xE60B1A2E), shape = RoundedCornerShape(16.dp), border = BorderStroke(1.dp, Color(0xFF1B3A60))) {
                    Text("This folder is empty. Create a file or folder to get started.", color = Color(0xFFB2C4DC), fontSize = 13.sp, modifier = Modifier.fillMaxWidth().padding(18.dp))
                }
            } else {
                LazyColumn(verticalArrangement = Arrangement.spacedBy(7.dp), modifier = Modifier.weight(1f)) {
                    items(entries, key = { it.file.absolutePath }) { entry ->
                        Surface(color = Color(0xE60B1A2E), shape = RoundedCornerShape(15.dp), border = BorderStroke(1.dp, Color(0xFF173657))) {
                            Row(Modifier.fillMaxWidth().padding(start = 13.dp, end = 5.dp, top = 7.dp, bottom = 7.dp), verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) {
                                Column(Modifier.weight(1f).clickable {
                                    if (entry.isDirectory) currentFolder = entry.file
                                    else if (entry.file.length() > 2_000_000) status = "This file is too large for the text editor."
                                    else {
                                        try { editingFile = entry.file; draft = String(NovaFileCrypto.read(entry.file), Charsets.UTF_8)
                                            NovaSecurityManager.record("File opened", "Encrypted workspace file accessed: ${entry.file.name.take(48)}.") }
                                        catch (_: Exception) { status = "This file cannot be opened as text." }
                                    }
                                }.padding(vertical = 7.dp)) {
                                    Text((if (entry.isDirectory) "▰  " else "▤  ") + entry.file.name, color = Color(0xFFE3EDFC), fontSize = 13.sp, fontWeight = FontWeight.Medium, maxLines = 1)
                                    Text(if (entry.isDirectory) "Folder" else "${entry.file.length()} bytes · text file", color = Color(0xFF7189A8), fontSize = 9.sp)
                                }
                                TextButton(onClick = {
                                    dialogTarget = entry.file
                                    renameValue = entry.file.name
                                    showRename = true
                                }) { Text("Rename", color = Color(0xFF8ABEFF), fontSize = 10.sp) }
                                TextButton(onClick = { dialogTarget = entry.file; showDelete = true }) { Text("Delete", color = Color(0xFFFF91A3), fontSize = 10.sp) }
                            }
                        }
                    }
                }
            }
        }
    }

    if (showRename && dialogTarget != null) {
        AlertDialog(
            onDismissRequest = { showRename = false },
            title = { Text("Rename item") },
            text = { OutlinedTextField(value = renameValue, onValueChange = { renameValue = it }, singleLine = true) },
            confirmButton = { TextButton(onClick = {
                val target = dialogTarget!!
                val clean = renameValue.trim()
                if (clean.isNotBlank() && !clean.contains("/") && !clean.contains("\\") && !File(target.parentFile, clean).exists()) {
                    if (target.renameTo(File(target.parentFile, clean))) { status = "Renamed successfully."; NovaSecurityManager.record("File renamed", "Workspace item renamed.") } else status = "Rename failed."
                    refresh()
                } else status = "Choose a valid, unused name."
                showRename = false
            }) { Text("Rename") } },
            dismissButton = { TextButton(onClick = { showRename = false }) { Text("Cancel") } }
        )
    }
    if (showDelete && dialogTarget != null) {
        AlertDialog(
            onDismissRequest = { showDelete = false },
            title = { Text("Delete item?") },
            text = { Text("This permanently deletes ${dialogTarget!!.name} and its contents from this device.") },
            confirmButton = { TextButton(onClick = {
                val target = dialogTarget!!
                if (target.deleteRecursively()) { status = "Deleted."; NovaSecurityManager.record("File deleted", "Workspace item removed: ${target.name.take(48)}.") } else status = "Could not delete item."
                showDelete = false
                refresh()
            }) { Text("Delete", color = Color(0xFFCC526B)) } },
            dismissButton = { TextButton(onClick = { showDelete = false }) { Text("Cancel") } }
        )
    }
    if (versionsFile != null) {
        AlertDialog(
            onDismissRequest = { versionsFile = null },
            title = { Text("Saved versions") },
            text = {
                Column {
                    if (versionItems.isEmpty()) Text("No previous versions yet.")
                    versionItems.forEach { version ->
                        TextButton(onClick = {
                            try {
                                draft = String(NovaFileCrypto.read(version), Charsets.UTF_8)
                                NovaSecurityManager.record("File version opened", "A saved encrypted version was accessed.")
                                versionsFile = null
                                status = "Version loaded into editor. Save to restore it."
                            } catch (_: Exception) { status = "Could not read version." }
                        }) { Text(version.name, color = Color(0xFF246CC1)) }
                    }
                }
            },
            confirmButton = { TextButton(onClick = { versionsFile = null }) { Text("Close") } }
        )
    }
}
