package com.nova.screencontrol

import android.graphics.Bitmap
import android.util.Base64
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.util.concurrent.TimeUnit
import java.util.UUID

object NovaApiClient {
    private const val BASE_URL = "https://nova-personal-ai-10.onrender.com"
    private val jsonType = "application/json".toMediaType()
    private val http = OkHttpClient.Builder()
        .callTimeout(65, TimeUnit.SECONDS)
        .build()

    @Volatile var accessToken: String? = null
        private set

    private val runtimeSessionId: String = UUID.randomUUID().toString()

    fun reportRuntimeEvent(event: String) {
        val token = accessToken ?: return
        val payload = JSONObject()
            .put("event", event)
            .put("session_id", runtimeSessionId)
            .toString()
        Thread {
            try {
                val request = Request.Builder()
                    .url("$BASE_URL/runtime/event")
                    .header("Authorization", "Bearer $token")
                    .post(payload.toRequestBody(jsonType))
                    .build()
                http.newCall(request).execute().use { response ->
                    if (!response.isSuccessful) {
                        android.util.Log.w("NOVA_RUNTIME", "Runtime event rejected: " + response.code)
                    }
                }
            } catch (error: Exception) {
                android.util.Log.w("NOVA_RUNTIME", "Runtime event could not be delivered", error)
            }
        }.start()
    }

    fun login(password: String): String {
        NovaSecurityManager.ensureLoginAllowed()
        val payload = JSONObject().put("password", password).toString()
        val request = Request.Builder()
            .url("$BASE_URL/login")
            .post(payload.toRequestBody(jsonType))
            .build()

        http.newCall(request).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (!response.isSuccessful) {
                if (response.code == 401 || response.code == 403) NovaSecurityManager.recordLoginFailure(response.code)
                throw IllegalStateException(errorDetail(body, "Login failed (" + response.code + ")."))
            }
            val token = JSONObject(body).optString("access_token")
            if (token.isBlank()) throw IllegalStateException("NOVA did not return a session token.")
            accessToken = token
            NovaSecurityManager.recordLoginSuccess()
            reportRuntimeEvent("session_start")
            return "Authenticated with NOVA."
        }
    }

    fun clearSession() {
        if (accessToken != null) NovaSecurityManager.record("Session ended", "NOVA session was signed out or locked.")
        reportRuntimeEvent("sign_out")
        accessToken = null
    }

    fun sendChat(message: String, conversationId: String): String {
        val token = accessToken ?: throw IllegalStateException("Log in to NOVA first.")
        val cleanMessage = message.trim()
        if (cleanMessage.isEmpty()) throw IllegalArgumentException("Message cannot be empty.")
        val payload = JSONObject()
            .put("message", cleanMessage)
            .put("conversation_id", conversationId)
            .toString()
        val request = Request.Builder()
            .url("$BASE_URL/chat")
            .header("Authorization", "Bearer $token")
            .post(payload.toRequestBody(jsonType))
            .build()

        http.newCall(request).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (!response.isSuccessful) {
                throw IllegalStateException(errorDetail(body, "Chat failed (" + response.code + ")."))
            }
            val json = JSONObject(body)
            val reply = json.optString("reply", json.optString("response", json.optString("message")))
            if (reply.isBlank()) throw IllegalStateException("NOVA returned an empty reply.")
            return reply
        }
    }

    private fun errorDetail(body: String, fallback: String): String {
        return try {
            JSONObject(body).optString("detail").takeIf { it.isNotBlank() } ?: fallback
        } catch (_: Exception) {
            fallback
        }
    }


    data class ConversationSummary(
        val conversationId: String,
        val title: String,
        val lastMessage: String,
        val updatedAt: String?,
        val messageCount: Int
    )

    data class ConversationMessage(
        val id: Int,
        val role: String,
        val content: String,
        val createdAt: String?
    )

    fun listConversations(): List<ConversationSummary> {
        val token = accessToken ?: throw IllegalStateException("Log in to NOVA first.")
        val request = Request.Builder().url("$BASE_URL/history")
            .header("Authorization", "Bearer $token").get().build()
        http.newCall(request).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (!response.isSuccessful) throw IllegalStateException(errorDetail(body, "History loading failed (" + response.code + ")."))
            val records = JSONObject(body).optJSONArray("conversations") ?: org.json.JSONArray()
            return (0 until records.length()).mapNotNull { index ->
                val item = records.optJSONObject(index) ?: return@mapNotNull null
                ConversationSummary(
                    conversationId = item.optString("conversation_id"),
                    title = item.optString("title").ifBlank { "Conversation" },
                    lastMessage = item.optString("last_message"),
                    updatedAt = item.optString("updated_at").takeIf { it.isNotBlank() && it != "null" },
                    messageCount = item.optInt("message_count")
                )
            }
        }
    }

    fun deleteConversation(conversationId: String) {
        val token = accessToken ?: throw IllegalStateException("Log in to NOVA first.")
        val request = Request.Builder()
            .url("$BASE_URL/history/$conversationId")
            .header("Authorization", "Bearer $token")
            .delete()
            .build()
        http.newCall(request).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (!response.isSuccessful) throw IllegalStateException(errorDetail(body, "Conversation delete failed (" + response.code + ")."))
        }
    }

    fun getConversation(conversationId: String): List<ConversationMessage> {
        val token = accessToken ?: throw IllegalStateException("Log in to NOVA first.")
        val request = Request.Builder().url("$BASE_URL/history/$conversationId")
            .header("Authorization", "Bearer $token").get().build()
        http.newCall(request).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (!response.isSuccessful) throw IllegalStateException(errorDetail(body, "Conversation loading failed (" + response.code + ")."))
            val records = JSONObject(body).optJSONArray("messages") ?: org.json.JSONArray()
            return (0 until records.length()).mapNotNull { index ->
                val item = records.optJSONObject(index) ?: return@mapNotNull null
                ConversationMessage(
                    id = item.optInt("id"),
                    role = item.optString("role"),
                    content = item.optString("content"),
                    createdAt = item.optString("created_at").takeIf { it.isNotBlank() && it != "null" }
                )
            }
        }
    }

    data class SavedMemory(
        val id: Int,
        val category: String,
        val content: String,
        val createdAt: String?
    )

    fun listMemories(): List<SavedMemory> {
        val token = accessToken ?: throw IllegalStateException("Log in to NOVA first.")
        val request = Request.Builder()
            .url("$BASE_URL/memory")
            .header("Authorization", "Bearer $token")
            .get()
            .build()
        http.newCall(request).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (!response.isSuccessful) throw IllegalStateException(errorDetail(body, "Memory loading failed (" + response.code + ")."))
            val records = JSONObject(body).optJSONArray("memories") ?: org.json.JSONArray()
            return (0 until records.length()).mapNotNull { index ->
                val item = records.optJSONObject(index) ?: return@mapNotNull null
                SavedMemory(
                    id = item.optInt("id"),
                    category = item.optString("category", "general"),
                    content = item.optString("content"),
                    createdAt = item.optString("created_at").takeIf { it.isNotBlank() }
                )
            }
        }
    }

    fun saveMemory(content: String, category: String = "general"): String {
        val token = accessToken ?: throw IllegalStateException("Log in to NOVA first.")
        val payload = JSONObject().put("category", category).put("content", content.trim()).toString()
        val request = Request.Builder()
            .url("$BASE_URL/memory")
            .header("Authorization", "Bearer $token")
            .post(payload.toRequestBody(jsonType))
            .build()
        http.newCall(request).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (!response.isSuccessful) throw IllegalStateException(errorDetail(body, "Memory save failed (" + response.code + ")."))
            return JSONObject(body).optString("status", "saved")
        }
    }

    fun deleteMessage(conversationId: String, messageId: Int) {
        val token = accessToken ?: throw IllegalStateException("Log in to NOVA first.")
        val request = Request.Builder()
            .url("$BASE_URL/history/$conversationId/message/$messageId")
            .header("Authorization", "Bearer $token")
            .delete()
            .build()
        http.newCall(request).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (!response.isSuccessful) throw IllegalStateException(errorDetail(body, "Message delete failed (" + response.code + ")."))
        }
    }

    fun deleteMemory(memoryId: Int) {
        val token = accessToken ?: throw IllegalStateException("Log in to NOVA first.")
        val request = Request.Builder()
            .url("$BASE_URL/memory/$memoryId")
            .header("Authorization", "Bearer $token")
            .delete()
            .build()
        http.newCall(request).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (!response.isSuccessful) throw IllegalStateException(errorDetail(body, "Memory delete failed (" + response.code + ")."))
        }
    }


    fun verifyGoogleDriveBackup(): JSONObject {
        val token = accessToken ?: throw IllegalStateException("Log in to NOVA first.")
        val request = Request.Builder()
            .url("$BASE_URL/google/backup/verify")
            .header("Authorization", "Bearer $token")
            .get()
            .build()
        http.newCall(request).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (!response.isSuccessful) throw IllegalStateException(errorDetail(body, "Google Drive verification failed (" + response.code + ")."))
            return JSONObject(body)
        }
    }

    fun sendLiveCall(message: String, conversationId: String): String {
        val token = accessToken ?: throw IllegalStateException("Log in to NOVA first.")
        val cleanMessage = message.trim()
        if (cleanMessage.isEmpty()) throw IllegalArgumentException("Message cannot be empty.")
        val payload = JSONObject()
            .put("message", cleanMessage)
            .put("conversation_id", conversationId)
            .toString()
        val request = Request.Builder()
            .url("$BASE_URL/live-call")
            .header("Authorization", "Bearer $token")
            .post(payload.toRequestBody(jsonType))
            .build()
        http.newCall(request).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (!response.isSuccessful) throw IllegalStateException(errorDetail(body, "Live Call failed (" + response.code + ")."))
            val reply = JSONObject(body).optString("reply")
            if (reply.isBlank()) throw IllegalStateException("NOVA returned an empty Live Call response.")
            return reply
        }
    }

    fun synthesizeSpeech(text: String): ByteArray {
        val token = accessToken ?: throw IllegalStateException("Log in to NOVA first.")
        val cleanText = text.trim()
        if (cleanText.isEmpty() || cleanText.length > 3000) {
            throw IllegalArgumentException("Speech text must contain 1–3000 characters.")
        }
        val payload = JSONObject().put("text", cleanText).toString()
        val request = Request.Builder()
            .url("$BASE_URL/tts")
            .header("Authorization", "Bearer $token")
            .post(payload.toRequestBody(jsonType))
            .build()
        http.newCall(request).execute().use { response ->
            if (!response.isSuccessful) {
                val body = response.body?.string().orEmpty()
                throw IllegalStateException(errorDetail(body, "Speech generation failed (" + response.code + ")."))
            }
            return response.body?.bytes()?.takeIf { it.isNotEmpty() }
                ?: throw IllegalStateException("NOVA returned empty audio.")
        }
    }

    fun streamSpeech(text: String, output: java.io.OutputStream) {
        try {
            val token = accessToken ?: throw IllegalStateException("Log in to NOVA first.")
            val cleanText = text.trim()
            if (cleanText.isEmpty() || cleanText.length > 3000) {
                throw IllegalArgumentException("Speech text must contain 1–3000 characters.")
            }
            val payload = JSONObject().put("text", cleanText).toString()
            val request = Request.Builder()
                .url("$BASE_URL/tts")
                .header("Authorization", "Bearer $token")
                .post(payload.toRequestBody(jsonType))
                .build()
            http.newCall(request).execute().use { response ->
                if (!response.isSuccessful) {
                    val body = response.body?.string().orEmpty()
                    throw IllegalStateException(errorDetail(body, "Speech generation failed (" + response.code + ")."))
                }
                val source = response.body?.byteStream()
                    ?: throw IllegalStateException("NOVA returned an empty audio stream.")
                source.use { input ->
                    val buffer = ByteArray(8192)
                    while (true) {
                        val count = input.read(buffer)
                        if (count < 0) break
                        output.write(buffer, 0, count)
                        output.flush()
                    }
                }
            }
        } finally {
            try { output.close() } catch (_: Exception) {}
        }
    }

    fun uploadFrame(bitmap: Bitmap, capturedAt: Long): String {
        val token = accessToken ?: throw IllegalStateException("Log in to NOVA first.")
        val output = ByteArrayOutputStream()
        if (!bitmap.compress(Bitmap.CompressFormat.JPEG, 55, output)) {
            throw IllegalStateException("Could not encode screen frame.")
        }
        val encoded = Base64.encodeToString(output.toByteArray(), Base64.NO_WRAP)
        val payload = JSONObject().put("image_base64", encoded).put("captured_at", capturedAt / 1000L).toString()
        val request = Request.Builder()
            .url("$BASE_URL/screen/frame")
            .header("Authorization", "Bearer $token")
            .post(payload.toRequestBody(jsonType))
            .build()
        http.newCall(request).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (!response.isSuccessful) throw IllegalStateException(errorDetail(body, "Frame upload failed (" + response.code + ")."))
            return JSONObject(body).optString("status", "received")
        }
    }

    fun understandLatestFrame(): String {
        val token = accessToken ?: throw IllegalStateException("Log in to NOVA first.")
        val request = Request.Builder()
            .url("$BASE_URL/screen/understand")
            .header("Authorization", "Bearer $token")
            .post("{}".toRequestBody(jsonType))
            .build()
        http.newCall(request).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (!response.isSuccessful) throw IllegalStateException(errorDetail(body, "Screen analysis failed (" + response.code + ")."))
            return JSONObject(body).optString("description", "NOVA returned no screen description.")
        }
    }

    fun understandScreenStructure(snapshotJson: String): String {
        val token = accessToken ?: throw IllegalStateException("Log in to NOVA first.")
        if (snapshotJson.isBlank() || snapshotJson.length > 30000) {
            throw IllegalStateException("Screen structure is empty or too large.")
        }
        val payload = JSONObject().put("snapshot_json", snapshotJson).toString()
        val request = Request.Builder()
            .url("$BASE_URL/screen/structure/understand")
            .header("Authorization", "Bearer $token")
            .post(payload.toRequestBody(jsonType))
            .build()
        http.newCall(request).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (!response.isSuccessful) throw IllegalStateException(errorDetail(body, "Screen understanding failed (" + response.code + ")."))
            return JSONObject(body).optString("description", "NOVA returned no screen description.")
        }
    }

    fun clearRemoteFrame(): String {
        val token = accessToken ?: throw IllegalStateException("Log in to NOVA first.")
        val request = Request.Builder()
            .url("$BASE_URL/screen/frame")
            .header("Authorization", "Bearer $token")
            .delete()
            .build()
        http.newCall(request).execute().use { response ->
            if (!response.isSuccessful) throw IllegalStateException("Clear failed (" + response.code + ").")
            return "cleared"
        }
    }
}
