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

object NovaApiClient {
    private const val BASE_URL = "https://nova-personal-ai-10.onrender.com"
    private val jsonType = "application/json".toMediaType()
    private val http = OkHttpClient.Builder()
        .callTimeout(65, TimeUnit.SECONDS)
        .build()

    @Volatile var accessToken: String? = null
        private set

    fun login(password: String): String {
        val payload = JSONObject().put("password", password).toString()
        val request = Request.Builder()
            .url("$BASE_URL/login")
            .post(payload.toRequestBody(jsonType))
            .build()

        http.newCall(request).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (!response.isSuccessful) {
                throw IllegalStateException(errorDetail(body, "Login failed (" + response.code + ")."))
            }
            val token = JSONObject(body).optString("access_token")
            if (token.isBlank()) throw IllegalStateException("NOVA did not return a session token.")
            accessToken = token
            return "Authenticated with NOVA."
        }
    }

    fun clearSession() {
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
