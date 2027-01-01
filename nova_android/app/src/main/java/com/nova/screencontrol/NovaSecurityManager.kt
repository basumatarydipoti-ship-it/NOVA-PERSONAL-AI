package com.nova.screencontrol

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

object NovaSecurityManager {
    private const val PREFS = "nova_security"
    private const val MAX_EVENTS = 50
    private const val MAX_FAILED_LOGINS = 5
    private const val LOCKOUT_MS = 60_000L
    private const val INACTIVITY_LOCK_MS = 5 * 60_000L

    @Volatile private var appContext: Context? = null

    fun initialize(context: Context) {
        appContext = context.applicationContext
        record("Security ready", "NOVA protection monitoring initialized.")
    }

    private fun prefs() = appContext?.getSharedPreferences(PREFS, Context.MODE_PRIVATE)

    @Synchronized
    fun record(event: String, detail: String) {
        val store = prefs() ?: return
        val old = try { JSONArray(store.getString("events", "[]")) } catch (_: Exception) { JSONArray() }
        val next = JSONArray()
        val start = (old.length() - MAX_EVENTS + 1).coerceAtLeast(0)
        for (i in start until old.length()) next.put(old.optJSONObject(i) ?: JSONObject())
        val stamp = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault()).format(Date())
        next.put(JSONObject().put("time", stamp).put("event", event.take(48)).put("detail", detail.take(120)))
        store.edit().putString("events", next.toString()).apply()
    }

    fun ensureLoginAllowed() {
        val store = prefs() ?: return
        val until = store.getLong("lock_until", 0L)
        val remaining = until - System.currentTimeMillis()
        if (remaining > 0L) {
            val seconds = (remaining + 999L) / 1000L
            throw IllegalStateException("Too many failed sign-in attempts. Try again in ${seconds}s.")
        }
        if (until != 0L) store.edit().putLong("lock_until", 0L).putInt("failed_logins", 0).apply()
    }

    fun recordLoginFailure(code: Int) {
        val store = prefs() ?: return
        val attempts = store.getInt("failed_logins", 0) + 1
        val locked = attempts >= MAX_FAILED_LOGINS
        store.edit()
            .putInt("failed_logins", if (locked) 0 else attempts)
            .putLong("lock_until", if (locked) System.currentTimeMillis() + LOCKOUT_MS else 0L)
            .apply()
        record("Failed sign-in", "Rejected login response HTTP $code; attempt $attempts.")
        if (locked) {
            record("Temporary protection", "Five failed sign-ins; new attempts paused for 60 seconds.")
            recordSuspiciousAccess("Five consecutive rejected sign-in attempts were recorded.")
        }
    }

    fun recordSuspiciousAccess(detail: String) {
        record("Suspicious access", detail)
    }

    fun recordLoginSuccess() {
        prefs()?.edit()?.putInt("failed_logins", 0)?.putLong("lock_until", 0L)?.apply()
        record("Sign-in successful", "NOVA account session opened.")
    }

    fun failedLoginCount(): Int = prefs()?.getInt("failed_logins", 0) ?: 0

    fun recentEvents(): List<String> {
        val store = prefs() ?: return emptyList()
        val events = try { JSONArray(store.getString("events", "[]")) } catch (_: Exception) { JSONArray() }
        return (events.length() - 1 downTo 0).mapNotNull { index ->
            val item = events.optJSONObject(index) ?: return@mapNotNull null
            val time = item.optString("time")
            val event = item.optString("event")
            val detail = item.optString("detail")
            if (event.isBlank()) null else "$time · $event — $detail"
        }
    }

    fun markBackground() {
        prefs()?.edit()?.putLong("background_at", System.currentTimeMillis())?.apply()
    }

    fun clearBackgroundMarker() {
        prefs()?.edit()?.remove("background_at")?.apply()
    }

    fun consumeInactivityLock(): Boolean {
        val store = prefs() ?: return false
        val backgroundAt = store.getLong("background_at", 0L)
        store.edit().remove("background_at").apply()
        return backgroundAt > 0L && System.currentTimeMillis() - backgroundAt >= INACTIVITY_LOCK_MS
    }
}
