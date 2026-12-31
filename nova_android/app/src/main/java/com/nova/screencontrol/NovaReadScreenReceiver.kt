package com.nova.screencontrol

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.os.Build

class NovaReadScreenReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent?) {
        val pending = goAsync()
        Thread {
            try {
                val snapshot = NovaTapController.readCurrentScreenSnapshot()
                    ?: throw IllegalStateException("NOVA Accessibility Service is not active.")
                val data = org.json.JSONObject(snapshot)
                if (!data.optBoolean("ok", false)) {
                    throw IllegalStateException(data.optString("error", "No active screen was available."))
                }
                val description = NovaApiClient.understandScreenStructure(snapshot)
                postResult(context, data.optString("package", "Current app"), description)
            } catch (error: Exception) {
                postResult(context, "Screen read failed", error.message ?: "NOVA could not read this screen.")
            } finally {
                pending.finish()
            }
        }.start()
    }

    private fun postResult(context: Context, title: String, message: String) {
        val manager = context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            manager.createNotificationChannel(
                NotificationChannel(CHANNEL_ID, "NOVA screen reading", NotificationManager.IMPORTANCE_HIGH)
            )
        }
        val notification = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(context, CHANNEL_ID)
        } else {
            @Suppress("DEPRECATION")
            Notification.Builder(context)
        }
        manager.notify(
            RESULT_NOTIFICATION_ID,
            notification
                .setSmallIcon(android.R.drawable.ic_menu_view)
                .setContentTitle("NOVA: $title")
                .setContentText(message.take(180))
                .setStyle(Notification.BigTextStyle().bigText(message.take(1500)))
                .setAutoCancel(true)
                .build()
        )
    }

    companion object {
        const val CHANNEL_ID = "nova_screen_read"
        private const val RESULT_NOTIFICATION_ID = 4209
    }
}
