package com.nova.screencontrol

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import androidx.core.app.NotificationCompat
import java.util.concurrent.Executors

class ScreenMonitorService : Service() {
    private val handler = Handler(Looper.getMainLooper())
    private val io = Executors.newSingleThreadExecutor()
    @Volatile private var running = false
    @Volatile private var uploadInFlight = false
    @Volatile private var failureCount = 0

    private val tick: Runnable = object : Runnable {
        override fun run() {
            if (!running) return
            if (uploadInFlight) {
                handler.postDelayed(this, 1000L)
                return
            }
            if (NovaApiClient.accessToken.isNullOrBlank()) {
                updateNotification("Login expired or unavailable. Open NOVA and sign in again.")
                stopMonitoring()
                return
            }
            if (!hasValidatedInternet()) {
                updateNotification("Waiting for an internet connection. Sharing will resume when connected.")
                handler.postDelayed(this, 10000L)
                return
            }
            val snapshot = ScreenFrameStore.snapshot()
            if (snapshot == null) {
                updateNotification("Waiting for an active screen-capture frame.")
                handler.postDelayed(this, 2000L)
                return
            }
            uploadInFlight = true
            io.execute {
                var failure: String? = null
                try {
                    NovaApiClient.uploadFrame(snapshot.first, snapshot.second)
                    failureCount = 0
                } catch (error: Exception) {
                    failureCount = (failureCount + 1).coerceAtMost(4)
                    failure = error.message ?: "Upload failed."
                } finally {
                    if (!snapshot.first.isRecycled) snapshot.first.recycle()
                    uploadInFlight = false
                }
                handler.post {
                    if (running) {
                        if (failure == null) {
                            updateNotification("Screen sharing is active. Latest frame sent to NOVA.")
                            handler.postDelayed(tick, 4000L)
                        } else {
                            updateNotification("$failure Retrying ($failureCount/4).")
                            val delay = (4000L * (1L shl (failureCount - 1))).coerceAtMost(30000L)
                            handler.postDelayed(tick, delay)
                        }
                    }
                }
            }
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopMonitoring()
            return START_NOT_STICKY
        }
        if (NovaApiClient.accessToken.isNullOrBlank()) {
            stopSelf()
            return START_NOT_STICKY
        }
        createNotificationChannel()
        startForeground(NOTIFICATION_ID, buildNotification("Starting secure screen sharing…"))
        if (!running) {
            running = true
            handler.post(tick)
        }
        return START_NOT_STICKY
    }

    private fun hasValidatedInternet(): Boolean {
        val manager = getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val network = manager.activeNetwork ?: return false
        val capabilities = manager.getNetworkCapabilities(network) ?: return false
        return capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) &&
            capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                "NOVA background screen sharing",
                NotificationManager.IMPORTANCE_LOW
            )
            getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
        }
    }

    private fun buildNotification(message: String): Notification {
        val stopIntent = PendingIntent.getService(
            this,
            4120,
            Intent(this, ScreenMonitorService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_menu_view)
            .setContentTitle("NOVA screen sharing")
            .setContentText(message)
            .setStyle(NotificationCompat.BigTextStyle().bigText(message))
            .setOngoing(true)
            .addAction(android.R.drawable.ic_media_pause, "Stop sharing", stopIntent)
            .build()
    }

    private fun updateNotification(message: String) {
        val manager = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        manager.notify(NOTIFICATION_ID, buildNotification(message))
    }

    private fun stopMonitoring() {
        running = false
        handler.removeCallbacksAndMessages(null)
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        running = false
        handler.removeCallbacksAndMessages(null)
        io.shutdownNow()
        super.onDestroy()
    }

    companion object {
        const val ACTION_START = "com.nova.screencontrol.START_MONITOR"
        const val ACTION_STOP = "com.nova.screencontrol.STOP_MONITOR"
        private const val CHANNEL_ID = "nova_background_screen_sharing"
        private const val NOTIFICATION_ID = 4120
    }
}
