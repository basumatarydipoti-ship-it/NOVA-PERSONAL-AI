package com.nova.screencontrol

import android.app.AlarmManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.os.Build
import java.util.Calendar

object NovaReminderScheduler {
    const val MORNING = "nova.reminder.morning"
    const val WORKOUT = "nova.reminder.workout"
    private const val PREFS = "nova_native_reminders"
    private const val MORNING_ENABLED = "morning_enabled"
    private const val WORKOUT_ENABLED = "workout_enabled"
    private const val CHANNEL = "nova_daily_reminders"

    fun initialize(context: Context) {
        val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        if (!prefs.contains(MORNING_ENABLED)) prefs.edit().putBoolean(MORNING_ENABLED, true).apply()
        if (!prefs.contains(WORKOUT_ENABLED)) prefs.edit().putBoolean(WORKOUT_ENABLED, true).apply()
        scheduleAll(context)
    }

    fun isEnabled(context: Context, reminder: String): Boolean {
        val key = if (reminder == MORNING) MORNING_ENABLED else WORKOUT_ENABLED
        return context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getBoolean(key, true)
    }

    fun setEnabled(context: Context, reminder: String, enabled: Boolean) {
        val key = if (reminder == MORNING) MORNING_ENABLED else WORKOUT_ENABLED
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putBoolean(key, enabled).apply()
        if (enabled) schedule(context, reminder) else cancel(context, reminder)
    }

    fun scheduleAll(context: Context) {
        if (isEnabled(context, MORNING)) schedule(context, MORNING) else cancel(context, MORNING)
        if (isEnabled(context, WORKOUT)) schedule(context, WORKOUT) else cancel(context, WORKOUT)
    }

    private fun schedule(context: Context, reminder: String) {
        val alarmManager = context.getSystemService(AlarmManager::class.java) ?: return
        val morning = reminder == MORNING
        val hour = if (morning) 7 else 13
        val minute = 0
        val next = Calendar.getInstance().apply {
            set(Calendar.HOUR_OF_DAY, hour)
            set(Calendar.MINUTE, minute)
            set(Calendar.SECOND, 0)
            set(Calendar.MILLISECOND, 0)
            if (timeInMillis <= System.currentTimeMillis()) add(Calendar.DAY_OF_YEAR, 1)
        }
        val pending = reminderIntent(context, reminder)
        alarmManager.setAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, next.timeInMillis, pending)
    }

    private fun cancel(context: Context, reminder: String) {
        val alarmManager = context.getSystemService(AlarmManager::class.java) ?: return
        alarmManager.cancel(reminderIntent(context, reminder))
    }

    private fun reminderIntent(context: Context, reminder: String): PendingIntent {
        val intent = Intent(context, NovaReminderReceiver::class.java).setAction(reminder)
        val requestCode = if (reminder == MORNING) 701 else 1301
        return PendingIntent.getBroadcast(
            context, requestCode, intent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
    }

    internal fun showReminder(context: Context, reminder: String) {
        val manager = context.getSystemService(NotificationManager::class.java) ?: return
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            manager.createNotificationChannel(
                NotificationChannel(CHANNEL, "NOVA reminders", NotificationManager.IMPORTANCE_DEFAULT)
                    .apply { description = "Daily NOVA check-in and workout reminders." }
            )
        }
        val morning = reminder == MORNING
        val title = if (morning) "Good morning" else "Workout reminder"
        val body = if (morning) "Your day is waiting. Open NOVA and set your direction." else "Time for your workout. Keep your progress consistent."
        val openApp = PendingIntent.getActivity(
            context, 9001,
            Intent(context, NovaNativeActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val notification = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(context, CHANNEL)
        } else {
            @Suppress("DEPRECATION") Notification.Builder(context)
        }.setSmallIcon(android.R.drawable.ic_dialog_info)
            .setContentTitle(title)
            .setContentText(body)
            .setStyle(Notification.BigTextStyle().bigText(body))
            .setContentIntent(openApp)
            .setAutoCancel(true)
            .build()
        manager.notify(if (morning) 701 else 1301, notification)
    }
}

class NovaReminderReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent?) {
        val reminder = intent?.action ?: return
        if (reminder != NovaReminderScheduler.MORNING && reminder != NovaReminderScheduler.WORKOUT) return
        if (NovaReminderScheduler.isEnabled(context, reminder)) {
            NovaReminderScheduler.showReminder(context, reminder)
            NovaReminderScheduler.scheduleAll(context)
        }
    }
}

class NovaReminderBootReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent?) {
        if (intent?.action == Intent.ACTION_BOOT_COMPLETED ||
            intent?.action == Intent.ACTION_MY_PACKAGE_REPLACED) {
            NovaReminderScheduler.scheduleAll(context)
        }
    }
}
