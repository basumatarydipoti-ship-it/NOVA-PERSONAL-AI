package com.nova.screencontrol

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Path
import android.os.Bundle
import android.view.accessibility.AccessibilityNodeInfo
import android.view.accessibility.AccessibilityEvent

/**
 * User-enabled accessibility bridge.
 * Tap requests are explicit and originate from the companion app UI.
 */
class NovaAccessibilityService : AccessibilityService() {
    override fun onServiceConnected() {
        super.onServiceConnected()
        NovaTapController.attach(this)
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        // Screen structure observation is added in a later step.
    }

    override fun onInterrupt() {
        // No continuous action is running.
    }

    override fun onDestroy() {
        NovaTapController.detach(this)
        super.onDestroy()
    }

    fun swipe(fromX: Float, fromY: Float, toX: Float, toY: Float, durationMs: Long, onResult: (Boolean) -> Unit) {
        val path = Path().apply {
            moveTo(fromX, fromY)
            lineTo(toX, toY)
        }
        val gesture = GestureDescription.Builder()
            .addStroke(GestureDescription.StrokeDescription(path, 0, durationMs))
            .build()
        val accepted = dispatchGesture(gesture, object : GestureResultCallback() {
            override fun onCompleted(gestureDescription: GestureDescription?) {
                onResult(true)
            }

            override fun onCancelled(gestureDescription: GestureDescription?) {
                onResult(false)
            }
        }, null)
        if (!accepted) onResult(false)
    }

    fun performNavigationAction(action: Int): Boolean {
        return performGlobalAction(action)
    }

    fun typeIntoFocusedField(value: String): Boolean {
        if (value.isEmpty()) return false
        val focusedNode = rootInActiveWindow?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT) ?: return false
        if (!focusedNode.isEditable) return false
        val arguments = Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, value)
        }
        return focusedNode.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, arguments)
    }

    fun tapAt(x: Float, y: Float, onResult: (Boolean) -> Unit) {
        val path = Path().apply { moveTo(x, y) }
        val gesture = GestureDescription.Builder()
            .addStroke(GestureDescription.StrokeDescription(path, 0, 80))
            .build()
        val accepted = dispatchGesture(gesture, object : GestureResultCallback() {
            override fun onCompleted(gestureDescription: GestureDescription?) {
                onResult(true)
            }

            override fun onCancelled(gestureDescription: GestureDescription?) {
                onResult(false)
            }
        }, null)
        if (!accepted) onResult(false)
    }
}

object NovaTapController {
    @Volatile private var activeService: NovaAccessibilityService? = null

    fun attach(service: NovaAccessibilityService) {
        activeService = service
    }

    fun detach(service: NovaAccessibilityService) {
        if (activeService === service) activeService = null
    }

    fun tap(x: Float, y: Float, onResult: (Boolean) -> Unit) {
        val service = activeService
        if (service == null) {
            onResult(false)
            return
        }
        service.tapAt(x, y, onResult)
    }

    fun swipe(fromX: Float, fromY: Float, toX: Float, toY: Float, durationMs: Long, onResult: (Boolean) -> Unit) {
        val service = activeService
        if (service == null) {
            onResult(false)
            return
        }
        service.swipe(fromX, fromY, toX, toY, durationMs, onResult)
    }

    fun performNavigationAction(action: Int): Boolean {
        return activeService?.performNavigationAction(action) ?: false
    }

    fun typeIntoFocusedField(value: String): Boolean {
        return activeService?.typeIntoFocusedField(value) ?: false
    }

    fun isAvailable(): Boolean = activeService != null
}


class NovaTypeTextReceiver : android.content.BroadcastReceiver() {
    override fun onReceive(context: android.content.Context, intent: android.content.Intent) {
        val value = intent.getStringExtra(EXTRA_TEXT).orEmpty()
        val success = NovaTapController.typeIntoFocusedField(value)
        val manager = context.getSystemService(android.content.Context.NOTIFICATION_SERVICE) as android.app.NotificationManager
        val notification = android.app.Notification.Builder(context, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_menu_edit)
            .setContentTitle("NOVA text input")
            .setContentText(if (success) "Text entered into the focused field." else "No editable field was available.")
            .setAutoCancel(true)
            .build()
        manager.notify(4107, notification)
    }

    companion object {
        const val EXTRA_TEXT = "com.nova.screencontrol.EXTRA_TEXT"
        const val CHANNEL_ID = "nova_text_input"
    }
}
