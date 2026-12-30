package com.nova.screencontrol

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Path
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

    fun swipe(fromX: Float, fromY: Float, toX: Float, toY: Float, durationMs: Long, onResult: (Boolean) -> Unit) {\n        val service = activeService\n        if (service == null) { onResult(false); return }\n        service.swipe(fromX, fromY, toX, toY, durationMs, onResult)\n    }\n\n    fun isAvailable(): Boolean = activeService != null
}
