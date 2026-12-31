package com.nova.screencontrol

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Path
import android.graphics.Rect
import org.json.JSONArray
import org.json.JSONObject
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
        // Deliberately do not cache screen content from background events.
        // A snapshot is collected only when the user explicitly requests one.
    }

    /**
     * Reads a bounded semantic snapshot of the currently active app.
     * This method is called only from an explicit user action; it does not
     * upload or retain the result. Password fields are always redacted.
     */
    fun readCurrentScreenSnapshot(): String {
        val root = rootInActiveWindow ?: return JSONObject()
            .put("ok", false)
            .put("error", "No active app window is available.")
            .toString()

        return try {
            val nodes = JSONArray()
            var visited = 0
            appendSnapshotNode(root, nodes, 0, intArrayOf(0), 80)
            val packageName = root.packageName?.toString().orEmpty()
            JSONObject()
                .put("ok", true)
                .put("package", packageName)
                .put("capturedAt", System.currentTimeMillis())
                .put("nodeCount", nodes.length())
                .put("nodes", nodes)
                .toString()
        } catch (error: Exception) {
            JSONObject()
                .put("ok", false)
                .put("error", error.message ?: "Could not read the active screen.")
                .toString()
        }
    }

    private fun appendSnapshotNode(
        node: AccessibilityNodeInfo,
        output: JSONArray,
        depth: Int,
        counter: IntArray,
        maxNodes: Int
    ) {
        if (depth > 12 || counter[0] >= maxNodes) return
        counter[0]++

        val bounds = Rect()
        node.getBoundsInScreen(bounds)
        val isPassword = node.isPassword
        val text = if (isPassword) "" else node.text?.toString().orEmpty().take(160)
        val description = if (isPassword) "" else node.contentDescription?.toString().orEmpty().take(160)

        if (text.isNotBlank() || description.isNotBlank() || node.isClickable ||
            node.isEditable || node.isScrollable || node.isCheckable) {
            output.put(JSONObject()
                .put("id", counter[0])
                .put("depth", depth)
                .put("class", node.className?.toString().orEmpty().take(100))
                .put("text", text)
                .put("description", description)
                .put("bounds", JSONArray(listOf(bounds.left, bounds.top, bounds.right, bounds.bottom)))
                .put("clickable", node.isClickable)
                .put("editable", node.isEditable)
                .put("scrollable", node.isScrollable)
                .put("checkable", node.isCheckable)
                .put("checked", node.isChecked)
                .put("enabled", node.isEnabled)
                .put("password", isPassword))
        }

        for (index in 0 until node.childCount) {
            if (counter[0] >= maxNodes) break
            val child = node.getChild(index) ?: continue
            appendSnapshotNode(child, output, depth + 1, counter, maxNodes)
        }
    }

    /**
     * Performs one accessibility click on a node from a fresh user-requested snapshot.
     * The caller must show the target to the user and obtain approval first.
     */
    fun clickSnapshotNode(snapshotId: Int, expectedPackage: String, expectedLabel: String): Boolean {
        if (snapshotId !in 1..80 || expectedPackage.isBlank() || expectedLabel.isBlank()) return false
        val root = rootInActiveWindow ?: return false
        val currentPackage = root.packageName?.toString().orEmpty()
        if (!currentPackage.equals(expectedPackage, ignoreCase = true)) return false
        val blockedPackageTerms = listOf("bank", "wallet", "payment", "finance", "upi", "paytm", "phonepe", "gpay", "googlepay")
        if (blockedPackageTerms.any { currentPackage.contains(it, ignoreCase = true) }) return false
        val blockedLabelTerms = listOf("pay", "payment", "transfer", "upi", "wallet", "purchase", "buy", "checkout", "delete", "remove", "erase", "logout", "log out", "sign out", "password", "pin", "otp", "submit", "send", "confirm", "place order")
        var visited = 0
        fun find(node: AccessibilityNodeInfo, depth: Int): AccessibilityNodeInfo? {
            if (depth > 12 || visited >= 80) return null
            visited++
            if (visited == snapshotId) return node
            for (index in 0 until node.childCount) {
                val child = node.getChild(index) ?: continue
                val match = find(child, depth + 1)
                if (match != null) return match
            }
            return null
        }
        val target = find(root, 0) ?: return false
        val currentLabel = (target.text?.toString().orEmpty().ifBlank { target.contentDescription?.toString().orEmpty() }).trim()
        if (!currentLabel.equals(expectedLabel.trim(), ignoreCase = true)) return false
        if (blockedLabelTerms.any { currentLabel.contains(it, ignoreCase = true) }) return false
        return target.isEnabled && target.isClickable &&
            target.performAction(AccessibilityNodeInfo.ACTION_CLICK)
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

    fun readCurrentScreenSnapshot(): String? {
        return activeService?.readCurrentScreenSnapshot()
    }

    fun clickSnapshotNode(snapshotId: Int, expectedPackage: String, expectedLabel: String): Boolean {
        return activeService?.clickSnapshotNode(snapshotId, expectedPackage, expectedLabel) ?: false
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
