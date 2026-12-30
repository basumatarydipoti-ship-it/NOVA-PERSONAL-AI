package com.nova.screencontrol

import android.accessibilityservice.AccessibilityService
import android.os.Handler
import android.os.Looper

/**
 * Executes a short, user-authored sequence locally on the Android device.
 * Every sequence is started explicitly from the companion app.
 */
class TaskSequenceRunner(
    private val launchApp: (String) -> Boolean,
    private val onStatus: (String) -> Unit,
    private val onFinished: (Boolean, String) -> Unit
) {
    private val handler = Handler(Looper.getMainLooper())
    private var commands: List<Command> = emptyList()
    private var index = 0
    private var running = false
    private var gestureRetryCount = 0

    private data class Command(val name: String, val args: List<String>, val sourceLine: Int)

    fun start(script: String): Boolean {
        if (running) return false
        val lines = script.lines().mapIndexedNotNull { lineIndex, raw ->
            val trimmed = raw.trim()
            if (trimmed.isEmpty() || trimmed.startsWith("#")) null
            else Command(trimmed.substringBefore(' ').uppercase(), trimmed.substringAfter(' ', "").trim().split(Regex("\\s+")).filter { it.isNotEmpty() }, lineIndex + 1)
        }
        if (lines.isEmpty()) {
            onFinished(false, "Add at least one task command.")
            return false
        }
        if (lines.size > 20) {
            onFinished(false, "A task can contain at most 20 commands.")
            return false
        }
        val error = lines.firstNotNullOfOrNull { validate(it) }
        if (error != null) {
            onFinished(false, error)
            return false
        }
        commands = lines
        index = 0
        running = true
        executeNext()
        return true
    }

    fun cancel() {
        if (!running) return
        running = false
        handler.removeCallbacksAndMessages(null)
        onFinished(false, "Task stopped by user.")
    }

    private fun validate(command: Command): String? {
        val a = command.args
        val valid = when (command.name) {
            "BACK", "HOME", "RECENTS" -> a.isEmpty()
            "WAIT" -> a.size == 1 && a[0].toLongOrNull()?.let { it in 100L..10000L } == true
            "OPEN" -> a.size == 1 && a[0].matches(Regex("[A-Za-z][A-Za-z0-9_]*(\\.[A-Za-z][A-Za-z0-9_]*)+"))
            "TAP" -> a.size == 2 && a.all { value -> value.toFloatOrNull()?.let { it >= 0f } == true }
            "SWIPE" -> a.size == 5 && a.take(4).all { value -> value.toFloatOrNull()?.let { it >= 0f } == true } && a[4].toLongOrNull()?.let { it in 100L..2000L } == true
            "TYPE" -> command.args.isNotEmpty()
            else -> false
        }
        return if (valid) null else "Invalid command on line ${command.sourceLine}: ${command.name}"
    }

    private fun executeNext() {
        if (!running) return
        if (index >= commands.size) {
            running = false
            onFinished(true, "Task sequence completed.")
            return
        }
        val command = commands[index]
        onStatus("Step ${index + 1}/${commands.size}: ${command.name}")
        val a = command.args
        val succeeded = try { when (command.name) {
            "WAIT" -> {
                index++
                handler.postDelayed({ executeNext() }, a[0].toLong())
                return
            }
            "OPEN" -> launchApp(a[0])
            "BACK" -> NovaTapController.performNavigationAction(AccessibilityService.GLOBAL_ACTION_BACK)
            "HOME" -> NovaTapController.performNavigationAction(AccessibilityService.GLOBAL_ACTION_HOME)
            "RECENTS" -> NovaTapController.performNavigationAction(AccessibilityService.GLOBAL_ACTION_RECENTS)
            "TYPE" -> NovaTapController.typeIntoFocusedField(a.joinToString(" "))
            "TAP" -> {
                NovaTapController.tap(a[0].toFloat(), a[1].toFloat()) { completed -> completeGesture(completed) }
                return
            }
            "SWIPE" -> {
                NovaTapController.swipe(a[0].toFloat(), a[1].toFloat(), a[2].toFloat(), a[3].toFloat(), a[4].toLong()) { completed -> completeGesture(completed) }
                return
            }
            else -> false
        } } catch (error: Exception) {
            failCurrent("Unexpected error: " + (error.message ?: error.javaClass.simpleName) + ".")
            return
        }
        if (!succeeded) {
            failCurrent(commandFailureHint(command))
            return
        }
        gestureRetryCount = 0
        index++
        executeNext()
    }

    private fun completeGesture(completed: Boolean) {
        if (!running) return
        if (!completed) {
            if (gestureRetryCount < 1) {
                gestureRetryCount++
                onStatus("Gesture failed. Retrying once...")
                handler.postDelayed({ executeNextGestureAgain() }, 350L)
            } else {
                failCurrent("Android rejected the gesture twice. Check screen coordinates, display size, and Accessibility permission.")
            }
            return
        }
        gestureRetryCount = 0
        index++
        handler.post { executeNext() }
    }

    private fun executeNextGestureAgain() {
        if (!running || index >= commands.size) return
        val command = commands[index]
        val a = command.args
        try {
            when (command.name) {
                "TAP" -> NovaTapController.tap(a[0].toFloat(), a[1].toFloat()) { completeGesture(it) }
                "SWIPE" -> NovaTapController.swipe(a[0].toFloat(), a[1].toFloat(), a[2].toFloat(), a[3].toFloat(), a[4].toLong()) { completeGesture(it) }
                else -> failCurrent("Retry was not available for this action.")
            }
        } catch (error: Exception) {
            failCurrent("Gesture retry error: " + (error.message ?: error.javaClass.simpleName) + ".")
        }
    }

    private fun commandFailureHint(command: Command): String {
        val hint = when (command.name) {
            "OPEN" -> "Check that the app is installed and its package name is correct."
            "TYPE" -> "Focus an editable text field and check whether the target app allows accessibility text entry."
            "TAP", "SWIPE" -> "Check screen coordinates and Accessibility permission."
            else -> "Check Accessibility permission and Android system availability."
        }
        return "${command.name} failed. $hint"
    }

    private fun failCurrent(reason: String) {
        running = false
        handler.removeCallbacksAndMessages(null)
        onFinished(false, "Task stopped at step ${index + 1}: $reason")
    }
}
