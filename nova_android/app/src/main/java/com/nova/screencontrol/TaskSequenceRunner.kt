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
            "OPEN" -> a.size == 1 && a[0].matches(Regex("[A-Za-z][A-Za-z0-9_]*(\\\\.[A-Za-z][A-Za-z0-9_]*)+"))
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
        val succeeded = when (command.name) {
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
        }
        if (!succeeded) {
            running = false
            onFinished(false, "Task stopped at step ${index + 1}: ${command.name} failed. Check Accessibility permission, app availability, and focused field.")
            return
        }
        index++
        executeNext()
    }

    private fun completeGesture(completed: Boolean) {
        if (!running) return
        if (!completed) {
            running = false
            onFinished(false, "Task stopped at step ${index + 1}: Android rejected or cancelled the gesture.")
            return
        }
        index++
        handler.post { executeNext() }
    }
}
