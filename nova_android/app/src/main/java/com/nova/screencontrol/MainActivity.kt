package com.nova.screencontrol

import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.speech.RecognizerIntent
import android.media.projection.MediaProjectionManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.text.InputType
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.ContextCompat
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {
    private lateinit var status: TextView
    private lateinit var passwordInput: EditText
    private val io = Executors.newSingleThreadExecutor()
    private val monitorHandler = Handler(Looper.getMainLooper())
    @Volatile private var liveMonitoring = false
    @Volatile private var monitorUploadInFlight = false
    @Volatile private var monitorFailureCount = 0
    private var pendingTextForNotification: String? = null
    private var taskScriptEditor: EditText? = null
    private val voiceCommandLauncher = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        val spoken = result.data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)?.firstOrNull()?.trim().orEmpty()
        if (result.resultCode != Activity.RESULT_OK || spoken.isBlank()) {
            status.text = "No voice command was recognised."
        } else {
            val command = voicePhraseToTaskCommand(spoken)
            if (command == null) {
                status.text = "Heard: $spoken. Unsupported command; nothing was executed."
            } else {
                val editor = taskScriptEditor
                if (editor != null) {
                    val existing = editor.text.toString().trimEnd()
                    editor.setText(if (existing.isEmpty()) command else existing + "\n" + command)
                    status.text = "Voice command added for review: $command. Press Run task sequence when ready."
                }
            }
        }
    }

    private fun voicePhraseToTaskCommand(phrase: String): String? {
        val value = phrase.trim()
        return when (value.lowercase()) {
            "back", "go back", "press back" -> "BACK"
            "home", "go home", "press home" -> "HOME"
            "recent apps", "open recent apps", "show recent apps", "switch apps" -> "RECENTS"
            "open chrome", "launch chrome", "start chrome" -> "OPEN com.android.chrome"
            else -> when {
                value.startsWith("type ", ignoreCase = true) && value.length > 5 -> "TYPE " + value.substringAfter(' ').trim()
                Regex("^wait\\s+\\d+$", RegexOption.IGNORE_CASE).matches(value) -> {
                    val seconds = value.substringAfter(' ').trim().toLongOrNull() ?: return null
                    if (seconds !in 1L..10L) null else "WAIT " + (seconds * 1000L)
                }
                else -> null
            }
        }
    }
    private val notificationPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) pendingTextForNotification?.let { postTypingNotification(it) }
        else status.text = "Allow notifications to use the NOVA typing action."
    }

    private val capturePermission = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        if (result.resultCode == Activity.RESULT_OK && result.data != null) {
            val serviceIntent = Intent(this, ScreenCaptureService::class.java).apply {
                putExtra(ScreenCaptureService.EXTRA_RESULT_CODE, result.resultCode)
                putExtra(ScreenCaptureService.EXTRA_RESULT_DATA, result.data)
            }
            ContextCompat.startForegroundService(this, serviceIntent)
            status.text = "Capture active. Frames stay on this phone until you send one."
        } else status.text = "Screen capture permission was not granted."
    }

    private fun launchInstalledApp(packageName: String): Boolean {
        val normalized = packageName.trim()
        if (normalized.isEmpty() || !normalized.matches(Regex("[A-Za-z][A-Za-z0-9_]*(\\\\.[A-Za-z][A-Za-z0-9_]*)+"))) {
            status.text = "Enter a valid Android package name, for example com.android.chrome."
            return false
        }
        val launchIntent = packageManager.getLaunchIntentForPackage(normalized)
        if (launchIntent == null) {
            status.text = "No launchable installed app found for: $normalized"
            return false
        }
        return try {
            launchIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            startActivity(launchIntent)
            status.text = "Opening $normalized."
            true
        } catch (error: Exception) {
            status.text = error.message ?: "Android could not open that app."
            false
        }
    }

    private fun runGlobalNavigation(action: Int, label: String) {
        if (!NovaTapController.isAvailable()) {
            status.text = "Enable NOVA Accessibility Service first, then return here."
            return
        }
        val completed = NovaTapController.performNavigationAction(action)
        status.text = if (completed) "$label command sent to Android." else "Android did not complete $label."
    }

    private val monitorTick = object : Runnable {
        override fun run() {
            if (!liveMonitoring) return
            if (monitorUploadInFlight) {
                monitorHandler.postDelayed(this, 1000L)
                return
            }
            val snapshot = ScreenFrameStore.snapshot()
            if (snapshot == null) {
                status.text = "Live monitoring is waiting for the first captured frame."
                monitorHandler.postDelayed(this, 1500L)
                return
            }
            monitorUploadInFlight = true
            io.execute {
                var message = "Live monitoring: frame sent to NOVA."
                var failed = false
                try {
                    NovaApiClient.uploadFrame(snapshot.first, snapshot.second)
                    monitorFailureCount = 0
                } catch (error: Exception) {
                    failed = true
                    monitorFailureCount = (monitorFailureCount + 1).coerceAtMost(4)
                    message = error.message ?: "Live monitoring upload failed."
                } finally {
                    if (!snapshot.first.isRecycled) snapshot.first.recycle()
                    monitorUploadInFlight = false
                }
                runOnUiThread {
                    if (liveMonitoring) {
                        status.text = if (failed) "$message Retrying automatically; failure ${monitorFailureCount}/4." else message
                        val delay = if (failed) (4000L * (1L shl (monitorFailureCount - 1))).coerceAtMost(30000L) else 4000L
                        monitorHandler.postDelayed(monitorTick, delay)
                    }
                }
            }
        }
    }

    private fun startLiveMonitoring() {
        if (NovaApiClient.accessToken.isNullOrBlank()) {
            status.text = "Sign in to NOVA before starting live monitoring."
            return
        }
        if (liveMonitoring) {
            status.text = "Live monitoring is already running."
            return
        }
        AlertDialog.Builder(this)
            .setTitle("Allow live screen sharing?")
            .setMessage("While enabled, NOVA will receive a new screen image approximately every 4 seconds. Notifications, messages, account details and other visible content may be included. Keep this off on private screens. You can stop sharing at any time.")
            .setNegativeButton("Cancel", null)
            .setPositiveButton("Start sharing") { _, _ ->
                liveMonitoring = true
                status.text = "Live monitoring started. Press Stop to end screen sharing."
                monitorHandler.post(monitorTick)
            }
            .show()
    }

    private fun stopLiveMonitoring() {
        liveMonitoring = false
        monitorFailureCount = 0
        monitorHandler.removeCallbacks(monitorTick)
        status.text = "Live monitoring stopped. No further frames will be sent."
    }

    private fun postTypingNotification(value: String) {
        val manager = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            manager.createNotificationChannel(
                NotificationChannel(NovaTypeTextReceiver.CHANNEL_ID, "NOVA text input", NotificationManager.IMPORTANCE_HIGH)
            )
        }
        val intent = Intent(this, NovaTypeTextReceiver::class.java).apply {
            putExtra(NovaTypeTextReceiver.EXTRA_TEXT, value)
        }
        val pendingIntent = PendingIntent.getBroadcast(
            this, 4107, intent, PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val notification = Notification.Builder(this, NovaTypeTextReceiver.CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_menu_edit)
            .setContentTitle("NOVA is ready to type")
            .setContentText("Switch to the target app, focus its text field, then tap TYPE.")
            .setAutoCancel(true)
            .addAction(Notification.Action.Builder(android.R.drawable.ic_menu_edit, "TYPE", pendingIntent).build())
            .build()
        manager.notify(4107, notification)
        status.text = "Typing notification ready. Switch to the target app, focus a text field, then tap TYPE in the notification."
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        status = TextView(this).apply { text = "NOVA Screen Control. Sign in, start capture, then manually send a frame."; textSize = 16f; setPadding(0, 0, 0, 20) }
        val taskRunner = TaskSequenceRunner(
            launchApp = { packageName -> launchInstalledApp(packageName) },
            onStatus = { message -> runOnUiThread { status.text = message } },
            onFinished = { success, message -> runOnUiThread { status.text = message } }
        )
        passwordInput = EditText(this).apply { hint = "NOVA login password"; inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD }
        val login = Button(this).apply {
            text = "Sign in to NOVA"
            setOnClickListener {
                val password = passwordInput.text.toString()
                if (password.isBlank()) { status.text = "Enter your NOVA password."; return@setOnClickListener }
                isEnabled = false
                io.execute {
                    try { val message = NovaApiClient.login(password); runOnUiThread { status.text = message; isEnabled = true; passwordInput.text.clear() } }
                    catch (error: Exception) { runOnUiThread { status.text = error.message ?: "Login failed."; isEnabled = true } }
                }
            }
        }
        val start = Button(this).apply { text = "Start screen capture"; setOnClickListener {
            val manager = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
            capturePermission.launch(manager.createScreenCaptureIntent())
        } }
        val send = Button(this).apply {
            text = "Send latest frame to NOVA"
            setOnClickListener {
                val snapshot = ScreenFrameStore.snapshot()
                if (snapshot == null) { status.text = "No captured frame yet. Start screen capture first."; return@setOnClickListener }
                isEnabled = false; status.text = "Sending one screen frame..."
                io.execute {
                    try { val result = NovaApiClient.uploadFrame(snapshot.first, snapshot.second); runOnUiThread { status.text = "NOVA received the frame (" + result + ")."; isEnabled = true } }
                    catch (error: Exception) { runOnUiThread { status.text = error.message ?: "Upload failed."; isEnabled = true } }
                    finally { if (!snapshot.first.isRecycled) snapshot.first.recycle() }
                }
            }
        }
        val startMonitor = Button(this).apply {
            text = "Start live screen monitoring"
            setOnClickListener { startLiveMonitoring() }
        }
        val stopMonitor = Button(this).apply {
            text = "Stop live screen monitoring"
            setOnClickListener { stopLiveMonitoring() }
        }
        val understand = Button(this).apply {
            text = "Ask NOVA what is on screen"
            setOnClickListener {
                isEnabled = false
                status.text = "NOVA is analysing the latest uploaded frame..."
                io.execute {
                    try {
                        val description = NovaApiClient.understandLatestFrame()
                        runOnUiThread { status.text = description; isEnabled = true }
                    } catch (error: Exception) {
                        runOnUiThread { status.text = error.message ?: "Screen analysis failed."; isEnabled = true }
                    }
                }
            }
        }
        val appPackageInput = EditText(this).apply {
            hint = "App package (example: com.android.chrome)"
            inputType = InputType.TYPE_CLASS_TEXT
        }
        val launchApp = Button(this).apply {
            text = "Open installed app"
            setOnClickListener { launchInstalledApp(appPackageInput.text.toString()) }
        }
        val taskScriptInput = EditText(this).apply {
            hint = "One command per line: OPEN, WAIT, TAP, SWIPE, TYPE, BACK, HOME, RECENTS"
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
            minLines = 5
        }
        taskScriptEditor = taskScriptInput
        val speakTask = Button(this).apply {
            text = "Speak task command"
            setOnClickListener {
                val speechIntent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                    putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                    putExtra(RecognizerIntent.EXTRA_PROMPT, "Say back, home, recent apps, open Chrome, type text, or wait seconds")
                }
                try {
                    voiceCommandLauncher.launch(speechIntent)
                } catch (error: Exception) {
                    status.text = "Android speech recognition is unavailable on this device."
                }
            }
        }
        val runTask = Button(this).apply {
            text = "Run task sequence"
            setOnClickListener {
                val script = taskScriptInput.text.toString()
                if (script.length > 4000) {
                    status.text = "Task script is too long. Keep it under 4000 characters."
                    return@setOnClickListener
                }
                if (!NovaTapController.isAvailable()) {
                    status.text = "Enable NOVA Accessibility Service before running a task sequence."
                    return@setOnClickListener
                }
                val commandCount = script.lines().count { it.trim().isNotEmpty() && !it.trim().startsWith("#") }
                if (commandCount == 0 || commandCount > 20) {
                    status.text = "Review the task: it must contain 1–20 commands."
                    return@setOnClickListener
                }
                val containsTyping = script.lines().any { it.trim().startsWith("TYPE ", ignoreCase = true) }
                val warning = if (containsTyping) {
                    "This task includes text entry. Check the destination app and focused field. Taps may also activate purchases, send messages, or delete content. Run only commands you have reviewed.\n\n"
                } else {
                    "Taps and navigation can change app state or activate buttons. Run only commands you have reviewed.\n\n"
                }
                AlertDialog.Builder(this@MainActivity)
                    .setTitle("Review before NOVA acts")
                    .setMessage(warning + script.take(1400))
                    .setNegativeButton("Cancel", null)
                    .setPositiveButton("Run reviewed task") { _, _ ->
                        if (!NovaTapController.isAvailable()) {
                            status.text = "Accessibility service is no longer available."
                        } else {
                            isEnabled = false
                            val started = taskRunner.start(script)
                            isEnabled = true
                            if (!started) status.text = "Task was not started. Check the validation message."
                        }
                    }
                    .show()
            }
        }
        val stopTask = Button(this).apply {
            text = "Stop task sequence"
            setOnClickListener { taskRunner.cancel() }
        }
        val back = Button(this).apply {
            text = "Android Back"
            setOnClickListener { runGlobalNavigation(android.accessibilityservice.AccessibilityService.GLOBAL_ACTION_BACK, "Back") }
        }
        val home = Button(this).apply {
            text = "Android Home"
            setOnClickListener { runGlobalNavigation(android.accessibilityservice.AccessibilityService.GLOBAL_ACTION_HOME, "Home") }
        }
        val recents = Button(this).apply {
            text = "Android Recent Apps"
            setOnClickListener { runGlobalNavigation(android.accessibilityservice.AccessibilityService.GLOBAL_ACTION_RECENTS, "Recent Apps") }
        }
        val tapXInput = EditText(this).apply {
            hint = "Tap X coordinate (pixels)"
            inputType = InputType.TYPE_CLASS_NUMBER
        }
        val tapYInput = EditText(this).apply {
            hint = "Tap Y coordinate (pixels)"
            inputType = InputType.TYPE_CLASS_NUMBER
        }
        val enableAccessibility = Button(this).apply {
            text = "Enable NOVA accessibility service"
            setOnClickListener { startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)) }
        }
        val tap = Button(this).apply {
            text = "Tap at X, Y"
            setOnClickListener {
                val x = tapXInput.text.toString().toFloatOrNull()
                val y = tapYInput.text.toString().toFloatOrNull()
                val metrics = resources.displayMetrics
                if (x == null || y == null || x < 0f || y < 0f || x >= metrics.widthPixels || y >= metrics.heightPixels) {
                    status.text = "Enter valid screen coordinates. Screen size: ${metrics.widthPixels} × ${metrics.heightPixels} pixels."
                    return@setOnClickListener
                }
                if (!NovaTapController.isAvailable()) {
                    status.text = "Enable NOVA Accessibility Service first, then return here."
                    return@setOnClickListener
                }
                isEnabled = false
                status.text = "Sending one tap at (${x.toInt()}, ${y.toInt()})..."
                NovaTapController.tap(x, y) { completed ->
                    runOnUiThread {
                        status.text = if (completed) "Tap gesture completed at (${x.toInt()}, ${y.toInt()})." else "Android did not complete the tap gesture."
                        isEnabled = true
                    }
                }
            }
        }
        val swipeStartX = EditText(this).apply { hint = "Swipe start X"; inputType = InputType.TYPE_CLASS_NUMBER }
        val swipeStartY = EditText(this).apply { hint = "Swipe start Y"; inputType = InputType.TYPE_CLASS_NUMBER }
        val swipeEndX = EditText(this).apply { hint = "Swipe end X"; inputType = InputType.TYPE_CLASS_NUMBER }
        val swipeEndY = EditText(this).apply { hint = "Swipe end Y"; inputType = InputType.TYPE_CLASS_NUMBER }
        val swipeDuration = EditText(this).apply {
            hint = "Swipe duration in milliseconds (300–1200)"
            inputType = InputType.TYPE_CLASS_NUMBER
            setText("450")
        }
        val swipe = Button(this).apply {
            text = "Swipe from X1, Y1 to X2, Y2"
            setOnClickListener {
                val x1 = swipeStartX.text.toString().toFloatOrNull()
                val y1 = swipeStartY.text.toString().toFloatOrNull()
                val x2 = swipeEndX.text.toString().toFloatOrNull()
                val y2 = swipeEndY.text.toString().toFloatOrNull()
                val duration = swipeDuration.text.toString().toLongOrNull()
                val metrics = resources.displayMetrics
                val validPoints = listOf(x1, y1, x2, y2).all { it != null && it >= 0f } &&
                    x1!! < metrics.widthPixels && x2!! < metrics.widthPixels &&
                    y1!! < metrics.heightPixels && y2!! < metrics.heightPixels
                if (!validPoints || duration == null || duration !in 100L..2000L) {
                    status.text = "Enter valid screen coordinates and a duration from 100 to 2000 ms."
                    return@setOnClickListener
                }
                if (!NovaTapController.isAvailable()) {
                    status.text = "Enable NOVA Accessibility Service first, then return here."
                    return@setOnClickListener
                }
                isEnabled = false
                status.text = "Sending swipe gesture..."
                NovaTapController.swipe(x1!!, y1!!, x2!!, y2!!, duration) { completed ->
                    runOnUiThread {
                        status.text = if (completed) "Swipe gesture completed." else "Android did not complete the swipe gesture."
                        isEnabled = true
                    }
                }
            }
        }
        val typeTextInput = EditText(this).apply {
            hint = "Text to type into another app"
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
            minLines = 2
        }
        val prepareTyping = Button(this).apply {
            text = "Prepare text typing notification"
            setOnClickListener {
                val value = typeTextInput.text.toString()
                if (value.isEmpty()) {
                    status.text = "Enter text before preparing the typing action."
                    return@setOnClickListener
                }
                pendingTextForNotification = value
                if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS) != android.content.pm.PackageManager.PERMISSION_GRANTED) {
                    notificationPermission.launch(android.Manifest.permission.POST_NOTIFICATIONS)
                } else {
                    postTypingNotification(value)
                }
            }
        }
        val clearRemote = Button(this).apply {
            text = "Clear frame stored by NOVA"
            setOnClickListener {
                isEnabled = false
                io.execute {
                    try {
                        val result = NovaApiClient.clearRemoteFrame()
                        runOnUiThread { status.text = "NOVA frame storage: " + result; isEnabled = true }
                    } catch (error: Exception) {
                        runOnUiThread { status.text = error.message ?: "Could not clear frame."; isEnabled = true }
                    }
                }
            }
        }
        val stop = Button(this).apply { text = "Stop screen capture"; setOnClickListener {
            stopLiveMonitoring()
            startService(Intent(this@MainActivity, ScreenCaptureService::class.java).apply { action = ScreenCaptureService.ACTION_STOP })
            status.text = "Screen capture stopped."
        } }
        val layout = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(32, 40, 32, 32); addView(status); addView(passwordInput); addView(login); addView(start); addView(send); addView(startMonitor); addView(stopMonitor); addView(understand); addView(appPackageInput); addView(launchApp); addView(taskScriptInput); addView(speakTask); addView(runTask); addView(stopTask); addView(back); addView(home); addView(recents); addView(tapXInput); addView(tapYInput); addView(enableAccessibility); addView(tap); addView(swipeStartX); addView(swipeStartY); addView(swipeEndX); addView(swipeEndY); addView(swipeDuration); addView(swipe); addView(typeTextInput); addView(prepareTyping); addView(clearRemote); addView(stop) }
        setContentView(layout)
    }

    override fun onDestroy() { stopLiveMonitoring(); io.shutdownNow(); super.onDestroy() }
}
