package com.nova.screencontrol

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.media.projection.MediaProjectionManager
import android.os.Bundle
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

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        status = TextView(this).apply { text = "NOVA Screen Control. Sign in, start capture, then manually send a frame."; textSize = 16f; setPadding(0, 0, 0, 20) }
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
            startService(Intent(this@MainActivity, ScreenCaptureService::class.java).apply { action = ScreenCaptureService.ACTION_STOP })
            status.text = "Screen capture stopped."
        } }
        val layout = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(32, 40, 32, 32); addView(status); addView(passwordInput); addView(login); addView(start); addView(send); addView(understand); addView(tapXInput); addView(tapYInput); addView(enableAccessibility); addView(tap); addView(swipeStartX); addView(swipeStartY); addView(swipeEndX); addView(swipeEndY); addView(swipeDuration); addView(swipe); addView(clearRemote); addView(stop) }
        setContentView(layout)
    }

    override fun onDestroy() { io.shutdownNow(); super.onDestroy() }
}
