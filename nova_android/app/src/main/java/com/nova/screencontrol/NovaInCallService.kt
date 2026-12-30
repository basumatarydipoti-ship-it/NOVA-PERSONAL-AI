package com.nova.screencontrol

import android.app.Activity
import android.os.Bundle
import android.telecom.Call
import android.telecom.InCallService
import android.view.Gravity
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView

class NovaInCallService : InCallService() {
    override fun onCallAdded(call: Call) {
        super.onCallAdded(call)
        activeCall = call
        call.registerCallback(callCallback)
        val intent = android.content.Intent(this, IncomingCallActivity::class.java).apply {
            addFlags(android.content.Intent.FLAG_ACTIVITY_NEW_TASK or android.content.Intent.FLAG_ACTIVITY_SINGLE_TOP)
        }
        try {
            startActivity(intent)
        } catch (_: Exception) {
            // Telecom still owns the call if Android blocks this screen launch.
        }
    }

    override fun onCallRemoved(call: Call) {
        call.unregisterCallback(callCallback)
        if (activeCall === call) activeCall = null
        super.onCallRemoved(call)
    }

    private val callCallback = object : Call.Callback() {
        override fun onStateChanged(call: Call, state: Int) {
            if (activeCall === call) IncomingCallActivity.refreshCurrentScreen()
        }
    }

    companion object {
        @Volatile var activeCall: Call? = null
            private set

        fun answer() {
            activeCall?.takeIf { it.state == Call.STATE_RINGING }
                ?.answer(android.telecom.VideoProfile.STATE_AUDIO_ONLY)
        }

        fun reject() {
            activeCall?.disconnect()
        }

        fun currentNumber(): String =
            activeCall?.details?.handle?.schemeSpecificPart ?: "Unknown caller"

        fun currentState(): Int = activeCall?.state ?: Call.STATE_DISCONNECTED
    }
}

class IncomingCallActivity : Activity() {
    private lateinit var caller: TextView
    private lateinit var state: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (android.os.Build.VERSION.SDK_INT >= 27) {
            setShowWhenLocked(true)
            setTurnScreenOn(true)
        } else {
            @Suppress("DEPRECATION")
            window.addFlags(WindowManager.LayoutParams.FLAG_SHOW_WHEN_LOCKED or WindowManager.LayoutParams.FLAG_TURN_SCREEN_ON)
        }

        caller = TextView(this).apply { textSize = 25f; gravity = Gravity.CENTER }
        state = TextView(this).apply { textSize = 16f; gravity = Gravity.CENTER }
        val answer = Button(this).apply {
            text = "Answer"
            setOnClickListener { NovaInCallService.answer(); refresh() }
        }
        val reject = Button(this).apply {
            text = "Reject"
            setOnClickListener { NovaInCallService.reject(); finish() }
        }
        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setPadding(32, 48, 32, 48)
            addView(TextView(this@IncomingCallActivity).apply {
                text = "NOVA"; textSize = 30f; gravity = Gravity.CENTER
            })
            addView(caller)
            addView(state)
            addView(answer)
            addView(reject)
        }
        setContentView(layout)
        refresh()
    }

    private fun refresh() {
        caller.text = NovaInCallService.currentNumber()
        state.text = when (NovaInCallService.currentState()) {
            Call.STATE_RINGING -> "Incoming SIM call"
            Call.STATE_ACTIVE -> "Call connected"
            Call.STATE_DIALING, Call.STATE_CONNECTING -> "Connecting"
            Call.STATE_DISCONNECTED -> "Call ended"
            else -> "Call status"
        }
        if (NovaInCallService.currentState() == Call.STATE_DISCONNECTED) finish()
    }

    override fun onNewIntent(intent: android.content.Intent?) {
        super.onNewIntent(intent)
        refresh()
    }

    companion object {
        @Volatile private var visibleActivity: IncomingCallActivity? = null
        fun refreshCurrentScreen() {
            visibleActivity?.runOnUiThread { visibleActivity?.refresh() }
        }
    }

    override fun onStart() {
        super.onStart()
        visibleActivity = this
        refresh()
    }

    override fun onStop() {
        if (visibleActivity === this) visibleActivity = null
        super.onStop()
    }
}
