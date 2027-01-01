package com.nova.screencontrol

import android.Manifest
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import com.nova.screencontrol.ui.NovaNativeHome
import com.nova.screencontrol.ui.NovaNativeTheme

class NovaNativeActivity : ComponentActivity() {
    private val notificationPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { }

    override fun onStart() {
        super.onStart()
        if (NovaSecurityManager.consumeInactivityLock() && NovaApiClient.accessToken != null) {
            NovaSecurityManager.record("Auto-lock", "Session locked after five minutes away.")
            NovaApiClient.clearSession()
            recreate()
            return
        }
        NovaApiClient.reportRuntimeEvent("foreground")
    }

    override fun onStop() {
        if (NovaApiClient.accessToken != null) NovaSecurityManager.markBackground()
        else NovaSecurityManager.clearBackgroundMarker()
        NovaApiClient.reportRuntimeEvent("background")
        super.onStop()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        NovaSecurityManager.initialize(applicationContext)
        window.statusBarColor = android.graphics.Color.rgb(5, 11, 22)
        window.navigationBarColor = android.graphics.Color.rgb(5, 11, 22)
        NovaReminderScheduler.initialize(this)
        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != android.content.pm.PackageManager.PERMISSION_GRANTED) {
            notificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
        setContent {
            NovaNativeTheme {
                NovaNativeHome()
            }
        }
    }
}
