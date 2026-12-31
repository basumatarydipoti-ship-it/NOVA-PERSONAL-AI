package com.nova.screencontrol

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import com.nova.screencontrol.ui.NovaNativeHome
import com.nova.screencontrol.ui.NovaNativeTheme

/**
 * Native Compose entry point. Kept separate from the current launcher until
 * native chat, account, voice and tools have been migrated and verified.
 */
class NovaNativeActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = android.graphics.Color.rgb(5, 11, 22)
        window.navigationBarColor = android.graphics.Color.rgb(5, 11, 22)
        setContent {
            NovaNativeTheme {
                NovaNativeHome()
            }
        }
    }
}
