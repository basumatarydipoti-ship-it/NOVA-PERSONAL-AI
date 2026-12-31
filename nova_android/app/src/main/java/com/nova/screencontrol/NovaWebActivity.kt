package com.nova.screencontrol

import android.content.Intent
import android.graphics.Color
import android.os.Bundle
import android.provider.Settings
import android.webkit.SslErrorHandler
import android.webkit.WebResourceRequest
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
import androidx.webkit.WebViewCompat
import androidx.webkit.WebViewFeature
import org.json.JSONObject

/** Main NOVA Android shell with an origin-scoped native capability bridge. */
class NovaWebActivity : ComponentActivity() {
    private lateinit var webView: WebView
    private val novaOrigin = "https://nova-master-ai-web.onrender.com"

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = Color.rgb(3, 3, 3)
        window.navigationBarColor = Color.rgb(3, 3, 3)

        webView = WebView(this).apply {
            setBackgroundColor(Color.rgb(3, 3, 3))
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.databaseEnabled = true
            settings.allowFileAccess = false
            settings.allowContentAccess = false
            settings.javaScriptCanOpenWindowsAutomatically = false
            settings.setSupportMultipleWindows(false)
            settings.mediaPlaybackRequiresUserGesture = true
            settings.mixedContentMode = android.webkit.WebSettings.MIXED_CONTENT_NEVER_ALLOW
            if (android.os.Build.VERSION.SDK_INT >= 26) settings.safeBrowsingEnabled = true
            webViewClient = object : WebViewClient() {
                override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
                    val uri = request.url
                    if (uri.scheme == "https" && uri.host == "nova-master-ai-web.onrender.com") return false
                    if (uri.scheme == "https" || uri.scheme == "http") {
                        return try { startActivity(Intent(Intent.ACTION_VIEW, uri)); true } catch (_: Exception) { true }
                    }
                    return true
                }
                override fun onReceivedSslError(view: WebView, handler: SslErrorHandler, error: android.net.http.SslError) {
                    handler.cancel()
                }
            }
        }

        if (WebViewFeature.isFeatureSupported(WebViewFeature.WEB_MESSAGE_LISTENER)) {
            WebViewCompat.addWebMessageListener(webView, "NOVAAndroid", setOf(novaOrigin)) { _, message, sourceOrigin, isMainFrame, replyProxy ->
                if (!isMainFrame || sourceOrigin.toString() != novaOrigin) return@addWebMessageListener
                val request = try { JSONObject(message.data ?: return@addWebMessageListener) } catch (_: Exception) {
                    return@addWebMessageListener
                }
                val response = JSONObject().put("id", request.optString("id"))
                when (request.optString("action")) {
                    "accessibility_status" -> response.put("ok", true).put("enabled", NovaTapController.isAvailable())
                    "open_accessibility_settings" -> {
                        try {
                            startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
                            response.put("ok", true)
                        } catch (error: Exception) {
                            response.put("ok", false).put("error", error.message ?: "Could not open Accessibility settings.")
                        }
                    }
                    "read_screen_once" -> {
                        val snapshot = NovaTapController.readCurrentScreenSnapshot()
                        if (snapshot.isNullOrBlank()) {
                            response.put("ok", false).put("error", "Enable NOVA Accessibility in Android Settings first.")
                        } else {
                            try { response.put("ok", true).put("snapshot", JSONObject(snapshot)) }
                            catch (_: Exception) { response.put("ok", false).put("error", "Could not prepare the screen snapshot.") }
                        }
                    }
                    "click_snapshot_node" -> {
                        val snapshotId = request.optInt("snapshotId", -1)
                        val expectedPackage = request.optString("expectedPackage")
                        val expectedLabel = request.optString("expectedLabel")
                        val clicked = NovaTapController.clickSnapshotNode(snapshotId, expectedPackage, expectedLabel)
                        response.put("ok", clicked)
                        if (!clicked) response.put("error", "Screen changed or target could not be verified. Read the screen again.")
                    }
                    else -> response.put("ok", false).put("error", "Unsupported NOVA Android request.")
                }
                replyProxy.postMessage(response.toString())
            }
        }

        setContentView(webView)
        if (savedInstanceState != null) webView.restoreState(savedInstanceState)
        else webView.loadUrl("$novaOrigin/")

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (webView.canGoBack()) webView.goBack() else finish()
            }
        })
    }

    override fun onSaveInstanceState(outState: Bundle) {
        webView.saveState(outState)
        super.onSaveInstanceState(outState)
    }

    override fun onDestroy() {
        if (::webView.isInitialized) {
            webView.stopLoading()
            webView.webChromeClient = null
            webView.webViewClient = WebViewClient()
            webView.destroy()
        }
        super.onDestroy()
    }
}
