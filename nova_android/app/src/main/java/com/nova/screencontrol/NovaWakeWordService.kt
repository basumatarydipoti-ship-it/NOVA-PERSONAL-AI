package com.nova.screencontrol

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.media.MediaPlayer
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import java.io.File
import java.util.Locale
import java.util.UUID

/**
 * User-started, visible microphone service. Android displays its microphone
 * indicator and persistent notification while the wake phrase listener runs.
 */
class NovaWakeWordService : Service() {
    companion object {
        const val ACTION_START = "com.nova.screencontrol.action.WAKE_WORD_START"
        const val ACTION_STOP = "com.nova.screencontrol.action.WAKE_WORD_STOP"
        private const val CHANNEL_ID = "nova_wake_word"
        private const val NOTIFICATION_ID = 7314
        private const val PREFS = "nova_wake_word"
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private var recognizer: SpeechRecognizer? = null
    private var mediaPlayer: MediaPlayer? = null
    private var fallbackTts: TextToSpeech? = null
    private var ttsReady = false
    private var listening = false
    private var speaking = false
    private var inConversation = false
    private var stopAfterSpeech = false
    private var destroyed = false
    private val preferences by lazy { getSharedPreferences(PREFS, MODE_PRIVATE) }
    private val conversationId: String by lazy {
        preferences.getString("conversation_id", null) ?: UUID.randomUUID().toString().also {
            preferences.edit().putString("conversation_id", it).apply()
        }
    }

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        startForeground(NOTIFICATION_ID, buildNotification("Listening for “NOVA”"))
        preferences.edit().putBoolean("enabled", true).apply()
        fallbackTts = TextToSpeech(this) { result ->
            ttsReady = result == TextToSpeech.SUCCESS
            if (ttsReady) {
                fallbackTts?.setLanguage(Locale.forLanguageTag("en-IN"))
                fallbackTts?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                    override fun onStart(utteranceId: String?) {}
                    override fun onDone(utteranceId: String?) {
                        mainHandler.post { afterSpeech() }
                    }
                    @Deprecated("Deprecated in Java")
                    override fun onError(utteranceId: String?) {
                        mainHandler.post { afterSpeech() }
                    }
                })
            }
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }
        if (NovaApiClient.accessToken.isNullOrBlank()) {
            updateNotification("Open NOVA and sign in before starting the listener")
            stopSelf()
            return START_NOT_STICKY
        }
        if (!listening && !speaking) startRecognition()
        return START_STICKY
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val manager = getSystemService(NotificationManager::class.java)
            manager.createNotificationChannel(
                NotificationChannel(
                    CHANNEL_ID,
                    "NOVA wake-word microphone",
                    NotificationManager.IMPORTANCE_LOW
                ).apply {
                    description = "Visible notification while NOVA listens for her wake word."
                }
            )
        }
    }

    private fun buildNotification(message: String): Notification {
        val openIntent = Intent(this, NovaNativeActivity::class.java)
        val openPending = PendingIntent.getActivity(
            this, 7314, openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val stopIntent = Intent(this, NovaWakeWordService::class.java).setAction(ACTION_STOP)
        val stopPending = PendingIntent.getService(
            this, 7315, stopIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(this, CHANNEL_ID)
        } else {
            @Suppress("DEPRECATION")
            Notification.Builder(this)
        }
        return builder
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentTitle("NOVA is ready")
            .setContentText(message)
            .setContentIntent(openPending)
            .setOngoing(true)
            .addAction(
                Notification.Action.Builder(
                    android.R.drawable.ic_media_pause,
                    "Stop listening",
                    stopPending
                ).build()
            )
            .build()
    }

    private fun updateNotification(message: String) {
        val manager = getSystemService(NotificationManager::class.java)
        manager.notify(NOTIFICATION_ID, buildNotification(message))
    }

    private fun startRecognition() {
        if (destroyed || speaking || listening) return
        if (NovaApiClient.accessToken.isNullOrBlank()) {
            updateNotification("Open NOVA and sign in again")
            stopSelf()
            return
        }
        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            updateNotification("Speech recognition is unavailable on this phone")
            return
        }
        try {
            if (recognizer == null) {
                recognizer = SpeechRecognizer.createSpeechRecognizer(this).also { speech ->
                    speech.setRecognitionListener(object : RecognitionListener {
                        override fun onReadyForSpeech(params: android.os.Bundle?) {
                            listening = true
                            updateNotification("Listening for “NOVA”")
                        }
                        override fun onBeginningOfSpeech() {}
                        override fun onRmsChanged(rmsdB: Float) {}
                        override fun onBufferReceived(buffer: ByteArray?) {}
                        override fun onEndOfSpeech() { listening = false }
                        override fun onError(error: Int) {
                            listening = false
                            if (destroyed) return
                            if (error == SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS) {
                                updateNotification("Microphone permission is missing")
                                stopSelf()
                            } else {
                                mainHandler.postDelayed({ startRecognition() }, 900L)
                            }
                        }
                        override fun onResults(results: android.os.Bundle?) {
                            listening = false
                            val words = results
                                ?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                                ?.firstOrNull().orEmpty()
                            handleRecognizedWords(words)
                        }
                        override fun onPartialResults(partialResults: android.os.Bundle?) {}
                        override fun onEvent(eventType: Int, params: android.os.Bundle?) {}
                    })
                }
            }
            val request = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                putExtra(RecognizerIntent.EXTRA_LANGUAGE, "en-IN")
                putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, false)
                putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 3)
                putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, packageName)
            }
            listening = true
            recognizer?.startListening(request)
        } catch (error: Exception) {
            listening = false
            updateNotification("Listener paused: " + (error.message ?: "speech recognizer error"))
            mainHandler.postDelayed({ startRecognition() }, 1800L)
        }
    }

    private fun handleRecognizedWords(raw: String) {
        val clean = raw.trim().trimEnd('.', ',', '!', '?')
        if (clean.isBlank()) {
            mainHandler.postDelayed({ startRecognition() }, 350L)
            return
        }
        val lower = clean.lowercase(Locale.ROOT)
        if (inConversation && lower in setOf("stop listening", "stop nova", "goodbye nova", "that's all")) {
            inConversation = false
            stopAfterSpeech = true
            speak("I'll be here when you need me, Master.")
            return
        }

        val wakeMatch = Regex("^nova\\b", RegexOption.IGNORE_CASE).find(clean)
        if (!inConversation && wakeMatch == null) {
            mainHandler.postDelayed({ startRecognition() }, 300L)
            return
        }

        val message = if (wakeMatch != null) clean.substring(wakeMatch.range.last + 1).trim() else clean
        inConversation = true
        if (message.isBlank()) {
            updateNotification("NOVA woke up — listening for Master")
            speak("Yes, Master?")
        } else {
            sendMessageToNOVA(message)
        }
    }

    private fun sendMessageToNOVA(message: String) {
        updateNotification("NOVA is thinking…")
        Thread {
            try {
                val answer = NovaApiClient.sendChat(message, conversationId)
                mainHandler.post { speak(answer) }
            } catch (error: Exception) {
                val detail = error.message ?: "AI connection unavailable"
                mainHandler.post {
                    speak(
                        if (detail.contains("quota", true) || detail.contains("503")) {
                            "Master, my AI quota is temporarily unavailable. Please try again later."
                        } else {
                            "Master, I couldn't reach my chat service just now."
                        }
                    )
                }
            }
        }.start()
    }

    private fun speak(text: String) {
        if (destroyed) return
        speaking = true
        updateNotification("NOVA is speaking")
        Thread {
            try {
                val bytes = NovaApiClient.synthesizeSpeech(text)
                val file = File(cacheDir, "nova_wake_" + System.currentTimeMillis() + ".mp3")
                file.writeBytes(bytes)
                mainHandler.post { playFishAudio(file) }
            } catch (_: Exception) {
                mainHandler.post { speakFallback(text) }
            }
        }.start()
    }

    private fun playFishAudio(file: File) {
        if (destroyed) {
            file.delete()
            return
        }
        try {
            mediaPlayer?.release()
            mediaPlayer = MediaPlayer().apply {
                setDataSource(file.absolutePath)
                setOnPreparedListener { it.start() }
                setOnCompletionListener {
                    it.release()
                    if (mediaPlayer === it) mediaPlayer = null
                    file.delete()
                    afterSpeech()
                }
                setOnErrorListener { player, _, _ ->
                    player.release()
                    if (mediaPlayer === player) mediaPlayer = null
                    file.delete()
                    speakFallback("I'm having trouble playing my voice, Master.")
                    true
                }
                prepareAsync()
            }
        } catch (_: Exception) {
            file.delete()
            speakFallback("I'm having trouble playing my voice, Master.")
        }
    }

    private fun speakFallback(text: String) {
        if (ttsReady && fallbackTts != null) {
            val utterance = UUID.randomUUID().toString()
            fallbackTts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, utterance)
        } else {
            speaking = false
            afterSpeech()
        }
    }

    private fun afterSpeech() {
        speaking = false
        if (stopAfterSpeech) {
            stopAfterSpeech = false
            stopSelf()
        } else {
            updateNotification(if (inConversation) "Conversation active — speak naturally" else "Listening for “NOVA”")
            mainHandler.postDelayed({ startRecognition() }, 450L)
        }
    }

    override fun onDestroy() {
        destroyed = true
        mainHandler.removeCallbacksAndMessages(null)
        try { recognizer?.cancel() } catch (_: Exception) {}
        recognizer?.destroy()
        recognizer = null
        mediaPlayer?.release()
        mediaPlayer = null
        fallbackTts?.stop()
        fallbackTts?.shutdown()
        preferences.edit().putBoolean("enabled", false).apply()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null
}
