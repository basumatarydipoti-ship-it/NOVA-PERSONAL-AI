package com.nova.screencontrol.ui

import android.Manifest
import com.nova.screencontrol.NovaApiClient
import com.nova.screencontrol.NovaWakeWordService
import android.content.Intent
import android.media.MediaPlayer
import android.os.Handler
import android.os.ParcelFileDescriptor
import android.os.Looper
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import android.content.pm.PackageManager
import java.io.File
import java.util.Locale
import java.util.UUID

@Composable
fun NativeVoiceScreen(authenticated: Boolean) {
    val context = LocalContext.current
    val mainHandler = remember { Handler(Looper.getMainLooper()) }
    var liveCall by remember { mutableStateOf(false) }
    var language by remember { mutableStateOf("en-IN") }
    var listening by remember { mutableStateOf(false) }
    var working by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("Choose Voice Mode or Live Call, then tap the microphone.") }
    var transcript by remember { mutableStateOf("") }
    var reply by remember { mutableStateOf("") }
    var callId by remember { mutableStateOf(UUID.randomUUID().toString()) }
    var chatId by remember { mutableStateOf(UUID.randomUUID().toString()) }
    var recognizer by remember { mutableStateOf<SpeechRecognizer?>(null) }
    var player by remember { mutableStateOf<MediaPlayer?>(null) }
    var fishPipeRead by remember { mutableStateOf<ParcelFileDescriptor?>(null) }
    var speechReady by remember { mutableStateOf(false) }
    var speechError by remember { mutableStateOf(false) }
    var wakeWordActive by remember { mutableStateOf(context.getSharedPreferences("nova_wake_word", android.content.Context.MODE_PRIVATE).getBoolean("enabled", false)) }
    val speechEngine = remember(context) {
        TextToSpeech(context) { result ->
            mainHandler.post {
                speechReady = result == TextToSpeech.SUCCESS
                speechError = result != TextToSpeech.SUCCESS
                if (speechReady) status = "On-device speech ready."
                else status = "Android speech engine could not start."
            }
        }
    }

    DisposableEffect(speechEngine) {
        speechEngine.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String?) {
                mainHandler.post { status = "NOVA is speaking…" }
            }
            override fun onDone(utteranceId: String?) {
                mainHandler.post {
                    working = false
                    status = if (liveCall) "Live Call ready for your next turn." else "Ready"
                }
            }
            @Deprecated("Deprecated in Java")
            override fun onError(utteranceId: String?) {
                mainHandler.post {
                    working = false
                    status = "On-device speech playback failed."
                }
            }
            override fun onError(utteranceId: String?, errorCode: Int) {
                mainHandler.post {
                    working = false
                    status = "On-device speech playback failed ($errorCode)."
                }
            }
        })
        onDispose {
            speechEngine.stop()
            speechEngine.shutdown()
        }
    }

    fun speakAndroidFallback(answer: String) {
        if (!speechReady) {
            working = false
            status = "Fish Audio is unavailable and Android fallback is not ready."
            return
        }
        val requestedLocale = Locale.forLanguageTag(language)
        val languageResult = speechEngine.setLanguage(requestedLocale)
        if (languageResult == TextToSpeech.LANG_MISSING_DATA ||
            languageResult == TextToSpeech.LANG_NOT_SUPPORTED) {
            working = false
            status = "Fish Audio is unavailable; the selected Android fallback language is not installed."
            return
        }
        status = "Fish Audio is unavailable. Using emergency device voice…"
        val utteranceId = UUID.randomUUID().toString()
        if (speechEngine.speak(answer, TextToSpeech.QUEUE_FLUSH, null, utteranceId) == TextToSpeech.ERROR) {
            working = false
            status = "Both Fish Audio and Android speech playback failed."
        }
    }

    fun playFishAudioStream(answer: String) {
        try {
            player?.release()
            try { fishPipeRead?.close() } catch (_: Exception) {}
            fishPipeRead = null
            fishPipeRead?.close()
            val pipe = ParcelFileDescriptor.createPipe()
            val readEnd = pipe[0]
            val writeEnd = pipe[1]
            fishPipeRead = readEnd
            val nextPlayer = MediaPlayer()
            player = nextPlayer
            nextPlayer.setDataSource(readEnd.fileDescriptor)
            nextPlayer.setOnPreparedListener {
                status = "NOVA is speaking with your Fish Audio voice…"
                it.start()
            }
            nextPlayer.setOnCompletionListener {
                it.release()
                if (player === it) player = null
                try { fishPipeRead?.close() } catch (_: Exception) {}
                fishPipeRead = null
                working = false
                status = if (liveCall) "Live Call ready for your next turn." else "Ready"
            }
            nextPlayer.setOnErrorListener { media, _, _ ->
                media.release()
                if (player === media) player = null
                try { fishPipeRead?.close() } catch (_: Exception) {}
                fishPipeRead = null
                working = false
                status = "Fish Audio playback failed; using emergency device voice…"
                speakAndroidFallback(answer)
                true
            }
            Thread {
                try {
                    NovaApiClient.streamSpeech(
                        answer,
                        ParcelFileDescriptor.AutoCloseOutputStream(writeEnd)
                    )
                } catch (error: Exception) {
                    mainHandler.post {
                        if (player === nextPlayer) {
                            nextPlayer.release()
                            player = null
                            try { fishPipeRead?.close() } catch (_: Exception) {}
                            fishPipeRead = null
                            speakAndroidFallback(answer)
                        }
                    }
                }
            }.start()
            nextPlayer.prepareAsync()
        } catch (error: Exception) {
            working = false
            status = error.message ?: "Could not start Fish Audio streaming."
            speakAndroidFallback(answer)
        }
    }

    fun processSpeech(spoken: String) {
        val clean = spoken.trim()
        if (clean.isEmpty() || working) return
        transcript = clean
        listening = false
        working = true
        status = if (liveCall) "NOVA is listening and thinking…" else "NOVA is preparing a reply…"
        Thread {
            try {
                val answer = if (liveCall) {
                    NovaApiClient.sendLiveCall(clean, callId)
                } else {
                    NovaApiClient.sendChat(clean, chatId)
                }
                mainHandler.post {
                    reply = answer
                    status = "Generating your original Fish Audio voice…"
                }
                try {
                    mainHandler.post { playFishAudioStream(answer) }
                } catch (fishError: Exception) {
                    mainHandler.post { speakAndroidFallback(answer) }
                }
            } catch (error: Exception) {
                mainHandler.post {
                    working = false
                    listening = false
                    status = error.message ?: "Voice request failed."
                }
            }
        }.start()
    }

    fun startListening() {
        if (!authenticated || working || listening) return
        if (!SpeechRecognizer.isRecognitionAvailable(context)) {
            status = "Speech recognition is not available on this device."
            return
        }
        try {
            recognizer?.destroy()
            val next = SpeechRecognizer.createSpeechRecognizer(context)
            recognizer = next
            next.setRecognitionListener(object : RecognitionListener {
                override fun onReadyForSpeech(params: android.os.Bundle?) { status = "Listening…" }
                override fun onBeginningOfSpeech() { status = "I'm listening…" }
                override fun onRmsChanged(rmsdB: Float) {}
                override fun onBufferReceived(buffer: ByteArray?) {}
                override fun onEndOfSpeech() { status = "Processing your words…" }
                override fun onError(error: Int) {
                    listening = false
                    status = when (error) {
                        SpeechRecognizer.ERROR_NO_MATCH -> "I didn't catch that. Try again."
                        SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "I didn't hear anything. Try again."
                        SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "Microphone permission is required."
                        else -> "Speech recognition stopped. Tap the microphone to retry."
                    }
                    next.destroy()
                    if (recognizer === next) recognizer = null
                }
                override fun onResults(results: android.os.Bundle?) {
                    val words = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull().orEmpty()
                    next.destroy()
                    if (recognizer === next) recognizer = null
                    processSpeech(words)
                }
                override fun onPartialResults(partialResults: android.os.Bundle?) {}
                override fun onEvent(eventType: Int, params: android.os.Bundle?) {}
            })
            val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                putExtra(RecognizerIntent.EXTRA_LANGUAGE, language)
                putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, false)
                putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
            }
            listening = true
            next.startListening(intent)
        } catch (error: Exception) {
            listening = false
            status = error.message ?: "Could not start the microphone."
        }
    }

    fun startWakeWordListener() {
        if (!authenticated || NovaApiClient.accessToken.isNullOrBlank()) {
            status = "Sign in to NOVA before enabling wake-word listening."
            return
        }
        try {
            ContextCompat.startForegroundService(
                context,
                Intent(context, NovaWakeWordService::class.java).setAction(NovaWakeWordService.ACTION_START)
            )
            wakeWordActive = true
            status = "Wake-word listening started. Say NOVA to wake me."
        } catch (error: Exception) {
            wakeWordActive = false
            status = error.message ?: "Android could not start wake-word listening."
        }
    }

    val wakeWordPermission = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startWakeWordListener()
        else status = "Microphone permission is required for wake-word listening."
    }

    val microphonePermission = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startListening() else status = "Microphone permission was not granted."
    }

    DisposableEffect(Unit) {
        onDispose {
            recognizer?.destroy()
            player?.release()
        }
    }

    Column(
        modifier = Modifier.fillMaxSize().padding(top = 18.dp, bottom = 16.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        Text("NOVA VOICE", color = Color(0xFFEAF2FF), fontSize = 23.sp, fontWeight = FontWeight.SemiBold, letterSpacing = 1.4.sp)
        Text("Speak naturally. NOVA replies with your original Fish Audio voice.", color = Color(0xFF8CA2C0), fontSize = 12.sp)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
            Button(
                onClick = { liveCall = false; status = "Voice Mode selected." },
                modifier = Modifier.weight(1f),
                colors = ButtonDefaults.buttonColors(containerColor = if (!liveCall) Color(0xFF246CC1) else Color(0xFF10243D))
            ) { Text("VOICE MODE") }
            Button(
                onClick = { liveCall = true; status = "Live Call selected."; callId = UUID.randomUUID().toString() },
                modifier = Modifier.weight(1f),
                colors = ButtonDefaults.buttonColors(containerColor = if (liveCall) Color(0xFF246CC1) else Color(0xFF10243D))
            ) { Text("LIVE CALL") }
        }
        Spacer(Modifier.height(2.dp))
        Box(contentAlignment = Alignment.Center, modifier = Modifier.weight(1f).fillMaxWidth()) {
            Surface(
                color = Color(0xFF07162A),
                shape = CircleShape,
                border = BorderStroke(1.dp, Color(0xFF214A78)),
                modifier = Modifier.size(226.dp)
            ) {
                Box(contentAlignment = Alignment.Center) {
                    NovaOrb(size = 176.dp)
                }
            }
            if (listening || working) {
                Surface(
                    color = Color(0xFF12345A).copy(alpha = 0.92f),
                    shape = RoundedCornerShape(20.dp),
                    modifier = Modifier.align(Alignment.BottomCenter)
                ) {
                    Text(if (listening) "LISTENING" else "THINKING", color = Color(0xFFB9D8FF), fontSize = 10.sp, letterSpacing = 1.5.sp, modifier = Modifier.padding(horizontal = 15.dp, vertical = 8.dp))
                }
            }
        }
        if (transcript.isNotBlank()) {
            Surface(color = Color(0xFF0B1A2E), shape = RoundedCornerShape(15.dp), modifier = Modifier.fillMaxWidth()) {
                Column(Modifier.padding(12.dp)) {
                    Text("YOU SAID", color = Color(0xFF83B9FF), fontSize = 9.sp, letterSpacing = 1.4.sp, fontWeight = FontWeight.Bold)
                    Text(transcript, color = Color(0xFFE3EDFC), fontSize = 13.sp, maxLines = 3)
                }
            }
        }
        if (reply.isNotBlank()) {
            Surface(color = Color(0xFF0B1A2E), shape = RoundedCornerShape(15.dp), modifier = Modifier.fillMaxWidth()) {
                Column(Modifier.padding(12.dp)) {
                    Text("NOVA", color = Color(0xFF83B9FF), fontSize = 9.sp, letterSpacing = 1.4.sp, fontWeight = FontWeight.Bold)
                    Text(reply, color = Color(0xFFE3EDFC), fontSize = 13.sp, maxLines = 5)
                }
            }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
            OutlinedButton(
                onClick = { language = "hi-IN"; status = "Hindi speech recognition selected." },
                modifier = Modifier.weight(1f)
            ) { Text(if (language == "hi-IN") "✓ Hindi" else "Hindi") }
            OutlinedButton(
                onClick = { language = "en-IN"; status = "English speech recognition selected." },
                modifier = Modifier.weight(1f)
            ) { Text(if (language == "en-IN") "✓ English" else "English") }
        }
        Button(
            onClick = {
                if (listening) {
                    recognizer?.cancel()
                    recognizer?.destroy()
                    recognizer = null
                    listening = false
                    status = "Listening stopped."
                } else if (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                    startListening()
                } else {
                    microphonePermission.launch(Manifest.permission.RECORD_AUDIO)
                }
            },
            enabled = authenticated && !working,
            modifier = Modifier.fillMaxWidth().height(56.dp),
            shape = RoundedCornerShape(18.dp),
            colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF2876CE))
        ) {
            Text(if (listening) "STOP LISTENING" else if (liveCall) "START LIVE CALL" else "TAP TO SPEAK", fontSize = 13.sp, letterSpacing = 1.1.sp, fontWeight = FontWeight.Bold)
        }
        if (authenticated) {
            OutlinedButton(
                onClick = {
                    if (wakeWordActive) {
                        context.startService(
                            Intent(context, NovaWakeWordService::class.java).setAction(NovaWakeWordService.ACTION_STOP)
                        )
                        wakeWordActive = false
                        status = "Wake-word listening stopped."
                    } else if (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                        startWakeWordListener()
                    } else {
                        wakeWordPermission.launch(Manifest.permission.RECORD_AUDIO)
                    }
                },
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(if (wakeWordActive) "STOP ALWAYS LISTENING" else "ENABLE WAKE WORD: NOVA")
            }
        }
        if (liveCall) {
            OutlinedButton(
                onClick = {
                    recognizer?.cancel()
                    recognizer?.destroy()
                    recognizer = null
                    speechEngine.stop()
                    player?.stop()
                    player?.release()
                    player = null
                    listening = false
                    working = false
                    liveCall = false
                    callId = UUID.randomUUID().toString()
                    status = "Live Call ended."
                },
                modifier = Modifier.fillMaxWidth()
            ) { Text("END LIVE CALL") }
        }
        Text(status, color = Color(0xFF7892B5), fontSize = 11.sp)
        if (!authenticated) Text("Unlock NOVA in Chat to use voice.", color = Color(0xFFFFA6B2), fontSize = 11.sp)
    }
}
