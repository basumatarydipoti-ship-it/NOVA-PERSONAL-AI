package com.nova.screencontrol

import android.graphics.Bitmap

/** Latest user-approved frame; upload happens only after an explicit button press. */
object ScreenFrameStore {
    @Volatile private var frame: Bitmap? = null
    @Volatile private var capturedAt: Long = 0L

    @Synchronized
    fun replace(next: Bitmap) {
        val previous = frame
        frame = next
        capturedAt = System.currentTimeMillis()
        if (previous != null && previous !== next && !previous.isRecycled) previous.recycle()
    }

    @Synchronized
    fun snapshot(): Pair<Bitmap, Long>? {
        val current = frame ?: return null
        if (current.isRecycled) return null
        return Pair(current.copy(Bitmap.Config.ARGB_8888, false) ?: return null, capturedAt)
    }

    @Synchronized
    fun clear() {
        frame?.let { if (!it.isRecycled) it.recycle() }
        frame = null
        capturedAt = 0L
    }
}
