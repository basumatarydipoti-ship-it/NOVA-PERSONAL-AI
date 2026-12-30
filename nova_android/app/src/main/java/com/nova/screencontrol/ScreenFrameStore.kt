package com.nova.screencontrol

import android.graphics.Bitmap

/**
 * In-memory handoff for the latest user-approved screen frame.
 * Frames are not uploaded or persisted in this initial milestone.
 */
object ScreenFrameStore {
    @Volatile
    private var frame: Bitmap? = null

    @Synchronized
    fun replace(next: Bitmap) {
        val previous = frame
        frame = next
        if (previous != null && previous !== next && !previous.isRecycled) {
            previous.recycle()
        }
    }

    fun latest(): Bitmap? = frame

    @Synchronized
    fun clear() {
        frame?.let { if (!it.isRecycled) it.recycle() }
        frame = null
    }
}
