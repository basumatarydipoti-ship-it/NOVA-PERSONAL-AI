package com.nova.screencontrol

import android.accessibilityservice.AccessibilityService
import android.view.accessibility.AccessibilityEvent

/**
 * User-enabled accessibility bridge.
 * This first scaffold observes window changes only; it does not tap, type,
 * inspect text, or perform gestures until those controls are implemented.
 */
class NovaAccessibilityService : AccessibilityService() {
    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        // Step 3 will add explicit, on-demand screen structure inspection.
    }

    override fun onInterrupt() {
        // No ongoing action to interrupt in the initial scaffold.
    }
}
