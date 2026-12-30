# NOVA Screen Control (Android companion)

This is the native Android companion module for NOVA's phone-wide screen-control feature. It is separate from the existing web/PWA frontend.

## Current milestone

- Requests Android's MediaProjection consent for each capture session.
- Runs screen capture in a foreground service with an ongoing notification.
- Keeps the latest captured frame in memory only.
- Lets the user sign in with the existing NOVA password and upload screen frames over HTTPS to an authenticated, memory-only backend endpoint, either manually or during explicitly approved live monitoring.
- Lets the user explicitly request Gemini screen understanding for the latest uploaded frame; the server rejects frames older than two minutes and returns a concise description without executing on-screen instructions.
- Includes an accessibility service for user-triggered coordinate taps and swipe gestures; no gesture is dispatched without a button press in the companion app.
- Keeps screen frames in memory only; automatic repeated transmission occurs only after the user explicitly approves live screen monitoring.

## Build

Open the `nova_android` directory in Android Studio with Android SDK 35 installed, then sync Gradle and build the `app` debug variant.

Package: `com.nova.screencontrol`

Minimum Android: 8.0 (API 26).

## Privacy and control

Screen capture starts only after the user presses **Start screen capture** and approves Android's system dialog. Press **Stop screen capture** or revoke capture from Android's system UI to end the session. Accessibility access is a separate Android setting and must be enabled manually by the device owner.

## Not implemented yet

Automatic visual element recognition, NOVA-selected actions, and AI-planned task orchestration remain future milestones. The current controls are a foundation and do not yet provide unrestricted autonomous phone control.


## Explicit tap control

The companion app includes a manually triggered coordinate tap through its user-enabled Android Accessibility Service. Enable the NOVA Accessibility Service from the app's settings shortcut, return to NOVA Screen Control, enter X/Y screen pixel coordinates, and press **Tap at X, Y**. The app validates coordinates against the current display dimensions and sends only one tap gesture per press. This is a low-level foundation for later NOVA-directed actions; it does not yet let Gemini choose or execute taps automatically.


## Swipe and scroll control

The companion app supports a manually triggered swipe using start X/Y and end X/Y screen pixel coordinates. Enter a duration from 100 to 2000 milliseconds and press **Swipe from X1, Y1 to X2, Y2**. A vertical swipe can scroll a page; a horizontal swipe can move a carousel or page where the app supports it. The Android Accessibility Service must be enabled by the device owner. Gestures are sent only after the user presses the button; NOVA does not yet autonomously select swipe coordinates.


## Text typing

The companion app can prepare a one-time **TYPE** notification containing text entered by the device owner. Switch to the destination app, focus its editable text field, then tap **TYPE** in the notification. The Accessibility Service uses Android's focused editable node and the standard set-text accessibility action. The target app may reject this action, and secure/password fields are not guaranteed to accept it. The text is held in the notification action payload until used or dismissed; avoid placing passwords or other secrets in it. This action is explicit and is not triggered automatically by NOVA.


## Android navigation controls

Three manual navigation buttons are available: **Android Back**, **Android Home**, and **Android Recent Apps**. Each invokes the matching Android AccessibilityService global action only after the user presses its button. The NOVA Accessibility Service must be enabled by the device owner. Home and Recent Apps can move the companion app out of view; reopen NOVA Screen Control to continue. These controls do not yet let NOVA autonomously decide when to navigate.


## Opening and switching apps

The companion app has an **Open installed app** control. Enter the Android package name (for example, `com.android.chrome`) and press the button; NOVA checks for a launchable installed app and opens its launcher activity. The **Android Recent Apps** navigation button opens Android's system app switcher so the device owner can choose another running app. App launching and switching are currently manual controls; NOVA does not yet choose apps autonomously.


## Multi-step task sequences

The companion app includes a local task-sequence runner. The device owner writes a sequence and presses **Run task sequence**; **Stop task sequence** cancels it. Sequences are limited to 20 commands and run in order, stopping on the first failed action.

Supported commands (one per line):

- `OPEN com.android.chrome` — open an installed app by package name.
- `WAIT 1200` — wait 1200 milliseconds (100–10000 allowed).
- `TAP 500 900` — tap screen pixel coordinates.
- `SWIPE 500 1200 500 400 450` — swipe from X/Y to X/Y for 450 milliseconds.
- `TYPE hello there` — set text in the currently focused editable field.
- `BACK`, `HOME`, `RECENTS` — Android global navigation actions.

The NOVA Accessibility Service must be enabled for the task runner. Coordinates must match the device display. A text field must already be focused before a **TYPE** command. This is a user-authored, user-started local sequence, not autonomous AI planning; inspect every command before running it and do not include passwords or sensitive data.


## Live screen monitoring

Press **Start live screen monitoring** to opt in to repeated uploads of the latest captured screen frame to NOVA approximately every four seconds. This requires an active NOVA login and an Android MediaProjection capture session approved by the device owner. Unlike the manual single-frame button, monitoring continues to send fresh frames while enabled. Press **Stop live screen monitoring** to stop further uploads; stopping screen capture also ends monitoring. Monitoring is hosted by a separate foreground service and can continue when the companion activity is closed, subject to Android system and manufacturer background limits. The capture notification remains visible while Android screen capture is active, and the separate monitoring notification provides a **Stop sharing** action. Do not monitor private screens or apps unless you intend to share their contents with NOVA.


## Voice-command integration

Press **Speak task command** and use Android's speech-recognition interface. NOVA converts only a small set of phrases into task commands: **back**, **home**, **recent apps**, **open Chrome**, **type [text]**, and **wait [1–10] seconds**. The recognised command is added to the task editor for review; speech recognition never runs a device action automatically. Press **Run task sequence** yourself after checking the generated command. Unsupported phrases are shown and are not executed. Speech recognition is provided by the Android speech service available on the device; availability and language support depend on the installed service and device settings.


## Permission and safety controls

- Android MediaProjection shows its system consent screen before screen capture can begin. Live uploads require a separate in-app confirmation and can be stopped with **Stop live screen monitoring**.
- Accessibility Service access must be enabled manually in Android Settings. Disable it there whenever you no longer want NOVA's gesture and navigation capability.
- Before a multi-step task starts, NOVA displays the full command script for review and requires **Run reviewed task**. The sequence is limited to 20 non-comment commands and 4000 characters.
- Treat coordinates as powerful: a tap may activate a purchase, send a message, confirm a dialog, or delete content. Review every command and the screen before approving.
- Text entry is limited to a focused editable field. Do not put passwords, payment details, recovery codes, or other secrets in a task script or typing notification.
- Cancel a task with **Stop task sequence** and stop screen sharing with **Stop live screen monitoring**. Android permissions can also be revoked from system Settings.
- These confirmations are safeguards, not a guarantee that an action is harmless. This milestone does not yet provide per-app allowlists or semantic detection of financial, destructive, or irreversible actions.


## Error detection and recovery

- Task sequences now report the failing step and give a targeted hint for app-launch, typing, gesture, or Accessibility failures.
- A rejected tap or swipe is retried once after a short pause. If it fails again, the sequence stops rather than repeating indefinitely.
- Unexpected exceptions are caught and reported as task failures instead of silently terminating the runner.
- Live screen upload failures use bounded exponential retry delays (4, 8, 16, then up to 30 seconds). A successful upload resets the retry counter. Press **Stop live screen monitoring** to cancel further retries.
- Recovery is deliberately bounded: NOVA does not repeatedly tap, re-enter text, or retry potentially sensitive actions. Check the displayed error and the phone state before starting a task again.


## Background service and connection handling

Live screen monitoring now runs in a dedicated Android foreground service, separate from the app screen. After explicit approval, it can continue uploading while the companion activity is in the background or closed. Android displays an ongoing notification with a **Stop sharing** action; the in-app stop button also stops the service. Screen capture itself remains a separate MediaProjection foreground service and still requires Android's system consent.

The monitoring service checks for an active internet connection before uploading, reports waiting/retry state in its notification, and uses bounded retry delays after network or server failures. It uses the login token held in process memory only. If Android kills the app process or the service is restarted without that token, monitoring will not silently resume; sign in and start it again. The service is not configured for automatic boot startup. Android battery optimisation, manufacturer background limits, notification settings, network availability, and MediaProjection revocation can still stop or interrupt operation. This is a foreground-service foundation, not a guarantee of uninterrupted operation.


## Integration build status

A GitHub Actions workflow is configured to build the Android debug APK whenever files under `nova_android/` change. It uses Java 17 and Gradle 8.9 and publishes the APK as a workflow artifact when the build succeeds. The workflow is a build check only; it does not install the APK on a phone or prove MediaProjection, Accessibility, background operation, or backend connectivity on a real device.

On Android 15, data-sync foreground services are subject to system runtime limits. The monitoring service is not designed for unlimited unattended operation and does not auto-start after reboot.
