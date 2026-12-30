# NOVA Screen Control (Android companion)

This is the native Android companion module for NOVA's phone-wide screen-control feature. It is separate from the existing web/PWA frontend.

## Current milestone

- Requests Android's MediaProjection consent for each capture session.
- Runs screen capture in a foreground service with an ongoing notification.
- Keeps the latest captured frame in memory only.
- Lets the user sign in with the existing NOVA password and manually upload one JPEG frame over HTTPS to an authenticated, memory-only backend endpoint.
- Lets the user explicitly request Gemini screen understanding for the latest uploaded frame; the server rejects frames older than two minutes and returns a concise description without executing on-screen instructions.
- Includes an accessibility service for user-triggered coordinate taps and swipe gestures; no gesture is dispatched without a button press in the companion app.
- Does not automatically upload or persist frames; transmission occurs only after pressing **Send latest frame to NOVA**.

## Build

Open the `nova_android` directory in Android Studio with Android SDK 35 installed, then sync Gradle and build the `app` debug variant.

Package: `com.nova.screencontrol`

Minimum Android: 8.0 (API 26).

## Privacy and control

Screen capture starts only after the user presses **Start screen capture** and approves Android's system dialog. Press **Stop screen capture** or revoke capture from Android's system UI to end the session. Accessibility access is a separate Android setting and must be enabled manually by the device owner.

## Not implemented yet

Automatic visual element recognition, NOVA-selected actions, autonomous app launching/switching, task orchestration, voice commands, and automated recovery are future milestones. Do not treat this scaffold as full phone control.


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
