# Android app

Two Gradle modules:

- `core/`: plain Kotlin (JVM), no Android: the rules port and placement enumerator, the encoder and ONNX
  policy, the board parser and calibration, gesture planning, and the agent's state machine.
  `./gradlew :core:test` checks it against `testdata/vectors/` (rules, value-net and policy parity),
  the golden screenshots in `testdata/screens/`, and a simulated phone (`AgentTest`).
- `app/`: the AccessibilityService that implements `core`'s `Device` (screenshots, accessibility text,
  taps, relaunching the game), rotating logs and a stats file, and a small status screen.
  The model is copied in from `export/value_v1.onnx` at build time. The merged manifest has no
  INTERNET permission, and the build fails if a library adds it back.

Build and install (USB debugging on):

```sh
./gradlew :core:test :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

On the phone:

1. Block Night: Settings → Controls → **Buttons**. Free play → Zen, speed 1.
2. Settings → Accessibility → Installed apps → **Block Night Agent** → on.
3. Open Block Night Agent, switch **Run** on, then start a new Zen game. The agent calibrates on the empty
   board, then plays.

Logs and stats:

```sh
adb logcat -s BlockNightAgent
adb shell run-as dev.blocknightagent.agent cat files/stats.json
adb shell run-as dev.blocknightagent.agent cat files/logs/agent.log
```
