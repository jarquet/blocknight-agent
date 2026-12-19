# Block Night with an agent API (optional fast mode)

The agent's main mode plays the unmodified F-Droid build of Block Night through the screen. This folder
holds a small patch that adds an **agent API** to the game instead: a bound service through which the agent
app gets the game's state (board, current piece, hold, next pieces, phase) each time a piece spawns, and
sends commands. The commands go through `GameSession.command`, the same path the on-screen buttons use, so
the rules, timing, menus and UI are unchanged, and a person can still play it by hand.

This is a departure from the project brief (an unmodified game read through the screen), kept as a
separate, optional build. See ADR 0007.

- The patched build installs **beside** the F-Droid one: application id `pt.tiago.blocknight.api`,
  label "Block Night API". The F-Droid build and its saved progress are untouched.
- Only apps signed with the same key can bind: the service needs the signature permission
  `pt.tiago.blocknight.permission.AGENT_API`. Build the game and the agent app on the same machine (both
  use the Android debug key), and install the game first so the agent is granted the permission.
- No network: the API is Android Binder IPC between two apps on the phone.
- While an agent is connected and a game is running, the game keeps its screen on. Moves sent through
  the API are not touches, so the phone's screen timeout would otherwise turn the screen off mid-game.
  (A screen wake lock held by the agent app is cut off by Samsung's wake-lock abuse check after a few
  minutes; the game window's own FLAG_KEEP_SCREEN_ON is not.)

## Build and install

```sh
git clone https://github.com/SyscallBrain/block-night upstream
cd upstream
git config core.autocrlf false   # the content files are checksummed; CRLF breaks the build on Windows
git checkout 46fc444             # Block Night 0.3.10, the version the rules spec was written from
git apply ../agent-api.patch
./gradlew :app:assembleDebug     # needs local.properties with sdk.dir
adb install -r app/build/outputs/apk/debug/app-debug.apk
# then reinstall the agent app so it is granted the API permission
adb install -r ../../android/app/build/outputs/apk/debug/app-debug.apk
```

## Protocol (android.os.Messenger)

- Agent → game: `MSG_REGISTER` (1) with `replyTo`; `MSG_COMMANDS` (2) with `seq` (the state it answers;
  stale answers are dropped) and `commands`, an array of Block Night `Command` names, applied in order in
  the next tick.
- Game → agent: `MSG_STATE` (3) on every spawn and phase change: `seq`, `phase`, `mode`, `speed`,
  `board` (10×40 ints, bottom-up), `active` + `activePos` (rot, x, y), `hold`, `holdUsed`, `next`,
  `pieces`, `lines`, `zenClears`, `ticks`, `outcome`, and the board's `width`, `height` and `visible` rows.

The patch also adds a game style, **Marquee Board** (Free play, below Zen; ADR 0011): a 20×80 board with
40 visible rows, the seven tetrominoes plus five small pieces (`MONO`, `DOMINO`, `TRI_I`, `TRI_V` and
`SPLIT`, board codes 11..15) dealt from a 12-piece bag, and Zen's rule that topping out removes bottom
rows (7 here) instead of ending the game. It keeps no statistics and is not saved. The other modes, their
7-piece bag and the F-Droid build are unchanged.

Block Night is MIT-licensed (© its authors); the patch is under the same license.
