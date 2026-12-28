# Block Night with an agent API (optional fast mode)

The agent's main mode plays the unmodified F-Droid build of Block Night through the screen. The modified
game lives in a public fork, [jarquet/block-night](https://github.com/jarquet/block-night), on its
`agent-api` branch, checked out here as the submodule `block-night` (ADR 0012). It adds an **agent API**
to the game: a bound service through which the agent
app gets the game's state (board, current piece, hold, next pieces, phase) each time a piece spawns, and
sends commands. The commands go through `GameSession.command`, the same path the on-screen buttons use, so
the rules, timing, menus and UI are unchanged, and a person can still play it by hand.

This is a departure from the project brief (an unmodified game read through the screen), kept as a
separate, optional build. See ADR 0007.

- The modified build installs **beside** the F-Droid one: application id `pt.tiago.blocknight.api`,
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
git submodule update --init game-mod/block-night
cd game-mod/block-night
git config core.autocrlf false   # the content files are checksummed; CRLF breaks the build on Windows
./gradlew :app:assembleDebug     # needs local.properties with sdk.dir
adb install -r app/build/outputs/apk/debug/app-debug.apk
# then reinstall the agent app so it is granted the API permission
adb install -r ../../android/app/build/outputs/apk/debug/app-debug.apk
```

The branch is Block Night 0.3.10 (`46fc444`, the version the rules spec was written from) plus two
commits: "Add an agent API" and "Add Marquee Board". The fork's `upstream` remote is
SyscallBrain/block-night; take a new Block Night release by merging its tag into `agent-api`.

## Protocol (android.os.Messenger)

- Agent → game: `MSG_REGISTER` (1) with `replyTo`; `MSG_COMMANDS` (2) with `seq` (the state it answers;
  stale answers are dropped) and `commands`, an array of Block Night `Command` names, applied in order in
  the next tick.
- Game → agent: `MSG_STATE` (3) on every spawn and phase change: `seq`, `phase`, `mode`, `speed`,
  `board` (10×40 ints, bottom-up), `active` + `activePos` (rot, x, y), `hold`, `holdUsed`, `next`,
  `pieces`, `lines`, `zenClears`, `ticks`, `outcome`, and the board's `width`, `height` and `visible` rows.

The `adversary-mode` branch adds **Player vs Adversary** (Free play; ADR 0013). After each lock `openPick` names the queue position to
fill. The agent answers with `MSG_PICK` (4): that `position` and `odds`, seven chances in the order I O T S Z J L. The game draws the
piece from them and publishes the state again. A match's state also has `cap`, `dial`, `evidence`, `fallbacks` and the last 280 drawn
pieces (`picks`, `since`, `run`). Each finished match adds a line to `files/matches_dial.csv` in the game's data.

The branch also adds a game style, **Marquee Board** (Free play, below Zen; ADR 0011): a 20×80 board with
40 visible rows, the seven tetrominoes plus five small pieces (`MONO`, `DOMINO`, `TRI_I`, `TRI_V` and
`SPLIT`, board codes 11..15) dealt from a 12-piece bag, and Zen's rule that topping out removes bottom
rows (7 here) instead of ending the game. It keeps no statistics and is not saved. The other modes, their
7-piece bag and the F-Droid build are unchanged.

Block Night is MIT-licensed (© its authors); the fork keeps that license and its credit.
