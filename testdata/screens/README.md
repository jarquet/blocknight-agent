# Golden screenshots

Captured on the target phone: a Galaxy S22 (SM-S901U), Android 14, 1080×2340, running Block Night 0.3.10.

| File | State | Notes |
|---|---|---|
| `home.jpg` | Home menu | "Free play · Resume Zen" card |
| `free_play_menu_top.jpg` | Free play menu (top) | "Resume · Zen" button at the top |
| `free_play_menu_zen.jpg` | Free play menu (scrolled) | Zen card with Speed stepper and Play |
| `zen_playing_gesture_controls.jpg` | Zen playing, **gesture** controls | Board is wider without the button pad (frame ≈ x 22–884) |
| `zen_countdown_new_game.jpg` | Zen 3-2-1 countdown, new game | The digit overlays the board centre; the T spawns with its point hidden at y=20 |
| `zen_playing_buttons_empty_board.jpg` | Zen playing, **Buttons** controls | Board frame ≈ x 78–828, y 357–1838 (~73 px cells); pad below |
| `zen_paused.jpg` | Pause sheet | Resume / Restart / Save and exit; the board is dimmed |
| `zen_countdown_after_resume.jpg` | Countdown after Resume | The piece is mid-board, with the digit drawn over it |

These are lossy JPEGs taken with the phone's screenshot button. Later goldens for the parser should be lossless PNGs taken with `adb exec-out screencap -p`.

Still missing: a board with locked pieces, a high stack (danger tint), and a Zen clear.
