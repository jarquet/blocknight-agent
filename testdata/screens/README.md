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

| `zen_stack_mid_game.png` | Zen playing, stack of 9 pieces | I held in the hold box; a falling I with its ghost below. Note that O is gold (accent), not yellow, and Z is pink |
| `zen_danger_before_clear.png` | Stack reaching the top row (piece 14) | **Danger tint = a red board frame**, not a fill |
| `zen_after_clear.png` | The next frame (piece 15) | **Zen clear:** the bottom 10 rows are gone and everything above shifted down 10. The HUD "lines" counter does not change, and there is no animation |
| `run_over_result_sheet.png` | **Game over** ("Run over" result sheet), from a Marathon loss | The same sheet that a Zen hold-swap block-out shows. Note that **"Free play" (exit) sits where the Drop key was** (y ≈ 2030–2170), so a late Drop tap leaves the game |

| `zen_spawn_column_stack.png` | Zen playing, 25 pieces stacked by gravity in the spawn column (the first agent build never acted) | Hold box empty (dashed outline); with `zen_playing_ui.xml`, the uiautomator dump of the same screen. Note the pause button's content description is **"Paused"**, and the hold box and the Hold key are both labelled "Hold" |

The `.jpg` files are lossy and were taken with the phone's screenshot button. The `.png` files are lossless and were taken with `adb exec-out screencap -p`. Use PNGs for future parser goldens.
