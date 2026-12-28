"""Record every piece dealt in the Player vs Adversary matches on the phone, without touching the match.

    python -m scripts.phone_pieces OUT.jsonl        (runs until stopped; needs adb and a debug build of the game)

The game saves a match every 50 pieces, with its last 280 drawn pieces. This reads that file every few seconds and joins the
overlapping stretches, checking every overlap. One line per change: session, dial, pieces, evidence and the new shapes. What was
drawn after a match's last save (at most 50 pieces) is not saved by the game and so is missing.
"""

import json
import os
import shutil
import subprocess
import sys
import time

ADB = shutil.which("adb") or os.path.join(os.environ.get("LOCALAPPDATA", ""), "Android", "Sdk", "platform-tools", "adb.exe")
READ = [ADB, "exec-out", "run-as", "pt.tiago.blocknight.api", "cat", "files/free.json"]


def main() -> None:
    session, last, tail = None, 0, ""
    while True:
        try:
            d = json.loads(subprocess.run(READ, capture_output=True, timeout=20).stdout)
            m, n = d["snapshot"]["match"], d["snapshot"]["pieces"]
        except (ValueError, KeyError, TypeError, OSError, subprocess.TimeoutExpired):
            time.sleep(3)  # between matches there is no file, and one may be read while it is written
            continue
        picks = m["history"].get("picks", "")  # left out while empty
        if d["sessionId"] != session:
            session, last, tail = d["sessionId"], n, ""
            new, joined = picks, n <= len(picks) + 1  # False: we came in after the start
        elif n > last:
            # a save during a pause may already hold the next draw, so the count can be one off either way
            joined = False
            for k in (n - last, n - last + 1, n - last - 1):
                old = len(picks) - k
                if k >= 0 and 0 < old <= len(tail) and tail[len(tail) - old:] == picks[:old]:
                    joined = True
                    break
            new, last = (picks[old:] if joined else picks), n
        else:
            time.sleep(5)
            continue
        tail = (tail + new)[-280:] if joined else picks
        with open(sys.argv[1], "a", newline="\n") as f:
            f.write(json.dumps({"at": int(time.time()), "session": session, "dial": d.get("dial"), "pieces": n, "joined": joined,
                                "evidence": round(m["evidence"], 3), "fallbacks": m.get("fallbacks", 0), "new": new}) + "\n")
        time.sleep(5)


if __name__ == "__main__":
    main()
