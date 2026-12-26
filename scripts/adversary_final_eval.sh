#!/bin/bash
# Final results on the HELD-OUT seeds: every Player in runs/final/players against every dealer.
#   scripts/adversary_final_eval.sh OUT PLAYER [PLAYER ...]      (names in runs/final/players, without .pt)
# Comparison dealers: 7-bag, uniform, S/Z, and the scripted dealers built on a0. Full precision, 100 games.
# AVOID=1 also plays every Adversary with avoidable penalties forbidden.
set -e
export PYTHONPATH=. ; PY=${PY:-$HOME/venv/bin/python}
out=$1; shift
dealers="--dealer bag --dealer uniform --dealer sz --dealer avoid:a0=runs/scripted/a0.pt --dealer fair:a0=runs/scripted/a0.pt"
for f in runs/final/adversaries/*.pt; do n=$(basename $f .pt); dealers="$dealers --dealer $n=$f"
  [ -z "$AVOID" ] || dealers="$dealers --dealer avoid:$n=$f"; done
players=""; for n in "$@"; do players="$players --player $n=runs/final/players/$n.pt"; done
$PY -u -m train.adversary.match $players $dealers --games 100 --cap ${CAP:-1000} --seeds ${SEEDS:-eval} \
  --threshold 3 --picks 3 --out runs/final/$out.json
touch runs/final/$out.done
