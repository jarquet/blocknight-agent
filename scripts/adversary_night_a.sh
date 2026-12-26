#!/bin/bash
# The night's sequence on Spark A: Phase C run c6, then the Phase D sweep, then alternating rounds (Phase E).
# Each part skips what is finished and resumes what was interrupted.
export PYTHONPATH=. ; PY=${PY:-$HOME/venv/bin/python}
while [ ! -f runs/adversary_c6/done ]; do sleep 20; done
[ -f runs/phaseD/done ] || bash scripts/adversary_phase_d.sh
mkdir -p runs/pool
$PY -u -m train.adversary.rounds --name rounds_a --players train/value_rl/checkpoints/v1.pt runs/pool/p1.pt \
  --adversaries runs/scripted/a0.pt runs/adversary_c6/best.pt --minutes-player 30 --minutes-adversary 30 --stop-at ${STOP_AT:-05:30} --seed 0 >> runs/logs/rounds_a.log 2>&1
