#!/bin/bash
# Phase D: fine-tune the Adversary for each rule setting, then play each against v1 on the validation seeds.
# Run from the repository root on a Spark. Finished runs are skipped, interrupted ones resume.
export PYTHONPATH=. ; PY=${PY:-$HOME/venv/bin/python}
mkdir -p runs/logs runs/phaseD
one() {
  t=$1; p=$2; name=d_t${t}_p${p}
  [ -f runs/$name/done ] || $PY -u -m train.adversary.train_adversary --config train/configs/adversary_d.json --resume \
    --set "name=\"$name\"" --set "stages=[{\"steps\":6000,\"penalty\":{\"threshold_sd\":$t,\"penalty_picks\":$p}}]" >> runs/logs/$name.log 2>&1
  $PY -u -m train.adversary.match --player v1=train/value_rl/checkpoints/v1.pt --games 100 --cap 1000 --threshold $t --picks $p \
    --dealer $name=runs/$name/best.pt --dealer avoid:$name=runs/$name/best.pt --out runs/phaseD/$name.json >> runs/logs/$name.log 2>&1
}
for p in 3 1 5; do   # two at a time
  one 3.0 $p & one 2.5 $p & wait
done
touch runs/phaseD/done
