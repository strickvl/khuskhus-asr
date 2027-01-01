#!/usr/bin/env bash
# First adaptation while the larger archives are in flight.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
common=(--tok-dir data/tok_ne --mix data/cuts/pilot/mix.json --valid data/cuts/pilot/valid.jsonl.gz
        --strict-init --num-workers 4 --max-duration 96 --log-every 50)
"$PY" -u scripts/train_nepali.py "${common[@]}" --init data/init/ne_plus.pt \
    --exp-dir exp/pilot --steps 1500 --warmup 100 --lr-enc 4e-5 --lr-head 1.6e-4 \
    --save-every 250 --valid-every 250 --speed-perturb --seed 41
"$PY" scripts/select_top_checkpoints.py exp/pilot exp/pilot/soup.pt --top-k 3 --min-step 250
"$PY" scripts/export_zapformer.py exp/pilot/soup.pt data/tok_ne models/pilot-ptq.tzf.gz
"$PY" -u scripts/train_nepali.py "${common[@]}" --init exp/pilot/soup.pt \
    --exp-dir exp/pilot_qat --steps 300 --warmup 30 --lr-enc 1.5e-5 --lr-head 1.5e-5 \
    --save-every 100 --valid-every 100 --qat --freeze-dec-join --seed 42
"$PY" scripts/export_zapformer.py exp/pilot_qat/best.pt data/tok_ne models/pilot-qat.tzf.gz
for name in pilot-ptq pilot-qat; do
    "$PY" scripts/evaluate.py --name "$name" --model "models/$name.tzf.gz" data/manifests/dev_fleurs.jsonl
done
"$PY" scripts/score.py data/manifests/dev_fleurs.jsonl pilot-qat pilot-ptq tiny-ne --paired
