#!/usr/bin/env bash
# Continue the Nepali model with read speech and narrowband augmentation.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
py=.venv/bin/python
common=(--tok-dir data/tok_ne --mix data/cuts/slr-mix/mix.json --valid data/cuts/slr-mix/valid.jsonl.gz
        --init exp/diverse/soup.pt --strict-init --speed-perturb --num-workers 5 --max-duration 162
        --lr-enc 2.5e-5 --lr-head 7.5e-5 --seed 53)
case "$1" in
    smoke)
        "$py" -u scripts/train_nepali.py "${common[@]}" --exp-dir exp/aug-smoke --steps 7 \
            --warmup 2 --phone-prob 1 --gain-prob 1 --log-every 2
        ;;
    train)
        "$py" -u scripts/train_nepali.py "${common[@]}" --exp-dir exp/slr --steps 1500 \
            --warmup 100 --phone-prob 0.18 --gain-prob 0.30 --valid-every 300 --save-every 300
        "$py" scripts/select_top_checkpoints.py exp/slr exp/slr/soup.pt --top-k 3 --min-step 300
        "$py" scripts/export_zapformer.py exp/slr/soup.pt data/tok_ne models/slr-ptq.tzf.gz
        ;;
    qat)
        "$py" -u scripts/train_nepali.py --tok-dir data/tok_ne --mix data/cuts/slr-mix/mix.json \
            --valid data/cuts/slr-mix/valid.jsonl.gz --init exp/slr/soup.pt --strict-init \
            --exp-dir exp/slr_qat --steps 600 --warmup 40 --lr-enc 2.0e-5 --lr-head 2.0e-5 \
            --qat --freeze-dec-join --speed-perturb --num-workers 5 --max-duration 142 --seed 54 \
            --phone-prob 0.12 --gain-prob 0.25 --valid-every 120 --save-every 120
        "$py" scripts/select_top_checkpoints.py exp/slr_qat exp/slr_qat/soup.pt --top-k 3 --min-step 120
        "$py" scripts/export_zapformer.py exp/slr_qat/soup.pt data/tok_ne models/slr-qat.tzf.gz
        ;;
    *) echo "Use slr.sh {smoke|train|qat}" >&2; exit 2 ;;
esac
