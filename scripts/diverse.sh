#!/usr/bin/env bash
# First full run with parliamentary speech. One GPU per command.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
py=.venv/bin/python
common=(--tok-dir data/tok_ne --mix data/cuts/diverse/mix.json --valid data/cuts/diverse/valid.jsonl.gz
        --strict-init --num-workers 5 --max-duration 142 --log-every 50)
case "$1" in
    train)
        "$py" -u scripts/train_nepali.py "${common[@]}" --init data/init/ne_plus.pt \
            --exp-dir exp/diverse --steps 3000 --warmup 150 --lr-enc 3e-5 --lr-head 1.2e-4 \
            --speed-perturb --valid-every 500 --save-every 500 --seed 51
        ;;
    average)
        "$py" scripts/select_top_checkpoints.py exp/diverse exp/diverse/soup.pt --top-k 3
        "$py" scripts/export_zapformer.py exp/diverse/soup.pt data/tok_ne models/diverse-ptq.tzf.gz
        ;;
    qat)
        "$py" -u scripts/train_nepali.py "${common[@]}" --init exp/diverse/soup.pt \
            --exp-dir exp/diverse_qat --steps 750 --warmup 50 --lr-enc 2.5e-5 --lr-head 2.5e-5 \
            --save-every 150 --valid-every 150 --qat --freeze-dec-join --speed-perturb --seed 52
        "$py" scripts/select_top_checkpoints.py exp/diverse_qat exp/diverse_qat/soup.pt --top-k 3 --min-step 150
        "$py" scripts/export_zapformer.py exp/diverse_qat/soup.pt data/tok_ne models/diverse-qat.tzf.gz
        ;;
    *) echo "Use diverse.sh {train|average|qat}" >&2; exit 2 ;;
esac
