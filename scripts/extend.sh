#!/usr/bin/env bash
# Continue from the Bengali transfer on the same recordings, in a different order.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export NCCL_NVLS_ENABLE=0 PYTORCH_ALLOC_CONF=expandable_segments:True
py=.venv/bin/python
cuts=data/cuts/extend
tok=data/tok_large
dir=exp/bn-extend
steps=24000
budget=142
train=(.venv/bin/torchrun --standalone --nproc_per_node=2 scripts/train_nepali.py
       --tok-dir "$tok" --mix "$cuts/mix.json" --valid "$cuts/valid.jsonl.gz"
       --num-workers 5 --quadratic-duration 30 --log-every 100 --strict-init
       --max-duration "$budget" --speed-perturb --phone-prob 0.14 --gain-prob 0.22)
tune=(--init exp/bn-large/full/soup.pt --lr-enc 7e-5 --lr-head 1.8e-4 --seed 44)

case "$1" in
    data)
        test ! -e "$cuts"
        "$py" scripts/corpus.py --tok "$tok" --tag extend --order-seed 20270101 \
            fleurs=0.08 slr54=0.27 parliament=0.12 iv=0.53
        "$py" scripts/check_cuts.py --workers 4 --out results/extend-inputs.json extend
        ;;
    coverage)
        "$py" scripts/sampler_coverage.py --mix "$cuts/mix.json" --steps "$steps" \
            --duration "$budget" --seed 44 --out results/extend-sampling.json
        ;;
    smoke)
        test -s results/extend-inputs.json
        "${train[@]}" "${tune[@]}" --exp-dir "$dir/smoke" --steps 12 --warmup 2
        "$py" scripts/export_zapformer.py "$dir/smoke/best.pt" "$tok" models/extend-smoke.tzf.gz --fit-scales
        "$py" scripts/evaluate.py --name extend-smoke --model models/extend-smoke.tzf.gz \
            --threads 2 --limit 3 data/manifests/dev_fleurs.jsonl
        ;;
    train)
        test -s results/extend-inputs.json
        test -s results/extend-sampling.json
        "${train[@]}" "${tune[@]}" --exp-dir "$dir/full" --steps "$steps" --warmup 480 \
            --valid-every 1200 --save-every 1200
        PYTHONPATH=scripts "$py" - <<'PY'
import json
from pathlib import Path
from sampler_coverage import verify_consumption

plan = json.loads(Path("results/extend-sampling.json").read_text())
verified = verify_consumption(plan, Path("exp/bn-extend/full"))
Path("results/extend-exposure.json").write_text(json.dumps(verified, indent=2) + "\n")
PY
        "$py" scripts/select_top_checkpoints.py "$dir/full" "$dir/full/soup.pt" --top-k 3 --min-step 1200
        "$py" scripts/export_zapformer.py "$dir/full/soup.pt" "$tok" models/bn-extend.tzf.gz
        "$py" scripts/export_zapformer.py "$dir/full/soup.pt" "$tok" models/bn-extend-fit.tzf.gz --fit-scales
        ;;
    qat)
        "${train[@]}" --init "$dir/full/soup.pt" --exp-dir "$dir/qat" \
            --steps 1200 --warmup 80 --save-every 300 --valid-every 300 \
            --lr-enc 3e-5 --lr-head 3e-5 --seed 45 --qat --freeze-dec-join
        "$py" scripts/select_top_checkpoints.py "$dir/qat" "$dir/qat/soup.pt" --top-k 3 --min-step 300
        "$py" scripts/export_zapformer.py "$dir/qat/soup.pt" "$tok" models/bn-extend-qat.tzf.gz
        ;;
    *) echo "Use extend.sh {data|coverage|smoke|train|qat}" >&2; exit 2 ;;
esac
