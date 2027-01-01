#!/usr/bin/env bash
# Full mixed-corpus adaptation. Start from the inherited full-precision weights.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export NCCL_NVLS_ENABLE=0 PYTORCH_ALLOC_CONF=expandable_segments:True
py=.venv/bin/python
tok=data/tok_ne
cuts=data/cuts/full
output=exp/full
train=(.venv/bin/torchrun --standalone --nproc_per_node=2 scripts/train_nepali.py
       --tok-dir "$tok" --mix "$cuts/mix.json" --valid "$cuts/valid.jsonl.gz"
       --num-workers 5 --quadratic-duration 30 --log-every 50 --speed-perturb --strict-init)
tune=(--init data/init/ne_plus.pt --phone-prob 0.12 --gain-prob 0.22 --max-duration 220
      --lr-enc 3.5e-5 --lr-head 1.2e-4 --seed 771)
quant=(--max-duration 195 --lr-enc 2e-5 --lr-head 2e-5 --phone-prob 0.12 --gain-prob 0.22
       --seed 772 --qat --freeze-dec-join)

case "$1" in
    data)
        "$py" scripts/corpus.py --tag full fleurs=0.18 slr54=0.26 parliament=0.18 iv=0.38
        "$py" scripts/check_cuts.py --out results/full-inputs.json full
        ;;
    smoke)
        "${train[@]}" "${tune[@]}" --exp-dir "$output/smoke-float" --steps 10 --warmup 2
        "${train[@]}" "${quant[@]}" --exp-dir "$output/smoke-qat" --init "$output/smoke-float/best.pt" \
            --steps 7 --warmup 2 --save-every 4 --valid-every 4
        "$py" scripts/select_top_checkpoints.py "$output/smoke-qat" "$output/smoke-qat/soup.pt" --top-k 2 --min-step 4
        "$py" scripts/export_zapformer.py "$output/smoke-qat/soup.pt" "$tok" models/full-smoke.tzf.gz
        "$py" scripts/evaluate.py --name full-smoke --model models/full-smoke.tzf.gz \
            --threads 2 --limit 3 data/manifests/dev_fleurs.jsonl
        ;;
    train)
        "${train[@]}" "${tune[@]}" --exp-dir "$output/train" --steps 8000 --warmup 300 \
            --save-every 800 --valid-every 800
        "$py" scripts/select_top_checkpoints.py "$output/train" "$output/train/soup.pt" --top-k 3 --min-step 800
        "$py" scripts/export_zapformer.py "$output/train/soup.pt" "$tok" models/full-ptq.tzf.gz
        ;;
    qat)
        "${train[@]}" "${quant[@]}" --exp-dir "$output/qat" --init "$output/train/soup.pt" \
            --steps 800 --warmup 50 --save-every 160 --valid-every 160
        "$py" scripts/select_top_checkpoints.py "$output/qat" "$output/qat/soup.pt" --top-k 3 --min-step 160
        "$py" scripts/export_zapformer.py "$output/qat/soup.pt" "$tok" models/full-qat.tzf.gz
        ;;
    *) echo "Use train_full.sh {data|smoke|train|qat}" >&2; exit 2 ;;
esac
