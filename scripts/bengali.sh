#!/usr/bin/env bash
# Independent cross-lingual control. No weights or vocabulary from TinyASR-ne.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export NCCL_NVLS_ENABLE=0 PYTORCH_ALLOC_CONF=expandable_segments:True
tag=${2:-trial}
steps=${3:-4800}
source_model=${4:-bn}
case "$source_model" in bn|indic) ;; *) echo "Use the bn or indic encoder" >&2; exit 2 ;; esac
label="$source_model-$tag"
dir="exp/$label"
tok="data/tok_$tag"
cuts="data/cuts/$tag"
py=.venv/bin/python
train=(.venv/bin/torchrun --standalone --nproc_per_node=2 scripts/train_nepali.py
       --tok-dir "$tok" --mix "$cuts/mix.json" --valid "$cuts/valid.jsonl.gz"
       --num-workers 5 --quadratic-duration 30 --log-every 50)
frozen=(--init "data/init/$source_model.pt" --freeze-encoder --no-spec-aug --max-duration 310
        --lr-enc 0 --lr-head 3e-3 --seed 41)
tune=(--strict-init --speed-perturb --phone-prob 0.1 --gain-prob 0.22 --max-duration 195
      --lr-enc 1.2e-4 --lr-head 4e-4 --seed 42)
case "$1" in
    data)
        if [[ "$tag" == trial || -e "$tok" ]]; then
            echo "Use a fresh tag for the full speaker-filtered corpus." >&2
            exit 1
        fi
        "$py" scripts/corpus.py --tag "$tag" --tok "$tok" --new-vocab 1536 \
            fleurs=0.16 slr54=0.28 parliament=0.16 iv=0.40
        "$py" scripts/check_cuts.py --out "results/$tag-inputs.json" "$tag"
        ;;
    smoke)
        "${train[@]}" "${frozen[@]}" --exp-dir "$dir/smoke-frozen" --steps 8 --warmup 2
        "${train[@]}" "${tune[@]}" --exp-dir "$dir/smoke-full" --steps 10 --warmup 3 \
            --init "$dir/smoke-frozen/best.pt"
        "$py" scripts/export_zapformer.py "$dir/smoke-full/best.pt" "$tok" "models/$label-smoke.tzf.gz"
        "$py" scripts/evaluate.py --name "$label-smoke" --model "models/$label-smoke.tzf.gz" \
            --threads 2 --limit 3 data/manifests/dev_fleurs.jsonl
        ;;
    heads)
        "${train[@]}" "${frozen[@]}" --exp-dir "$dir/heads" --steps 1000 --warmup 80 \
            --save-every 500 --valid-every 250
        ;;
    full)
        "${train[@]}" "${tune[@]}" --init "$dir/heads/best.pt" --exp-dir "$dir/full" \
            --steps "$steps" --warmup 240 --save-every 800 --valid-every 800
        "$py" scripts/select_top_checkpoints.py "$dir/full" "$dir/full/soup.pt" --top-k 3 --min-step 800
        "$py" scripts/export_zapformer.py "$dir/full/soup.pt" "$tok" "models/$label.tzf.gz"
        ;;
    qat)
        "${train[@]}" --init "$dir/full/soup.pt" --exp-dir "$dir/qat" --strict-init \
            --steps 800 --warmup 50 --save-every 200 --valid-every 200 --max-duration 185 \
            --lr-enc 4e-5 --lr-head 4e-5 --seed 43 --speed-perturb --qat --freeze-dec-join
        "$py" scripts/select_top_checkpoints.py "$dir/qat" "$dir/qat/soup.pt" --top-k 3 --min-step 200
        "$py" scripts/export_zapformer.py "$dir/qat/soup.pt" "$tok" "models/$label-qat.tzf.gz"
        ;;
    *) echo "Use bengali.sh {data|smoke|heads|full|qat} [data tag] [full updates] [bn|indic]" >&2; exit 2 ;;
esac
