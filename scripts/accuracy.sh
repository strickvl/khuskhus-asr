#!/usr/bin/env bash
# Run each stage on a single GPU with ~24 GiB. Generated artifacts stay local.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
py=.venv/bin/python
omni=("$py" -u scripts/omni.py)
train=data/manifests/train_fleurs.jsonl
dev=data/manifests/dev_fleurs.jsonl
cache=${AUG_CACHE:-data/cache/omni-aug}
case "$1" in
    cache)
        "${omni[@]}" --encode --batch 3 "$dev" "$train"
        ;;
    train)
        "${omni[@]}" --train exp/omni-fleurs --accum 6 --epochs 5 --lr 6e-5 "$train"
        ;;
    augment)
        "${omni[@]}" --encode --batch 3 --augment --cache "$cache" "$train"
        "${omni[@]}" --train exp/omni-aug --accum 6 --epochs 2 --lr 4e-5 --full-attention \
            --augment --cache "$cache" --validation-cache data/cache/omni "$train"
        ;;
    dev)
        # Example: bash scripts/accuracy.sh dev omni-fleurs/1 e1 4
        adapter=()
        if [[ "$2" != base ]]; then adapter=(--adapter "exp/$2"); fi
        name="omni-$3"
        config=(--batch 8)
        if [[ "$4" -gt 1 ]]; then config=(--beams "$4" --batch 5 --nbest); fi
        "${omni[@]}" --name "$name" "${adapter[@]}" "${config[@]}" "$dev"
        "$py" scripts/score.py "$dev" "$name" omni-hf-base --paired
        ;;
    *) echo "Use accuracy.sh {cache|train|augment|dev}" >&2; exit 2 ;;
esac
