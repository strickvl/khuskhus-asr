#!/usr/bin/env bash
# Run in stage order from a clean directory. Data stay in the ignored data/ tree.
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

case "$1" in
    download)
        "$py" scripts/download.py fleurs neptel pvspeech slr43 parliament slr54-index tiny-ne bn text
        "$py" scripts/archives.py slr54 --workers 4
        "$py" scripts/archives.py iv --workers 3
        ;;
    primary)
        "$py" scripts/prepare.py fleurs neptel pvspeech slr43 parliament
        "$py" scripts/adapt.py
        "$py" scripts/partition.py qa-inputs
        for n in 0 1 2 3; do
            "$py" scripts/evaluate.py --name tiny-ne-qa --model data/raw/tiny-ne/ne.tzf.gz \
                --threads 2 --beam 2 "data/manifests/qa_parl_$n.jsonl"
        done
        ;;
    pilot)
        "$py" scripts/prepare_iv.py --versions 4 5
        "$py" scripts/partition.py parliament --pilot
        if [[ -f data/manifests/test_iv.jsonl ]]; then
            echo "Use a fresh pilot workspace to avoid changing the existing IndicVoices split." >&2
            exit 1
        fi
        cat data/manifests/{iv_v4,iv_v5}.jsonl >data/manifests/train_iv.jsonl
        "$py" scripts/corpus.py --pilot --tag pilot fleurs=70 iv=30
        "$py" scripts/corpus.py --pilot --tag diverse fleurs=0.36 parliament=0.48 iv=0.16
        "$py" scripts/prepare.py slr54
        "$py" scripts/partition.py slr54
        "$py" scripts/corpus.py --pilot --tag slr-mix fleurs=0.25 slr54=0.43 parliament=0.24 iv=0.08
        ;;
    full|full-replay)
        "$py" scripts/prepare.py slr54
        "$py" scripts/prepare_iv.py --versions 1 2 3 4 5
        "$py" scripts/partition.py slr54
        if [[ "$1" == full-replay ]]; then
            "$py" scripts/prepare.py parliament-screen
        else
            "$py" scripts/partition.py parliament
        fi
        "$py" scripts/partition.py iv
        "$py" scripts/make_encoder_init.py --src data/raw/bn/model.safetensors --dst data/init/bn.pt
        ;;
    text|text-full)
        out=${2:-data/lm}
        src=data/raw/text/indic-ne.first-gib
        if [[ "$1" == text-full ]]; then
            out=${2:-data/lmfull}
            src=data/raw/text/ne.txt
            PYTHONPATH=scripts "$py" -c 'from partition import holdout_hashes; holdout_hashes()'
            "$py" scripts/download.py text-full
        fi
        if [[ -s "$out/bpe4k/bpe.model" ]]; then
            echo "Use a fresh destination to avoid mixing text and a previous tokenizer." >&2
            exit 1
        fi
        mkdir -p "$out"
        "$py" scripts/filter_text.py "$src" "$out/ne.txt" \
            --exclude data/manifests/dev_*.jsonl data/manifests/test_*.jsonl --workers 8 >"$out/filter.json"
        "$py" scripts/lm_data.py --source "$out/ne.txt" --dest "$out/bpe4k" --workers 7
        ;;
    *) echo "Use data.sh {download|primary|pilot|full|full-replay|text|text-full}" >&2; exit 2 ;;
esac
