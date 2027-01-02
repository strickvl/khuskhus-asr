# Replaying the selector experiment

For transcription, follow the [selector setup](selector.md#run-the-local-selector). The public package includes the weights and inference code that scored **17.74%** on all 726 FLEURS recordings and **16.88%** on [LTDI's overlapping subset](ltdi.md). The original GPU system scored 18.15% and 17.36% respectively. Scribe v3's published LTDI result is 0.44 points lower than the selector's.

The checks below require the GitHub research code, original training files and private candidate lists. The public download excludes the recordings, predictions and intermediate files. You can inspect the [frozen settings](../results/selector-frozen.json) and [aggregate results](../results/selector-test.json) without those files.

## Check the saved run

From the repository root, use the Python environment with the [selector dependencies](../requirements/selector.txt). The saved workspace contains the original recordings, beam lists, feature files, both sets of predictions and the LTDI reference TSV. Keep those files local. The aggregate report contains hashes and counts.

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
check_dir=$(mktemp -d)
cmp data/selector/frozen.json results/selector-frozen.json
python scripts/selector_report.py --out "$check_dir/report.json"
cmp "$check_dir/report.json" results/selector-test.json
python -I -S tests/audit_scores.py data/selector/metrics/test_*.json
```

[The report](../scripts/selector_report.py) verifies the locked files, reapplies the stored coefficients without fitting and checks the raw and normalized score totals. The separate standard-library audit recomputes edit counts without the project scorer. To replay the last 36 development fits and summarize the earlier logs, also run the following command. This requires the optional language-model features and eleven earlier experiment logs.

```bash
python scripts/selector_sweep.py --earlier data/selector --out "$check_dir/grid.json"
cmp "$check_dir/grid.json" results/selector-development.json
```

## Building a new experiment

Use a separate GitHub checkout for training. Several commands intentionally refuse to replace outputs. Download only the five original GPU files before fitting the two adapted text models.

```bash
uv run --no-project --python 3.12 scripts/download.py khuskhus-gpu
```

The `khuskhus-selector` download and full Hugging Face snapshot already contain `data/selector/style-bpe.pt` and `data/selector/style-char.pt`. The training script will stop if those outputs exist. Keep the inference package separate.

Follow the [training recipe](training.md) to prepare the screened manifests, `data/cuts/large`, `data/risk/train-risk-all.jsonl`, the full BPE and character training corpora and the original three-speed development and test lists. Use the training environment with `onnx-asr` and ONNX Runtime from [the selector requirements](../requirements/selector.txt) and the [pinned IndicConformer files](selector.md#run-the-local-selector).

Keep the original predictions alongside the candidate lists. The replay verifies the development file `data/preds/omni-native40-3x8-tf-small-full/dev_fleurs.jsonl` and all seven `data/preds/khuskhus-accuracy/test_*.jsonl` files against the hashes from the release. The [LTDI check](ltdi.md) also needs the pinned `data/raw/fleurs/test.tsv`. Check those files before doing new GPU work. This step creates the test inventory used by the freeze command.

```bash
set -euo pipefail
mkdir -p data/selector
PYTHONPATH=scripts python - <<'PY'
import json
from pathlib import Path
from ltdi import TEST_SHA
from rescore import sha256

dev = json.loads(Path("results/selection.json").read_text())["selection"]["accuracy"]
assert sha256(Path("data/preds") / dev["name"] / "dev_fleurs.jsonl") == dev["predictions_sha256"]
assert sha256(Path("data/raw/fleurs/test.tsv")) == TEST_SHA
PY
python scripts/selector_final.py inventory
```

The selector data builder checks the audited pool of 24,635 training recordings. It rejects exact overlaps by recording ID, PCM fingerprint or normalized prompt with any of the nine reserved sets before augmentation. Each of the two manifest parts can run on a different GPU. We used one recording per batch.

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
for stage in pilot challenge transfer; do
  python scripts/selector_data.py "$stage"
done
for name in smoke train-pilot train-challenge train-transfer; do
  for part in 0 1; do
    python scripts/omni.py --name selector-v1 --offload --nbest --batch 1 \
      --share-prefix --beams 8 --views 3 --pool --prior-original-only \
      --char-dir models/khuskhus-accuracy/char --char-bonus 1 --char-scale 0.4 \
      "data/selector/$name-$part.jsonl"
  done
done
python scripts/selector_style.py --train --device cuda --epochs 4
```

The two small smoke lists repeat the first four recordings of each pilot part. Check those outputs against the beginning of each pilot run. Exclude them from fitting. The adapted checkpoints contain the best validation epoch for each model, using 124 held-back training prompts. A new run can have different checkpoint bytes. Keep its artifacts and newly generated lock together.

## Extract features and freeze

The first command in the function below creates the base features. The second subtracts the matching released text scores from the adapted text scores. The last uses the same candidate order for the acoustic check. The released search may provide the same spelling more than once. We group complete normalized alternatives and use the first raw spelling in that order.

```bash
selector_features_for() {
  local name=$1 manifest=$2 beams=$3
  local inputs=(--manifest "$manifest/$name.jsonl" --nbest "$beams/$name.jsonl")
  python scripts/selector_features.py "${inputs[@]}" --threads 4 --out "data/selector/base/$name.jsonl"
  python scripts/selector_style.py "${inputs[@]}" --device cpu --threads 4 --out "data/selector/style/$name.jsonl"
  python scripts/selector_indic.py "${inputs[@]}" --threads 3 --out "data/selector/indic/$name.jsonl"
}
for part in train-{pilot,challenge,transfer}-{0,1}; do
  selector_features_for "$part" data/selector data/nbest/selector-v1
done
selector_features_for dev_fleurs data/manifests data/nbest/omni-native40-3x8
python scripts/selector_final.py freeze
digest=$(sha256sum data/selector/frozen.json | cut -d' ' -f1)
python scripts/selector_final.py apply --split dev_fleurs --sha256 "$digest"
```

The inventory fingerprints the previous release and its candidate files. Freezing fits on only the two transfer lists, checks the development rule and verifies label-free replay. The recorded lock is [919499be…](../results/selector-frozen.json). A new freeze includes its own timestamp, so its digest changes. Do not mix it with the recorded results. The original GPU score has a fixed coefficient of 0.5. The three learned coefficients multiply the acoustic log probability, the change in character log probability and the change in subword log probability.

The public transcription commands check the exact `results/selector-frozen.json` digest, the original selection record, the pinned source files and the weights. The `--weights-dir` flag only relocates the two adapted files. To evaluate a new fit, use the research commands below with its own digest.

## Apply one fixed rule

Before scoring the primary test we reproduced the original GPU predictions byte for byte. The extra replay check is specific to the [two tied spellings](selector.md#replaying-the-decisions). It does not change the selector.

```bash
model=models/khuskhus-accuracy
python scripts/language_model.py rescore --device cpu --name selector-replay-original \
  --count-failures --weights "$model/best.pt" --tokenizer "$model/bpe.model" \
  --settings "$model/settings.json" --nbest data/nbest/khuskhus-accuracy-beam \
  data/manifests/test_fleurs.jsonl
cmp data/preds/{selector-replay-original,khuskhus-accuracy}/test_fleurs.jsonl

mkdir -p data/selector/metrics
for split in test_{fleurs,pvspeech,slr43,slr54,neptel,iv,nepbench}; do
  selector_features_for "$split" data/manifests data/nbest/khuskhus-accuracy-beam
  if [[ "$split" == test_fleurs ]]; then
    python scripts/selector_replay.py --split "$split" --sha256 "$digest"
  else
    python scripts/selector_final.py apply --split "$split" --sha256 "$digest"
  fi
  python scripts/score.py "data/manifests/$split.jsonl" khuskhus-selector-v1 khuskhus-accuracy \
    --paired --out "data/selector/metrics/$split.json"
  python -I -S tests/audit_scores.py "data/selector/metrics/$split.json"
done
python scripts/ltdi.py khuskhus-selector-v1 khuskhus-accuracy --out data/selector/metrics/ltdi.json
python scripts/iv_compare.py data/selector/metrics/test_iv.json --out data/selector/by-speaker.json
```

The last command checks the prediction hashes and original counts first. Then it repeats the paired interval with speakers linked across recordings. It leaves the original per-recording comparison alone.

For a new experiment, compare against its own pre-test lock and keep its scores separate from this report. For verification of the original run, the commands at the top use the original lock and existing outputs.
