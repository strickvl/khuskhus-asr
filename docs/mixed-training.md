# Can the compact recognizer learn English spellings?

**Yes, but we kept the original speech model.** After a small update with English words in Latin script, the recognizer matched **1,259 of 2,703** such words from a fourth speaker, up from two. It made 1,684 fewer word errors on that speaker and 180 more on our usual Nepali reading check. The release includes the recipe and aggregate results. We left the trial weights out of the download because the gains need testing with more speakers.

On [Nepali-English podcasts](podcasts.md#could-a-better-text-model-pick-the-right-english-words), the speech recognizer could spell almost every English word using the letters in its vocabulary. It almost never proposed the right spelling in any of the 64 transcripts passed to either text model. This experiment changes the speech recognizer itself.

## What we measured

We used only the **training portion** of the [Nepglish speech collection](https://huggingface.co/datasets/nepglish-stt/nepglish-custom-stt-dataset/tree/205dda82907e2ce02a473e3a3b37de62fb839fc1). The publisher labels the dataset Apache 2.0. All our measurements here are exploratory. We neither fetched nor scored the official test split.

We set aside all 625 recordings from one of the four training speakers, the last identifier in alphabetical order (`speaker6`). We kept every answer, even if it contained unknown tokens or the model produced nothing. We also used all 305 FLEURS development recordings to check for regressions in read Nepali. Both models used the same Linux file decoder, four CPU threads, beam width of four and no text model.

| Recordings | File model | Word errors | Word error | Character error | Empty answers |
|---|---|---:|---:|---:|---:|
| Nepglish | Original | 5,336 / 8,126 | 65.67% | 42.01% | 0 |
| Nepglish | After 800 updates | 3,652 / 8,126 | 44.94% | 20.97% | 0 |
| FLEURS dev | Original | 1,233 / 5,216 | 23.64% | 8.46% | 0 |
| FLEURS dev | After 800 updates | 1,413 / 5,216 | 27.09% | 9.58% | 0 |

Before training, we set three goals. Lower word error on the reserved speaker by at least three percentage points, recover at least 10% of the Latin-script words, and add at most half a percentage point of error on FLEURS development. The update met the first two goals. Word error on the reserved speaker fell by **20.72 percentage points** and Latin-script recall reached **46.6%**. The increase of **3.45 points** on read Nepali exceeded our limit of 0.50.

## Which words did it learn?

We counted a Latin-script word only when it occurred in the same clip as the reference spelling, after [the usual normalization](protocol.md). Each occurrence could count once. This measure ignores order and position. Word error takes order into account. A loanword spelled in Devanagari does not count as a Latin-script match.

| Latin spellings on the 625 clips | Original | After 800 updates |
|---|---:|---:|
| Seen in the 800 updates | 2 of 2,216 (0.1%) | 1,217 of 2,216 (54.9%) |
| Absent from the 800 updates | 0 of 487 (0.0%) | 42 of 487 (8.6%) |
| All occurrences | 2 of 2,703 (0.1%) | 1,259 of 2,703 (46.6%) |

The updated model proposed 2,154 Latin-script words. Of those, 1,259 (58.4%) matched the reference within their own clip. The model was much better at spellings it had seen during the update.

We divided the spellings by whether they appeared in the labels the optimizer actually read in the 800 updates. An absent spelling could have occurred in the original model's training. We cannot infer from one voice how well this would work on unfamiliar accents, speakers or podcasts.

## Did the cost on read speech come from writing words in English?

The extra errors affected ordinary Nepali writing too. On **261 recordings where neither the reference nor either answer contained any Latin letters**, the updated recognizer made 134 more word errors. That accounts for nearly three quarters of the total increase.

| Where Latin letters occurred | Clips | Reference words | Original errors | Updated errors |
|---|---:|---:|---:|---:|
| In the reference | 35 | 701 | 249 | 284 |
| Only in one or both recognizers' answers | 9 | 177 | 40 | 51 |
| Nowhere | 261 | 4,338 | 944 | 1,078 |

We investigated this after seeing the regression, using the same saved development outputs. The groups depend on what the models wrote. This breakdown locates the extra errors. It cannot tell us why training caused them.

## What changed in training?

1. **Keep the English letters.** The two training files contain 2,511 distinct recordings. We used the `text` field, which retains Latin spellings, and the original tokenizer. We checked the target token IDs with both SentencePiece and the training tokenizer. We used each complete 16 kHz file and measured duration from its sample count.
2. **Remove overlap.** We excluded matching clip IDs, exact waveforms or normalized prompts from the reserved speaker and the nine original development and test sets. For podcasts, we excluded matches on waveform or normalized prompt. We also rejected duplicates within the remaining data. This removed 17 new clips, and two more had unknown or empty token sequences. We reserved 80 examples for monitoring loss. That left **1,787 new training clips from three people**, totaling 2.54 hours. We also checked all 360,933 original training recordings against the reserved speaker. None matched on exact decoded audio or normalized prompt. The check cannot rule out the same voice in another corpus or earlier pretraining.
3. **Mix in ordinary Nepali.** We selected 4,096 eligible examples from the original training pool. We set the sampling weights to target 55% of audio duration from the new clips and 45% from the original pool. The optimizer received 33,760 examples, including repeats. They represented 48.53 hours before speed changes, of which 28.05 hours (57.8%) came from the three new speakers. We verified the order and identity of the examples on both GPUs.
4. **Fix the number of updates.** We tested loading, training, export and decoding on a 12-step probe. We then restarted from the parent checkpoint, ran 800 updates on two RTX 4090s and exported that last checkpoint with the same activation calibration as the release. We did not select a checkpoint based on the development scores.
5. **Verify the predictions.** We recorded the model, decoder, vocabulary and audio hashes before decoding. The control reproduced all 305 previously recorded FLEURS development answers. We checked raw and normalized edit counts independently, then rechecked empty outputs and Latin-script counts. See the [complete aggregate results](../results/nepglish.json) for the frozen inputs, observed batches and raw and normalized counts. The resulting speech weights stay separate from the local package.

## Repeat this diagnostic

This is a training experiment. The starting point is the exact floating-point checkpoint from the [short speech update](training.md#short-final-speech-update), SHA-256 `dec35b818c6b63c81f1df0b2a60342e4ef56d8194c0e882c2e9413c269976922`. A fresh training run can give slightly different weights. The downloaded 35 MiB file is suitable for the control, but it cannot recreate that checkpoint. The checks deliberately stop if the parent weights, speech vocabulary, replay manifest or nine reserved manifests differ.

Use the [Linux training environment](training.md#environment), the original `extend` cuts and training manifest `data/risk/train-risk-all.jsonl`, and the [podcast fingerprints](podcasts.md#repeat-the-check). Create `data/selector/cycle-audit.json` with [the input check](compact-experiments.md#repeat-the-matched-training) if you have not already run it. You can skip the two 16,800-step jobs. Run the following in Bash from the repository root in a fresh experiment directory tree. Keep the two GPUs free for training.

```bash
set -euo pipefail
umask 077
source .venv/bin/activate
export PYTHONPATH="$PWD/scripts" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false NCCL_NVLS_ENABLE=0 PYTORCH_ALLOC_CONF=expandable_segments:True
unset V5_BPE_DROPOUT
d=data/selector/nepglish
mix="$d/cuts/mix.json"
rev=205dda82907e2ce02a473e3a3b37de62fb839fc1
url=https://huggingface.co/datasets/nepglish-stt/nepglish-custom-stt-dataset/resolve
mkdir -p "$d/raw"
for file in train-00000-of-00002.parquet train-00001-of-00002.parquet; do
  if [[ ! -e "$d/raw/$file" ]]; then
    curl -fsSL --retry 2 -o "$d/raw/$file.tmp" "$url/$rev/data/$file"
    mv "$d/raw/$file.tmp" "$d/raw/$file"
  fi
done
python scripts/prepare_nepglish.py --pilot
python scripts/prepare_nepglish.py
python scripts/check_nepglish.py verify
python scripts/check_nepglish.py overlap
for n in 12 800; do
  python scripts/sampler_coverage.py --mix "$mix" --duration 142 --steps "$n" \
    --seed 73 --workers 5 --out "$d/sampling-$n.json"
done
```

[Preparation](../scripts/prepare_nepglish.py) checks both downloaded files against fixed hashes before reading them. The four-clip pilot also checks tokenization of all 26 English letters. The [input checks](../scripts/check_nepglish.py) verify the resulting audio and labels and measure overlap with the original training pool. Neither step needs the official Nepglish test set.

Run a 12-step probe, check that its export produces text on ten training recordings, then start again from the original weights for 800 steps. Check both workers' actual batches against the sampler replay before exporting each model. The probe does not contribute weights to the longer run.

```bash
for n in 12 800; do
  warm=40
  every=50
  if [[ "$n" = 12 ]]; then warm=2; every=4; fi
  output="exp/selector-nepglish-$n"
  model="models/selector-nepglish-$n.tzf.gz"
  test ! -e "$output"
  test ! -e "$model"
  torchrun --standalone --nproc_per_node=2 scripts/train_nepali.py \
    --init exp/mwer-ref/final.pt --strict-init --tok-dir data/tok_large \
    --mix "$mix" --valid "$d/cuts/valid.jsonl.gz" --exp-dir "$output" \
    --num-workers 5 --quadratic-duration 30 --max-duration 142 --speed-perturb --gain-prob 0.22 \
    --lr-enc 3.5e-5 --lr-head 4e-4 --seed 73 --steps "$n" --warmup "$warm" \
    --valid-every "$n" --save-every "$n" --log-every "$every"
  python - "$d" "$output" "$n" <<'PY'
import json
import math
import sys
from pathlib import Path
from sampler_coverage import verify_consumption

base, dest = map(Path, sys.argv[1:3])
n = int(sys.argv[3])
history = json.loads((dest / "valid_history.json").read_text())
assert [r["step"] for r in history] == [0, n]
assert all(math.isfinite(x) for r in history for x in r.values())
plan = json.loads((base / f"sampling-{n}.json").read_text())
verified = verify_consumption(plan, dest)
with (dest / "exposure.json").open("x") as f:
    json.dump(verified, f, indent=2, allow_nan=False)
PY
  python scripts/export_zapformer.py "$output/checkpoint-$n.pt" data/tok_large "$model" \
    --activation-cuts data/cuts/extend
  if [[ "$n" = 12 ]]; then
    python scripts/evaluate.py --name ng-probe --model "$model" --threads 4 --warmup \
      data/manifests/probe_nepglish.jsonl
    python - <<'PY'
from pathlib import Path
from score import read, aligned

probe = Path("data/manifests/probe_nepglish.jsonl")
rows = aligned(read(probe), Path("data/preds/ng-probe") / probe.name)
assert len(rows) == 10 and any(row["hyp"] for row in rows)
PY
  fi
done
python scripts/check_nepglish.py freeze
```

Keep the original file decoder for both models. Check that the control reproduces your original four-thread FLEURS development predictions on this computer. The final report rebuilds the set of Latin spellings from the actual optimizer batches and checks the frozen model and audio hashes again.

```bash
for name in ng-original ng-updated; do
  model=models/khuskhus-ne.tzf.gz
  if [[ "$name" = ng-updated ]]; then model=models/selector-nepglish-800.tzf.gz; fi
  python scripts/evaluate.py --name "$name" --model "$model" --threads 4 --warmup \
    data/manifests/{dev_nepglish,dev_fleurs}.jsonl
done
for split in dev_nepglish dev_fleurs; do
  python scripts/score.py "data/manifests/$split.jsonl" ng-updated ng-original --out "$d/$split-scores.json"
  python -I -S tests/audit_scores.py "$d/$split-scores.json"
done
python scripts/check_nepglish.py report
```

<details>
<summary>Check the extra errors on read speech</summary>

Run this after the preceding commands. It uses only Python's standard library and the independent scoring code. It reads the saved answers and verifies their hashes and totals.

```bash
python -I -S - <<'PY'
import json
import runpy
import unicodedata
from collections import Counter
from pathlib import Path

audit = runpy.run_path("tests/audit_scores.py")
read, fold, distance = (audit[k] for k in ("records", "fold", "distance"))
report = json.loads(Path("data/selector/nepglish/result.json").read_text())["dev_fleurs"]
before, after = "ng-original", "ng-updated"
refs = read(Path("data/manifests/dev_fleurs.jsonl"), report[before]["manifest_sha256"])
answers = [read(Path("data/preds") / name / "dev_fleurs.jsonl", report[name]["predictions_sha256"])
           for name in (before, after)]
assert all(x.keys() == refs.keys() for x in answers)
counts = {k: Counter() for k in ("reference", "answers_only", "neither")}

def latin(text):
    return any("LATIN" in unicodedata.name(c, "") for c in text)

for key, row in refs.items():
    text = fold(row["text"])
    old, new = (fold(a[key]["hyp"]) for a in answers)
    group = "reference" if latin(text) else "answers_only" if latin(old + new) else "neither"
    words = text.split()
    counts[group].update(clips=1, words=len(words), original=distance(words, old.split()),
                         updated=distance(words, new.split()))
for name, metric in [(before, "original"), (after, "updated")]:
    for field in ("clips", "words", metric):
        key = {"clips": "n", "words": "words", metric: "word_errors"}[field]
        assert sum(row[field] for row in counts.values()) == report[name][key]
print(json.dumps(counts))
PY
```

</details>
