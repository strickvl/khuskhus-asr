# Nepali transcript selector experiment

**On all 726 Nepali FLEURS recordings, the selector saved 54 word errors.** The original GPU system made 2,429 mistakes in 13,385 words. Choosing between the same alternatives with a second acoustic check and two adapted text models brought that down to 2,375. Word error fell from **18.15% to 17.74%**, and character error fell from 5.80% to 5.72%.

Use this selector for **short recordings of people reading aloud**. For a laptop or a live preview, try the [fast CPU decoder](fast.md). For interviews, use the [interview scorer](interviews.md). Neither CPU nor GPU transcription is reliable enough for unattended calls.

[How to run it](#run-the-local-selector) · [Selection record](../results/selector-frozen.json) · [Development comparisons](../results/selector-development.json) · [Test counts and intervals](../results/selector-test.json)

## Where the improvement came from

For each recording, OmniASR hears three slightly different playback speeds and proposes up to eight transcripts per speed. The selector discards unfinished guesses and groups equivalent spellings. It chooses one complete answer from this list. It cannot supply a missing name or invent a number outside the list.

1. Start with the [existing score](accuracy-card.md) from the speech model and our Nepali text model.
2. Ask [IndicConformer](https://huggingface.co/OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-ne-onnx/tree/5b29dcf7cf27dfc6dbd2e5d2f72583cb9001ddb6) how well each alternative fits the sound. Sum the probabilities of all ways its tokens could spell the complete text at different points in the recording. If any candidate cannot be represented, leave that score out for the whole clip. This happened on 114 of the 726 recordings.
3. Compare two text models with copies adapted to the writing style of Nepali read speech. One works on pieces of words, the other on characters. Use the change in each score, so a sentence gets credit for matching that style.
4. Give the original score a fixed weight of 0.5. Add the three other terms with [weights learned from pairs of alternatives](../results/selector-frozen.json) on separate training recordings. Choose the highest score. No reference transcript enters this decision.

Of the 135 recordings where normalized text changed, 71 improved, 35 got worse and 29 had the same error count. The improved clips had 102 fewer errors in total. The ones that got worse had 48 more. Resampling the **343 prompts** together with all their readings gave a 95% interval of **0.15 to 0.67 percentage points fewer errors** than the original GPU system.

The [FLEURS data](results.md) labels all 726 test clips and all 305 development clips as male. Speaker IDs are unavailable. The interval measures uncertainty across prompts. It does not cover new speakers, retraining or the effect of trying many development variants.

## How close is this to the best published result?

[LTDI](ltdi.md) takes 334 recordings from the same test, removes glosses, uses different text rules and caps errors per clip. On those 5,871 reference words the original GPU system made 1,019 errors (17.36%). The selector made **991 (16.88%)**. The reduction of 0.48 points has a 95% paired interval of 0.09 to 0.85 points.

[ElevenLabs Scribe v3 reported 16.44%](https://github.com/sandyfritchie/ltdi-eval/blob/ca96f0c835c61dd04a67e273108ac48b8217d1d9/results/asr_elevenlabs_cap60min_clipcap_nogloss_scores.json#L1539-L1561). That is 0.44 percentage points lower and implies 965 errors. It would take **27 more net corrections** to beat that point estimate. We have no paired transcripts from Scribe, so we cannot tell whether the difference is meaningful. LTDI overlaps the primary evaluation and gives no independent replication.

### Do different scoring rules change the conclusion?

We took the same transcripts and used the [two benchmark protocols](protocol.md#code-switching-stress-test) without changing the model or decoding again. The selector improved on the original GPU result under all three read-speech protocols. Both shorter tests reuse recordings from the full test.

| Recognizer | FLEURS, 726 clips | LTDI, 334 clips | NepASR-Bench v0, 250 readings | NepASR-Bench v0, 300 lectures |
|---|---:|---:|---:|---:|
| Compact file | 23.80% | 24.89% | 24.50% | 52.00% |
| Compact with read-speech scorer | 20.85% | 21.85% | 21.31% | 52.41% |
| Compact with interview scorer | 22.61% | 23.20% | 23.18% | 52.11% |
| Original GPU release | 18.15% | 17.36% | 18.75% | 62.30% |
| GPU selector | 17.74% | 16.88% | 18.01% | 60.66% |

The lectures are separate recordings with [silver labels](results.md#mixed-nepali-and-english). Only 60 of their 2,365 Latin-script words matched with the GPU selector, up from 57. No compact mode matched any. The last column uses the benchmark's text rules, which differ slightly from our main scoring rules.

The [protocol report](../results/protocol-checks.json) records the prediction hashes. To repeat the check in the training environment with the benchmark files and saved predictions, run `python scripts/check_protocols.py --out data/protocol-checks.json`. This [check](../scripts/check_protocols.py) verifies the original scores, overlaps and all four published benchmark controls before reporting the new rows.

### What if people want English spellings?

We also [compared the same recordings with seven external recognizers](reference-styles.md). On AI Lab's 586 FLEURS clips, the GPU selector had the fewest word errors among the twelve systems we checked with the project's usual references. With AI Lab's alternative references, which use Latin script for many English words and names, two adapted SraVaani models scored better. All twelve sets of predictions stayed the same.

## Other kinds of speech

| Test set | Clips | Original GPU WER | Selector WER | Fewer word errors |
|---|---:|---:|---:|---:|
| FLEURS, primary read-speech comparison | 726 | 18.15% | 17.74% | 54 |
| PVSpeech | 50 | 12.77% | 12.50% | 1 |
| OpenSLR 43 | 2,064 | 22.30% | 21.06% | 220 |
| OpenSLR 54 | 1,105 | 30.81% | 26.50% | 142 |
| IndicVoices | 4,560 | 59.49% | 55.48% | 2,481 |
| NepTel v0.2 | 78 | 99.96% | 85.65% | 379 |
| NepASR-Bench, mixed-language lectures | 300 | 62.23% | 60.62% | 131 |

The six additional comparisons are descriptive. Some cover only two to four independent groups. See the [dataset and overlap notes](results.md#results-across-seven-test-sets). The largest drop in percentage points came on calls, where the model was particularly prone to repeating itself. On 14 of the 78 calls it still repeated the same four words at least five times, down from 27. The compact file model scored 43.11% on those calls and 18.35% on IndicVoices. The [interview scorer](interviews.md) reached 42.39% and 17.47% respectively.

The 4,560 IndicVoices clips come from just **19 speakers in India**. The standard report groups clips by their 863 source recordings. We also [kept speakers together across recordings](../results/selector-speakers.json). Two people in the same conversation and everyone else linked through them count as one group. That leaves only seven groups. All seven improved, but one accounts for 1,053 of the 2,481 saved errors. With these groups the paired 95% interval runs from 3.27 to 4.64 percentage points fewer errors. This sample tells us little about the range of speakers in Nepal.

## Run the local selector

Use Linux x86-64, Python 3.12, uv and a CUDA 12.8 compatible NVIDIA driver. We tested on RTX 4090s. Allow room for the 31 GB OmniASR download, dependencies and the model in system memory.

**From GitHub**, use Git and curl to get the code and seven KhusKhus files for the selector.

```bash
git clone https://github.com/strickvl/khuskhus-asr.git
cd khuskhus-asr
uv run --no-project --python 3.12 scripts/download.py khuskhus-selector
```

**From Hugging Face**, the [combined package](https://huggingface.co/strickvl/khuskhus-asr) already includes the code and all seven files. If you have the `hf` CLI, you can start here instead of cloning.

```bash
hf download strickvl/khuskhus-asr --local-dir khuskhus-asr
cd khuskhus-asr
```

The seven files total 92.53 MiB. The `khuskhus-selector` download includes the five [original GPU files](accuracy-card.md) under `models/khuskhus-accuracy/` and the two adapted checkpoints, `data/selector/style-bpe.pt` and `data/selector/style-char.pt`. The older `khuskhus-gpu` download contains only the original five files. The runner verifies the files against their SHA-256 digests.

**For either download**, stay in the package root. Install the dependencies and download the two external speech models. Leave IndicConformer in the Hugging Face cache. If you already have the exact OmniASR files elsewhere, skip the OmniASR download and checksum commands and add `--base /path/to/omni-hf` to the transcription command. Both runners verify the base files.

```bash
uv venv --python 3.12 .venv-selector
uv pip install --python .venv-selector/bin/python --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements/selector.txt
uv pip check --python .venv-selector/bin/python
.venv-selector/bin/hf download hf-audio/omniasr-llm-7b-v2 \
  --revision fb443900ac5b6eb2596459d3499657eb28690801 --local-dir data/raw/omni-hf
sha256sum -c configs/omni.sha256
.venv-selector/bin/hf download OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-ne-onnx \
  model.int8.onnx vocab.txt config.json README.md --revision 5b29dcf7cf27dfc6dbd2e5d2f72583cb9001ddb6
```

After both downloads, set the environment variables below in each new shell before starting either the regular or lower-memory command. This puts the Hugging Face libraries into offline mode before Python imports them.

For the regular command, use a free 24 GiB NVIDIA GPU. Give it complete short utterances of at most 40 seconds. The input check rejects clips under 25 milliseconds. A fragment close to that minimum can still leave too little audio for one of the playback speeds. The system reads one file at a time, encodes a group of recordings, moves the audio encoder to system memory and searches for words. It overlaps the next GPU search with scoring on the CPU.

```bash
export HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv-selector/bin/python scripts/transcribe_selector.py --json recording.wav
```

Each JSON line contains the text, candidate count and whether the acoustic check contributed. When the same four words occur at least five times, `repeated_phrase` is true. In plain text mode the warning goes to standard error. Check the recording when you see this warning. The decoder keeps the full text either way.

Use `--shared-prefix` to reduce memory during search at the cost of speed. This still loads the full model onto the GPU at startup. If loading fails for lack of GPU memory, use [the lower-memory command](#how-much-gpu-memory-and-time-does-it-need) instead. A recording for which every guess is truncated stops the command. The evaluation counts a missing answer as an empty transcript.

Check the exit status before accepting an output file. If a batch fails, the last few completed transcripts may still be waiting to print. Fix the reported problem and rerun the batch. The number of lines already printed cannot identify the failed recording.

## How much GPU memory and time does it need?

**On two RTX 4090s the selector with CUDA graphs transcribed 137 minutes of speech in 16 minutes 50 seconds.** The lower-memory version took 18 minutes 7 seconds and used less than half the GPU memory in our samples. Both reproduced the exact text of all 726 test transcripts, including punctuation. These times are for a batch. For the first answer alone, we waited 54 seconds and 36 seconds respectively. Use the [compact live decoder](fast.md#see-words-as-you-speak) for immediate feedback.

For a batch on a machine with enough free GPU memory, use `--cuda-graphs`. It replays the character model's operations for each prefix length up to 128. Longer histories follow the original path. Capturing graphs takes time up front. It makes most sense when processing many recordings in one command. With two free GPUs, add `--gpus 2` to alternate recordings between them. Each GPU loads its own model. Output stays in input order.

Keep the [offline settings](#run-the-local-selector) from the setup above for all of these commands.

```bash
.venv-selector/bin/python scripts/transcribe_selector.py --group-size 32 --cuda-graphs --json clips/*.wav
.venv-selector/bin/python scripts/transcribe_selector.py --group-size 32 --cuda-graphs --gpus 2 --json clips/*.wav
```

If GPU memory is tight, try the [lower-memory runner](../scripts/transcribe_low_memory.py). It keeps the audio encoder in system memory, transfers one layer at a time for a group of recordings and grows the text cache only when it needs space. Both versions use the same bfloat16 speech weights. Each GPU worker needs its own copy of the model in system memory during setup. In this mode, the command loads a group of recordings into RAM before checking their lengths. Split long recordings first. A smaller `--group-size` reduces how much audio is held at once. `--stats` prints peak PyTorch GPU allocations in bytes on standard error.

```bash
.venv-selector/bin/python scripts/transcribe_low_memory.py --stats --json recording.wav
```

The PyTorch allocation limit defaults to 10.5 GiB per device. Other GPU memory, including the CUDA context, is extra. On the two-GPU test run, the highest PyTorch allocation was 7.77 GiB. PyTorch reserved up to 10.36 GiB. The highest sample for a complete GPU process was 10.82 GiB. We ran on 24 GiB cards and have not tested a 12 GiB card. The peak sum of resident system memory across processes was 68.74 GiB in this run and 87.04 GiB with two regular workers. Shared pages may count more than once. One lower-memory worker reached 30.60 GiB on the development run.

### Full-command measurements

The [timing report](../results/selector-speed.json) covers the time from launching Python until the process exits, including model loading, decoding and transcript selection. The machine had a Ryzen 9 7950X, 128 GiB of RAM and two 24 GiB RTX 4090s. Each GPU worker used four CPU threads. Each row is a single complete run with the model files already on disk.

| Recordings | Search | GPUs | Time | Speed | Peak GPU memory¹ |
|---|---|---:|---:|---:|---:|
| 305 dev | Original cache | 1 | 14m 06s | 3.86× | 20.04 GiB |
| 305 dev | Fast cache | 1 | 11m 33s | 4.71× | 23.45 GiB |
| 305 dev | Fast cache + graphs | 1 | 10m 26s | 5.22× | 23.32 GiB |
| 305 dev | Fast cache + graphs | 2 | 5m 47s | 9.41× | 23.38 GiB |
| 305 dev | Lower memory | 1 | 13m 30s | 4.03× | 9.46 GiB |
| 726 test | Fast cache + graphs | 2 | 16m 50s | 8.15× | 23.50 GiB |
| 726 test | Lower memory | 2 | 18m 07s | 7.56× | 10.82 GiB |

¹ Highest sample for one worker on one GPU. Speed is seconds of recorded audio processed per second of elapsed time.

The development recordings contain 54 minutes of audio. The test recordings contain 2 hours and 17 minutes. We used 32 recordings per group for the regular command and 16 for the lower-memory command. We sampled GPU memory once per second per process. Short peaks can be missed. The report also includes two earlier runs during other CPU experiments. All timed commands started from audio and matched every reference prediction for the corresponding split. In a separate check, we reused saved speech candidates and reran the acoustic and text scoring across **9,188 recordings** from development and all seven test sets. The selector chose the same strings in the same order. Of these eight sets, we regenerated the entire search from audio only on the two FLEURS sets.

The [default beam cache](../scripts/fast_beam_cache.py) trades GPU memory for fewer copies. Each partial answer keeps its own copy of the audio prefix. On one GPU this reduced end-to-end time by **18%** relative to `--shared-prefix`. The peak sample rose from 20.04 to 23.45 GiB. Adding character graph replay reduced elapsed time by a further 9.8% in this batch.

We timed the search separately on 12 development clips in two alternating rounds. All 576 alternatives matched the original search, including scores. The cache cut search time from 65.55 to 51.68 seconds. On six clips with the new cache, [CUDA graph replay](../scripts/fast_prior.py) cut search time from 30.84 to 26.03 seconds. All 288 alternatives matched. These small trials exclude audio encoding and final selection.

**The measured target is Linux x86-64 with CUDA.** In a [scoring-only replay on an M5 Pro](../results/selector-portability.json), we used all 305 saved Linux development lists and skipped GPU search. Rebuilding the probabilities from the per-speed scores preserved every candidate and its order. Four lists differed by at most 2.22 × 10⁻¹⁶ in score. Recomputing IndicConformer's acoustic scores on the Mac changed three choices, giving 901 word errors instead of 898. Substituting just the saved Linux CTC scores restored all 305 Linux transcripts.

### Repeat the timing

Run the remaining research commands from a GitHub checkout with the [original inputs and verified predictions](selector-replay.md). The [timing script](../scripts/benchmark_selector.py) checks the source audio, runs the CLI in a new process and compares every transcript in order, including punctuation. Run the nine-file pilot first. Keep other GPU workloads off these devices. Create a fresh output directory for each comparison. The JSON reports include the sampled process memory. To check the exact PyTorch peaks, read the final JSON line per GPU in the lower-memory logs. It records `peak_allocated` and `peak_reserved` in bytes.

```bash
py=.venv-selector/bin/python
bench=scripts/benchmark_selector.py
d=data/benchmarks/gpu-run
mkdir -p "$d"
"$py" "$bench" --pilot --low-memory --group-size 16 --out "$d/pilot.json"
"$py" "$bench" --shared-prefix --out "$d/shared.json"
"$py" "$bench" --out "$d/resident.json"
"$py" "$bench" --cuda-graphs --out "$d/graphs.json"
"$py" "$bench" --cuda-graphs --gpus 2 --out "$d/dual.json"
"$py" "$bench" --low-memory --group-size 16 --out "$d/memory.json" 2> "$d/memory.log"
"$py" "$bench" --split test_fleurs --gpus 2 --cuda-graphs --out "$d/dual-test.json"
"$py" "$bench" --split test_fleurs --gpus 2 --low-memory --group-size 16 --out "$d/memory-test.json" 2> "$d/memory-test.log"
```

### Optional graph replay with the lower-memory command

This is an experimental option for batches. It narrowly cleared our target of 1.08 times the original throughput, reaching 1.082 times in one comparison. For a single short recording the extra setup may cost more than it saves.

On the same 305 development recordings, [one extra run](../results/selector-memory-graphs.json) reduced elapsed time from **13m 30s to 12m 29s** on a single RTX 4090. The highest sample for the GPU process was 9.84 GiB. We kept the 10.5 GiB allocator limit and captured at most 96 character prefix lengths. All 144 candidates and scores in a six-clip check matched, followed by every final transcript in the nine-file pilot and the development run. We have no test-set or two-GPU timing for this combination.

The [optional change](../patches/low-memory-graphs.patch) applies to a copy. Run once from the root of the GitHub checkout in Bash using the same offline environment as above. The original command stays available.

```bash
set -eu
mkdir -p logs
test ! -e logs/selector_low_replay.py
patch -o logs/selector_low_replay.py scripts/transcribe_low_memory.py < patches/low-memory-graphs.patch
echo '6a7656ec8bcd0d57c98b14a81d5bc05bc7e5be310990bd060ea5abed7b8a9662  logs/selector_low_replay.py' | sha256sum -c -
PYTHONSAFEPATH=1 PYTHONPATH="$PWD/scripts" .venv-selector/bin/python logs/selector_low_replay.py --stats --json clips/*.wav
```

<details>
<summary>Repeat the optional comparison</summary>

Prepare the original recordings and locked development predictions as in [the timing instructions](#repeat-the-timing). First run the usual lower-memory command on the same host. The extra timing harness records the source hashes for both the original and the experimental commands and checks for changes during the run.

```bash
set -eu
test ! -e logs/selector-low-graphs-bench.py
patch -o logs/selector-low-graphs-bench.py scripts/benchmark_selector.py < patches/measure-low-memory-graphs.patch
echo 'b6ffe115514b33a4452fe0f97f78e7b4de106709ec01f481cef4898766aea4bf  logs/selector-low-graphs-bench.py' | sha256sum -c -
for mode in pilot full; do
  args=()
  if [[ "$mode" = pilot ]]; then args=(--pilot); fi
  PYTHONSAFEPATH=1 PYTHONPATH="$PWD/scripts" .venv-selector/bin/python logs/selector-low-graphs-bench.py --low-memory --group-size 16 "${args[@]}" --out "data/benchmarks/gpu-run/replay-$mode.json"
done
```

</details>

## Why we kept the two recognizers separate

The selector cannot fix a recording when every candidate is wrong. In a separate [development experiment](../results/selector-fallback.json), we tried switching to the compact recognizer when the GPU output was empty, repeated a four-word sequence at least five times or disagreed more strongly with a third transcript. For that check, we used IndicConformer's own greedy output. We normalized all three strings and removed spaces before measuring character edits. We never switched to an empty or repetitive compact transcript.

We chose the switching rule on 544 training clips. The compact transcript had to be at least two edits closer to the third transcript. We also tried requiring an advantage of 2%, 5%, 10%, 15%, 25% or 40% of the longest string. None beat the two-edit rule alone. We fixed it before checking either development set.

| Development recordings | GPU selector | Automatic switch | Compact file |
|---|---:|---:|---:|
| FLEURS, 305 readings | **17.22%** | 18.52% | 23.64% |
| IndicVoices, 512 clips | 44.84% | 17.18% | **15.65%** |

The IndicVoices sample contained 322 monologues, 134 conversations and 56 readings from 21 people. The switch saved 2,197 errors against the GPU model but still made 121 more than compact file mode. On FLEURS it **added 68 errors**, well above our limit of 0.20 percentage points. The command warns about repetition and leaves the choice of recognizer to you. We did not apply this rule to the test sets.

## Development evidence

Training on 320 recordings made the initial selector worse on development speech. We tried another 64 recordings with simulated room acoustics, other text models, a spacing model, teacher-forced speech scores and boosted trees. The larger tree experiment saved 27, 9, 15, 26 and 8 word errors across its five training validation folds, **85 in total**. On the separate development recordings it **added 18**. Only one of the final 36 comparisons passed the rule below. The [development report](../results/selector-development.json) records the development scores and the hash of each earlier experiment, including `trees-all`.

The selected model learned three weights from **160 unperturbed recordings** with longer utterances, drawn from Parliament (64), OpenSLR 54 (32) and IndicVoices (32 read and 32 spontaneous). Separately, we adapted the text model copies on 1,120 unused FLEURS training prompts and roughly as many tokens from the original text corpus. We measured loss on another 124 prompts. For both models it was lowest after two passes over the training data.

On the 305 development recordings the original GPU system made 912 errors, the selected model 898, and a hypothetical perfect choice among the same alternatives would make 691. The net savings by prompt group were −2, 3, 0, 6 and 7. The selector added four character errors. The 95% paired interval for its change in word error was −0.74 to +0.16 points. We used this set for selection, so the 14 fewer errors alone were weak evidence of a benefit.

### Replaying the decisions

The [reproduction notes](selector-replay.md) describe training and verification. We froze the rule before applying it to any test candidates. The original, already published test scores were known. The rerun checks every candidate list and the reference-free development choices against the saved fingerprints.

The first FLEURS comparison stopped because two tied spellings differed from the raw release output. One used a different digit script and the other a hyphen instead of a space. We reran the original full scorer and reproduced its file byte for byte. A [separate replay check](../scripts/selector_replay.py) requires both spellings to be complete alternatives with exactly the same speech score, scoring normalization and text-model input. The original fitting script, coefficients, chosen candidates and scoring rules stayed fixed.

## Plan before model fitting

1. Generate alternatives only for training clips from the previously audited 24,635-recording pool. Recheck recording IDs, audio fingerprints and normalized prompts against all nine reserved sets before augmentation. Use at most one original recording of each prompt in the initial pilot. Group any later variants of the same recording together.
2. Try 320 clips first. These include 96 original and 96 lightly perturbed FLEURS recordings from different prompts, 64 IndicVoices readings and 64 OpenSLR 54 recordings. Compare how often the lists contain a better transcript before scaling up. The original model may already know some FLEURS training material.
3. Fit on training data only. Compare the released rule with a regularized pairwise selector. Consider agreement across speeds, script and length differences, evidence from text models, and additional acoustic scores for the same candidates. Drop truncated candidates and count equivalent normalized choices only once. Predict from one recording at a time without its reference.
4. Require the released selection to reproduce all 305 FLEURS development predictions, with 912 errors in 5,216 words. Use the same five deterministic prompt groups as the original calibration to check consistency. This development set has already informed the original decoding settings. Treat comparisons here as exploratory.
5. Advance at most one model to the previously scored test sets. The working threshold is 11 net errors saved on development speech (0.21 percentage points), with fewer errors in at least three of the five groups. Prefer fewer word errors, then fewer character errors and a simpler decoder. This threshold is a practical decision rule. Report uncertainty separately.
6. If a candidate advances, freeze it before scoring any test alternatives. Score all 726 FLEURS test clips, count failures as empty, and compare with the released GPU system using 10,000 paired resamples of the 343 prompts. Report LTDI on the overlapping 334 clips separately, with the original script and error cap. No test-based selection or second attempt.

FLEURS lacks reliable speaker IDs. These checks can establish separation of prompts and exact recordings, not speakers or the OmniASR pretraining corpus. The published test set is already known, so a fresh evaluation will still be needed to establish an independent lead.
