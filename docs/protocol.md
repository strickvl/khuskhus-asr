# Evaluation plan

The first question is whether a small local recognizer improves over the similarly sized [historical TinyASR-ne](baselines.md#historical-checkpoint) on Nepali. The harder question is how it compares with larger available recognizers when all systems transcribe the same files. We will report results by domain. A lead on one corpus does not establish a universal ranking.

## Selection

Use the Google FLEURS ne_np train split for training and development split for selection. Pick checkpoints and decoding settings on development data only. Keep the 726 original test clips, including both longer than 30 seconds, for final evaluation. Do not select a model or tune any scoring rule on test results. Never use NepTel for training. If the starting checkpoint was trained on SLR54 or IndicVoices, its unknown original speaker list precludes claiming a new random split of either corpus as an independent test.

Choose the compact model on the exported 4-bit recognizer's standalone file WER at beam four. Inspect CER, size and transfer history when candidates are close. Use the same acoustic file in live and rescored modes. This prevents a different checkpoint from winning each column. The larger GPU system is a separate experiment.

For text scoring, choose the scale and token bonus with the lowest total word errors on development audio, breaking ties by character errors and then by grid order. Estimate sensitivity to the calibration sample by repeating the search in five folds, grouping repeated readings of a prompt together. Check the held-out fold errors alongside the fitted WER. When the evidence does not favor a more expensive decoder, prefer the smaller model and faster search. The folds measure sensitivity to two fitted parameters. They do not correct for choosing the architecture on the same development set.

## Scoring

The primary result is corpus word error rate (WER) over all FLEURS test clips. Divide total word substitutions, insertions and deletions by total reference words. Lower is better. Do the same for character error rate (CER) on Unicode code points including word spaces. Use the official transcription field and one identical normalization function for references and predictions. Apply Unicode case folding and NFC, fold Nepali digits to ASCII, remove format controls, replace punctuation and symbols with spaces and collapse whitespace. Retain all letters, vowel signs, viramas, numbers, Latin text and empty predictions. Save counts and strict scores too. Reject mismatched or duplicate prediction IDs. For paired uncertainty on FLEURS, resample prompt IDs with replacement, keeping every recording of the same sentence together. Use 10,000 draws and report percentile intervals. This does not account for speaker dependence or training variability.

## Inference

Benchmark complete-file recognition and replay through the live session API separately. The former uses full context. The latter consumes one model chunk at a time, produces tentative outputs and redecodes at pauses and on finish. Report the final transcript for each mode and measure live preview activity independently. A chunk interval does not measure time to first word. Compare CPU speeds on the same host, build, beam and thread count with one recording at a time. Measure audio seconds divided by elapsed decoding time. Report the file-loading and process overhead separately where available. Keep comparison model outputs, timing logs and any source audio private.

## Diagnostics before final scoring

The test transcriptions contain numbers and mixed scripts. Alongside the full score, report the 193 recordings whose reference contains a decimal digit or a Latin letter, and the remaining 533. These groups partition all 726 clips. Use the same error counts and text rules for both. On IndicVoices use the supplied read, extempore and conversation categories. These are descriptive results only.

Before running final inference, record the selected model files, decoder code, scoring code, development predictions and evaluation manifests by SHA-256. Use `scripts/final.py` to check the recorded hashes before and after each run. Keep the final prediction IDs and transcripts private. Release only aggregate scores and checksums for review.

## Comparisons fixed before test decoding

- Compare the compressed acoustic model with the unmodified TinyASR-ne release at beam four. Repeat the comparison through the streaming interface with the same beam. Keep the Bengali initialization as a separate control if a different checkpoint wins.
- For the offline comparison, give both models the same beam and list sizes, neural language model, text tokenizer, and trigram training text with the same fusion weights. Each acoustic vocabulary needs its own trigram table. Calibrate each final combination on development audio with the same grid. Score the actual CPU implementation. Also evaluate the selected settings on IndicVoices development speech as a separate diagnostic.
- Report the GPU recognizer with greedy decoding, with the selected search budget, and after text rescoring. If an adapter or character model is used, include the unmodified beam search at the same width and speeds. The reranker considers only completed transcripts. During calibration and normal use it stops if every alternative is truncated.
- Before freezing the model we observed two token-limit hits in the unmodified greedy recognizer on IndicVoices. Keep greedy and first-pass predictions as emitted. In the scored second pass, count a failure to produce any complete transcript as an empty hypothesis, charging every reference word as a deletion. Record the number of truncated top results and all-truncated lists. Verify the raw lists, first choices and final outputs when generating the report. Never omit an utterance, silently score an incomplete second pass or retry it with different settings.
- Report both the 334-recording [LTDI comparison](ltdi.md) and its digit-free subset. The compact model learns Devanagari digits. LTDI distinguishes them from ASCII digits, while the primary protocol folds them.

Hash the underlying audio in manifest order as well as the manifest itself. Check it before and after final inference and save the prediction digests under `results/verification`. Report the small-speaker and telephone sets descriptively. A prompt-level interval on FLEURS says nothing about uncertainty across telephone callers or regions.

## Frozen runs and reports

Complete development selection before creating the final filenames. The selection record binds the chosen files, development outputs, manifest inventory, audio digests, code and local binary hashes. Each machine builds its own CPU executables. Reproduce the complete selection and decode sequence on one machine. Rebuilding the executable between those steps invalidates that run.

Run from the repository root in the active training environment after preparing the [compact development runs](training.md#matching-development-runs-for-the-compact-models), the [selected GPU system](training.md#selected-gpu-system) and the [reference runs](baselines.md). Use a new results directory when repeating the experiment. Keep the reference outputs together with their original hashes. The selection step creates the final model files and writes a new record.

```sh
python scripts/freeze.py \
  --model models/mwer-ref-act.tzf.gz \
  --plain mwer-ref-act \
  --streamed mwer-ref-act-stream \
  --bundle models/refact-tfsa \
  --rescored refact-tfsa-ort \
  --compact-fit exp/tf-small-full-adapt/ref-act-f15-32.json ref-act-f15-32-tf-small-full-adapt \
  --control-bundle models/parent-tfsa \
  --control-rescored parent-tfsa-ort \
  --control-fit exp/tf-small-full-adapt/parent-ft-f15-32.json parent-ft-f15-32-tf-small-full-adapt \
  --bengali-model models/bn-large.tzf.gz \
  --bengali-plain bn-large \
  --accuracy omni-native40-3x8-tf-small-full \
  --settings exp/tf-small-full/omni-native40-3x8.json \
  --tokenizer data/lmfull/bpe4k/bpe.model \
  --char-dir exp/tf-char

sets=(test_fleurs test_slr43 test_slr54 test_iv test_neptel test_pvspeech test_nepbench)
for mode in file parent-file rescore parent-rescore; do
  python scripts/final.py "$mode" dev_iv "${sets[@]}"
done
for mode in stream parent-stream; do
  python scripts/final.py "$mode" test_fleurs
done
if test -f models/control-bn.tzf.gz; then
  python scripts/final.py bengali test_fleurs
fi
if test -d models/khuskhus-accuracy; then
  python scripts/final.py accuracy "${sets[@]}"
  if test -d models/khuskhus-accuracy/adapter || test -d models/khuskhus-accuracy/char; then
    python scripts/final.py accuracy-control "${sets[@]}"
  fi
fi
python scripts/report.py dev_iv "${sets[@]}"
python -I -S tests/audit_scores.py results/test_fleurs.json
```

The selection records the digest of each precomputed reference system's predictions on each evaluation set. The report checks all of them and also compares the primary set with the earlier baseline report. It verifies that the rerun of the parent file decoder returned the same transcripts and counts any changes in the live rerun. It also checks that the two FLEURS scoring protocols used byte-identical predictions. A paired difference means the first system's WER minus the second system's WER, in percentage points. Negative values favor the first system. The intervals are descriptive. They do not correct for multiple comparisons.

The last command checks the primary report against the private output files. It uses only Python's standard library. It checks hashes and IDs, applies an independent implementation of the text rules and computes word and character edit distances with a separate dynamic program. It checks all four edit counts and denominators before comparing the raw and normalized rates. It does not independently verify the reference labels, sampling intervals or the secondary protocols. Pass additional report paths to check the other domains.

When comparing independent searches at three speeds, the first-pass score uses their mean probability for each complete normalized transcript. It retains all three sets of raw hypotheses. A speed with no completed candidate is counted and contributes no vote. If all three fail, the ordinary all-truncated rule applies. The matched control uses the same speeds, pooling method and beam count per speed. Verification reconstructs the vote from the original scores and checks the search configuration against the selection.

For the additional test domains, compare the two compact models with and without matched text scoring. Include Shrota Swara, Indic Canary INT8, NGO v3 and greedy OmniASR on every test set. Also report the selected GPU system on all seven test sets. The IndicVoices development set is a diagnostic after selection, never an input to calibration.

## Code-switching stress test

We added the [NepASR-Bench v0 code-switch track](https://huggingface.co/datasets/DontHash/nepasr-bench/tree/8635d9838dc23be9da25c30c7cd0d6cf3785f9dd) after preprocessing and before model selection. It contains 300 clips from three channels in the [validation split of Nepali-CS-ASR](https://huggingface.co/datasets/saileshbro/nepali-cs-asr/tree/079f83b086ee77312890be553de3c88a7670044b). Despite the track name `cs_conv`, the sources are technical lectures. The benchmark marks all 300 references as silver labels. Treat errors as disagreements with those transcripts. They may reflect label errors or legitimate transliterations. Both sources list CC BY-NC 4.0. Use them only for this separate research evaluation. No part of either dataset enters training or the model package.

Prepare the optional ninth manifest in the training environment before freezing the model. The extra audit compares exact PCM16 digests and complete normalized prompts against all four speech training pools. It also checks for complete lines identical to the benchmark prompts in the cleaned text corpus. The [audit](../results/nepbench-audit.json) found zero matches. The web text filter had already run, so the stronger shared-span exclusion for the original eight manifests does not apply to this later set.

```sh
python scripts/download.py --workers 2 nepbench nepbench-fleurs
python scripts/nepbench.py prepare
python scripts/nepbench.py audit
```

The preparation joins records by video ID and start and end time and checks each transcript against its source. We verified all four complete published prediction sets against the [source leaderboard](https://huggingface.co/datasets/DontHash/nepasr-bench/blob/8635d9838dc23be9da25c30c7cd0d6cf3785f9dd/results/leaderboard.json), including the intervals, before scoring our own systems. The [verified scores](../results/nepbench-controls.json) exclude the 26-clip partial run. Run the five comparison models on the additional manifest as on other supplementary test sets.

The `nepbench_v0` fields and published results use fractions. The project scores use percentages. The benchmark keeps English in Latin script distinct from its Devanagari transcription. Its recall counts how many of the 2,365 Latin tokens match in the same clip, counting repetitions and ignoring order. The intervals follow the benchmark's 2,000 clip-level draws with seed 13. They cannot establish uncertainty across speakers or channels.

The [FLEURS track](https://huggingface.co/datasets/DontHash/nepasr-bench/blob/8635d9838dc23be9da25c30c7cd0d6cf3785f9dd/sets/fleurs_ne.jsonl) is a subset of the primary test. It adds no new audio. Its row numbers refer to the [Google Parquet file](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/parquet-data/ne_np), which has a different order from the original TSV. Some recordings share both the same text and duration. We matched all 250 by filename and verified the prompt, sample duration and exact audio bytes. One transcription had a trailing space. The others matched exactly. The report takes these 250 predictions from each complete 726-clip decode without running the recognizer again.

Read `nepbench_v0_fleurs` in the primary report as fractions under the benchmark's scoring rules. The four complete published prediction sets reproduced their scores and intervals. NepTrans v4 and v4.1 supply identical files on this track. They count as one distinct result. The benchmark has no complete Gemini Transcribe run on either track.
