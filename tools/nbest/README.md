# Optional file-mode beam search

This optional tool returns the highest-scoring distinct transcripts from TinyASR's token-and-duration transducer (TDT) beam search. It reads a model once and processes one local audio file per input line. Use its output to test a separate language model on development data. The live decoder and the regular `tinyasr-eval` build use the unmodified upstream source.

## Build

Start at the KhusKhus repository root with Rust 2024 edition support. Use a separate source tree under `tools/nbest/tinyasr`. The patch targets [dkaraush/tinyasr at c2e03f2](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84).

Run `bash scripts/setup.sh nbest` for a complete installation. The manual steps below show what is compiled. If the regular, pinned runtime is already present, copy just its source files and apply the three patches in order.

```sh
mkdir tools/nbest/tinyasr
src=third_party/tinyasr
cp -R "$src/src" "$src/Cargo.toml" "$src/README.md" "$src/LICENSE" tools/nbest/tinyasr/
git apply --check --directory=tools/nbest/tinyasr patches/nbest.patch
git apply --directory=tools/nbest/tinyasr patches/nbest.patch
git apply --directory=tools/nbest/tinyasr patches/fusion.patch
git apply --directory=tools/nbest/tinyasr patches/tdt.patch
```

Alternatively, fetch a separate sparse checkout at the pinned revision and patch it directly.

```sh
runtime=tools/nbest/tinyasr
git clone --filter=blob:none --no-checkout https://github.com/dkaraush/tinyasr.git "$runtime"
git -C "$runtime" sparse-checkout set --no-cone '/src/' '/Cargo.toml' '/README.md' '/LICENSE'
git -C "$runtime" checkout --detach c2e03f26442ab2e4b9e14c3919a85eede2f86d84
git -C "$runtime" apply --check ../../../patches/nbest.patch
git -C "$runtime" apply ../../../patches/nbest.patch
git -C "$runtime" apply ../../../patches/fusion.patch
git -C "$runtime" apply ../../../patches/tdt.patch
```

Build and run the local tests. Use the same CPU build flags as the regular evaluator when comparing their outputs.

```sh
cargo test --locked --manifest-path tools/nbest/Cargo.toml
cargo build --locked --release --manifest-path tools/nbest/Cargo.toml
```

## Checking decoder equivalence

The third patch makes long beams cheaper. All continuations of a path share its token prefix and neural decoder state. A frame index maps complete token ID sequences to positions in an insertion-ordered vector. Equal sequences still combine their probabilities in the original order. Only paths that survive pruning need an independent decoder state. The original tie breaks and the scalar transition at the zero-duration limit are preserved.

To compare builds, run the same `scripts/nbest.py` command with the first two patches, then repeat using all three and a new output name. Keep the CPU flags and inference settings fixed. Run `python scripts/verify_beams.py data/nbest/before/dev_fleurs.jsonl data/nbest/after/dev_fleurs.jsonl`. This compares every ordered candidate and score after text deduplication. The only ignored field is elapsed time. The ordinary and live decoders do not use these patches.

## Decode

Arguments are the uncompressed model path, Silero VAD path, language, search beam, maximum returned hypotheses per clip (K) and CPU threads. Beam must be at least 2. K can exceed the beam because paths with different durations can reach the end from different frames. Larger K cannot recover paths that the beam has already discarded.

```sh
tools/nbest/target/release/nbest model.tzf upstream/tinyasr/models/silero_vad.onnx ne 8 16 4 --check-top1 \
  < data/manifests/dev_fleurs.jsonl > data/dev_nbest.jsonl
```

Each UTF-8 input line must contain a JSON object such as `{"id":"clip01","audio":"data/audio/clip01.flac"}`. Use a 16 kHz mono WAV or FLAC file. Relative paths resolve from the working directory. Additional fields, including reference text, are ignored. Each output line contains the same `id`, the unrescored `hyp`, an ordered `nbest` array of `{"text": ..., "score": ...}` objects, a `pieces` count, `audio_s` and `elapsed_s`. Silence without a decoded piece returns the empty transcript and a score of zero. Reject rows with an `error` field before scoring. A bad request does not stop later requests.

Use `--check-top1` for a small smoke run. It separately calls the ordinary file decoder with the same beam and rejects any mismatch. `elapsed_s` includes the TDT search and candidate combination. It excludes model and audio loading, JSON formatting and the extra parity check.

## Interpret the scores

- Higher is better. The decoder adds natural-log token and duration probabilities, including blanks. It combines matching token sequences with log-add during search. The scores include the transducer's prediction network and represent the surviving paths. They are unsuitable as standalone acoustic likelihoods or calibrated confidence estimates.
- Each exact displayed string keeps its best score. Punctuation or spelling differences can disappear under the evaluation normalizer. Deduplicate after normalization if needed. Convert base-10 language model scores to natural logs before combining scores.
- For multi-piece files, the first candidate fixes the original decoder's segmentation, left context and capitalization. Other candidates use those boundaries. The tool sums piece scores and keeps the best K distinct joined strings. Forced cuts can reuse audio across windows, so the sum is an approximation. Use `pieces == 1` for analyses that require a single search window.
- Tune beam width, K, language model weight and any length adjustment only on development data. Compare rescoring with the first choice from the **same beam**. Keep candidate files private because they contain transcripts.


## Language model

`--fusion TRIGRAM SCALE BONUS` adds `SCALE × (log probability + BONUS)` to each shortlisted nonblank token before the search expands duration choices. This lets the text prior change which paths survive. It looks up the last two emitted token IDs, using the start symbol at the beginning of each piece. Blank and duration probabilities are unchanged. The trigram is specific to the ASR token inventory. The optional second stage uses a separate LSTM or Transformer to choose between final strings.

`scripts/piece_lm.py` estimates a backoff model from cleaned, training-only text. Each table entry stores the negative natural log probability in twelfths of a nat, rounded to the nearest byte and clipped. The little-endian file starts with `NE01` or `NE02`, a 32-bit vocabulary size and a 32-bit number of retained triples. It contains two dense byte tables for bigrams and backoff weights, sorted trigram keys, then one byte per retained triple. Keys take 32 bits for `NE01` and 64 bits for `NE02`. The runtime verifies table dimensions and key ordering.

Use `--check-top1` without fusion to check compatibility against upstream. Setting the fusion scale to zero should reproduce that output. Live recognition continues to use the original library.
