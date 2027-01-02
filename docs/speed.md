# Local CPU benchmark

These are the original CPU timings. See [Faster offline transcription](fast.md) for the current decoder, the standalone program and comparisons on Apple and AMD processors.

Run from the repository root on Linux or macOS with the prepared Nepali FLEURS development manifest, WAV files and local model files. The benchmark opens local files only. It saves no audio or per-clip transcripts. Keep the report private, since it includes CPU details, timing measurements and fingerprints of the inputs and outputs.

## Selected models on Apple silicon

![KhusKhus file, rescored and live replay speeds](charts/speed.png)

The [six individual speeds per mode](../results/cpu-speed.json) exclude the raw report’s machine details and output digests. Run `uv run scripts/charts.py` from the repository root to regenerate all three figures from the aggregate reports.

The small file decoder processed **77.86 seconds of audio per second**. Offline rescoring reached **26.25×** and live replay **4.89×**. Each figure is the median wall speed over six rounds on an Apple M5 Pro, with four decoder threads, on the same 20 development recordings (220.56 seconds). The live measurement feeds chunks without a real-time delay. It measures the work required to produce previews and a final answer.

| Decoder | Median speed | Speed range | Median decode time | Median total time |
|---|---:|---:|---:|---:|
| TinyASR-ne, file | 77.12× | 35.57× to 80.17× | 2.85 s | 3.20 s |
| KhusKhus, file | 77.86× | 61.64× to 78.70× | 2.82 s | 3.17 s |
| TinyASR-ne, live final | 5.18× | 4.55× to 5.40× | 42.61 s | 44.60 s |
| KhusKhus, live final | 4.89× | 4.19× to 4.97× | 45.09 s | 47.16 s |
| TinyASR-ne, offline rescoring | 30.44× | 23.54× to 31.97× | 7.23 s | 7.86 s |
| KhusKhus, offline rescoring | 26.25× | 22.40× to 27.98× | 8.39 s | 9.02 s |

Speed includes reading and converting the files. Decode time counts only the decoder. Total time includes runtime startup, the extra warm-up clip, digest checks and exit. Each variant occupied each position once over the six rounds. All 36 runs used matching audio, model and executable digests for their variant. Each of the six variants returned identical final text on every repetition, with no empty outputs.

The machine was in ordinary use. Load and scheduling varied, particularly for the original TinyASR-ne file run. Treat the two file decoders as similar in speed here. The test does not predict sustained speed on a long meeting, battery consumption or microphone latency.

## Run

Use `bash scripts/setup.sh runtime` to prepare the ordinary decoder or `bash scripts/setup.sh nbest` to prepare both decoders and the ONNX dependencies. Setup may download dependencies and the VAD model. The following command assumes the second setup is complete and both compact models are available.

```sh
.venv/bin/python scripts/benchmark_cpu.py \
  --file parent data/raw/tiny-ne/ne.tzf.gz \
  --file compact models/khuskhus-ne.tzf.gz \
  --stream original-live data/raw/tiny-ne/ne.tzf.gz \
  --stream live models/khuskhus-ne.tzf.gz \
  --rescore parent-fused models/control-ne.tzf.gz models/control-ne-lm \
  --rescore fused models/khuskhus-ne.tzf.gz models/khuskhus-ne-lm \
  --threads 4 --beam 4 --seed 20261231 --clips 20 --rounds 6 --warmup 1 \
  --out data/benchmarks/cpu.json
```

Keep any subset of the variant lines. Each name must be unique and will appear in the report. The regular file and stream variants use `--beam`. A rescoring bundle always uses its calibrated beam, candidate count and optional trigram fusion. Check the actual beam in the report before comparing speeds. To isolate the cost of rescoring, include a plain file run with the same model and beam as the bundle.

## How to read the report

The runner sorts `data/manifests/dev_fleurs.jsonl` by clip ID and samples without replacement using the supplied seed. Every run receives the same clips in the same order. Each round runs all variants sequentially and rotates the starting position by one. For example, two variants run AB, BA, AB, BA, AB. Each variant gets its own fresh process per round. By default the first clip is decoded once as a warm-up and then measured with the other clips. Use `--warmup 0` to skip this step. The first request will then include any remaining startup delay in its wall time.

`runs` records chronological timings. Each entry under `variants` includes the median, minimum and maximum of each measurement across rounds.

| Field | What it measures |
|---|---|
| `decoder_s`, `decoder_x` | Sum of decoder-reported elapsed seconds and audio seconds divided by that sum. Rescoring includes candidate search and ONNX reranking. |
| `wall_s`, `wall_x` | Sum of wall times from opening each audio file through receiving the final text, including conversion, process communication and JSON parsing. The speed is audio seconds divided by this sum. |
| `total_wall_s`, `total_cpu_s` | Whole run from runtime initialization through child exit, including warm-ups and digest checks on measured clips. CPU seconds sum user and system time across Python and Rust threads and can exceed wall time. |

A value of 10× means the recognizer processed ten seconds of audio per second. Stream mode replays the live session in chunks and includes final redecoding. This measures throughput. Measuring time to first partial requires a separate latency test.

The runner checks the actual sample bytes across all runs and checks the ordered transcript digest and empty count on each repeat of a variant. `repeat_checks` is zero for a single round. A decoder error, unexpected duration, changed input, changed settings, changed model or changed file-mode output fails the command before replacing the previous report. The default report lives under the ignored `data/` directory and is readable only by the owner.

The upstream [live session](https://github.com/dkaraush/tinyasr/blob/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/src/session.rs) measures how long the decoder takes, schedules the next refresh accordingly and can reduce work if it falls behind. Even with identical inputs and the same number of threads, previews and occasionally final words can change under load. Keep the normal clock enabled. For streaming only, `differing_outputs` records the round, output digest and empty count for every repeat that differs from round one. Wall-clock variation is one reason the primary accuracy comparison uses complete files.

Use an otherwise idle machine, consistent CPU affinity and the same runtime build. Check the host's starting and ending load averages and the spread across rounds. Twenty development recordings give a quick local comparison. See the [evaluation plan](protocol.md) for accuracy and streaming claims.

## Across machines

The [native matrix kernels](https://github.com/dkaraush/tinyasr/blob/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/src/kernels.rs) depend on the target processor. An ARM and an x86 build can produce different transcripts from identical input files. Keep the executable hashes in the report. Measure the effect on word errors as well as how many transcript strings changed.

For a second host, transfer the selected weights, recorded audio digest, manifest and first host's private prediction and run files. Obtain the same audio and build fresh binaries on the second host. Repeat `scripts/evaluate.py` with the same mode, weights, optional language bundle, beam width and thread count, adding `native-` to each output name. Keep the original ranking and settings fixed. After repeating all six decodes, run the following command on the Mac.

```sh
digest=$(python -c 'import json; print(json.load(open("results/selection.json"))["audio"]["test_fleurs"])')
python scripts/portability.py data/manifests/test_fleurs.jsonl khuskhus parent \
  khuskhus-lm parent-lm khuskhus-stream parent-stream --prefix native- \
  --audio-sha256 "$digest" --out results/portability.json
```

The comparison verifies the manifest, audio, predictions and matching runtime settings. The interval for each change uses the same paired prompt resampling as the primary calculation. The second host is a deployment check. No models are selected from these scores.

The [six comparisons](../results/portability.json) cover every one of the 726 FLEURS test recordings. We used four threads on Linux x86-64 and an Apple M5 Pro on macOS, with a native build on each host. The last column gives the change in WER, Mac minus Linux, in percentage points.

| Decoder | Linux WER | Mac WER | Changed after normalization | 95% interval for change |
|---|---:|---:|---:|---:|
| KhusKhus, file | 23.80 | 23.77 | 93 | −0.180 to 0.133 |
| TinyASR-ne, file | 32.66 | 32.55 | 78 | −0.248 to 0.015 |
| KhusKhus, offline rescoring | 20.85 | 20.85 | 65 | −0.104 to 0.111 |
| TinyASR-ne, offline rescoring | 28.05 | 28.08 | 74 | −0.082 to 0.142 |
| KhusKhus, live final | 23.83 | 23.75 | 100 | −0.252 to 0.081 |
| TinyASR-ne, live final | 32.69 | 32.57 | 80 | −0.262 to 0.015 |

Both offline KhusKhus runs made 2,791 word errors, even though 65 normalized transcripts changed. The identical corpus WER does not imply that individual transcripts or runtime behavior will match across computers.

## Streaming option check

We compared the [upstream session setting](https://github.com/dkaraush/tinyasr/blob/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/src/lib.rs) `Options.low_cpu` on an Apple M5 Pro with four decoder threads. The [development report](../results/stream-options-dev.json) covers all 305 FLEURS development recordings, 3,264.72 seconds of audio, using the 9,600-update Bengali transfer and activation-calibrated INT4 export. Each build decoded the recordings once after one warm-up, default first. These times are exploratory. We did not measure energy use.

| Streaming setting | Wall speed | WER | CER | Median audio to first preview |
|---|---:|---:|---:|---:|
| Default | 5.07× | 24.87% | 8.92% | 1.28 s |
| `low_cpu: true` | 8.39× | 25.08% | 8.98% | 1.28 s |

The optional setting checks for the end of a turn less often and spaces out full-context passes. It added 11 word errors on this run. The paired change in WER was +0.21 percentage points with a 95% prompt bootstrap interval from +0.04 to +0.44. The main evaluation and CLI keep the default setting.

## Longer recordings

We joined development recordings into longer files to check a limitation of the offline search. The Rust decoder divides the audio into pieces and retains at most 64 alternative transcripts for the **whole file**. On a long recording, many of those alternatives can differ in just a few places. The text model then has little choice elsewhere.

The [first check](../results/long-form-dev.json) used one recording for each of the first 49 distinct development prompts, in manifest order. With the reference-only speech model, scoring each clip separately gave 22.41% offline WER. With one second of silence between clips in a single WAV file, the same decoder gave 28.21%. Stream mode produced 1,354 previews over 1,918 chunks and finished at 26.17% WER on the joined file.

The optional `--split-on-pauses` switch makes a separate search and language model decision for each stretch of speech. Silero VAD reads 512 new samples at a time with 64 samples of context. We cut halfway through an internal run of at least 25 frames with speech probability at most 0.25. At 16 kHz this is 0.8 seconds. We pass every sample to the recognizer exactly once, including the last partial frame. A long stretch without a qualifying pause still uses the original search. File loading still requires memory for the complete recording.

The [follow-up](../results/pauses-dev.json) compares one recording per row on an Apple M5 Pro, with four threads and the same weights throughout. The percentages are WER using a single joined reference for each row. We repeated all 12 CLI comparisons after rebuilding the Rust programs. The word and character counts matched across both builds. The main benchmark uses the original files without the switch.

| How we joined the clips | Duration | Words | Detected segments | File | File with splits | Rescored | Rescored with splits |
|---|---:|---:|---:|---:|---:|---:|---:|
| 49 clips, one-second gaps | 613.56 s | 879 | 55 | 29.01 | 28.44 | 28.21 | 23.66 |
| Next 31, varying gaps and noise | 365.61 s | 508 | 36 | 27.76 | 22.64 | 24.61 | 20.47 |
| Remaining 66, no added gaps | 733.50 s | 1,189 | 63 | 23.80 | 22.29 | 23.30 | 19.18 |

We used the first recording of each of the 146 distinct prompts. The second row uses NumPy's `default_rng(42)`, drawing one uniform duration between 0.25 and 1.4 seconds for each gap and rounding down to a whole sample. We then added independent Gaussian noise with standard deviation 0.002 to the joined float32 audio. All three inputs were saved as mono float32 WAV at 16 kHz. We checked the samples after reloading each file.

These are simulated recordings assembled from read speech. They contain abrupt speaker changes and pauses inherited from the source clips. They establish neither accuracy on meetings nor robustness to overlapping speech. Splitting can cut a sentence and remove useful context.
