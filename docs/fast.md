# Faster offline transcription

**The faster decoder uses the same 35 MiB speech model.** On an Apple M5 Pro, it transcribed 20 short recordings in **1.53 seconds**, down from 2.90 seconds. On a Ryzen 9 7950X, the same job took **1.66 seconds**, down from 3.06 seconds. These are medians after warm-up for 220.56 seconds of speech on four threads.

[Setup](#set-up-once) · [Single executable](#one-executable-with-the-model-inside) · [Long recordings](#interviews-and-long-recordings) · [Live previews](#see-words-as-you-speak) · [Measurements](#how-we-measured-speed) · [Implementation](#where-the-time-went)

## Set up once

On macOS or Linux, install [uv](https://docs.astral.sh/uv/getting-started/installation/), [stable Rust and Cargo](https://rustup.rs/), Bash, Git, curl and gzip. From the root of the [GitHub repository](https://github.com/strickvl/khuskhus-asr) or the complete [Hugging Face download](https://huggingface.co/strickvl/khuskhus-asr), run this once on the computer you’ll use for transcription.

```bash
bash scripts/setup_fast.sh
```

The [setup script](../scripts/setup_fast.sh) creates a Python 3.12 environment, fetches the voice detector and builds the original and accelerated commands. From GitHub it downloads the speech model and both text models. The Hugging Face package already includes those eight files. The first setup needs an internet connection. After that, transcription runs offline.

The faster programs go in `tools/fast/native/`. They use your CPU’s instructions, so rebuild on a different computer. To rebuild with tests once the inputs and Rust dependencies are cached, run `.venv/bin/python scripts/build_fast.py --mode all --test --offline`.

<details>
<summary>Smaller install for plain file mode</summary>

If you only need `transcribe_fast.py` without a second pass or pause splitting, use these commands instead of the full setup. The middle command downloads the speech weights in a GitHub checkout. Skip it in the Hugging Face package.

```bash
bash scripts/setup.sh runtime
.venv/bin/python scripts/download.py khuskhus-file
.venv/bin/python scripts/build_fast.py --mode file
```

</details>

### One file or a folder of clips

```bash
.venv/bin/python scripts/transcribe_fast.py interview.m4a
.venv/bin/python scripts/transcribe_fast.py --rescore models/khuskhus-ne-spoken interview.m4a
.venv/bin/python scripts/transcribe_fast.py --rescore models/khuskhus-ne-lm reading.wav
.venv/bin/python scripts/transcribe_fast.py --jobs 4 --threads 2 --json clips/*.wav > results.jsonl
```

The last command prints one JSON record per file in input order. Four workers with two threads each can use eight CPU threads at once. Each worker loads its own copy of the speech decoder. Start with one worker on a small computer. On the M5 Pro, eight workers with two threads each handled **100 files containing 17 minutes of speech in 2.20 seconds**. The median peak memory across the processes was about 1.34 GiB, up from 272 MiB with one worker.

### Interviews and long recordings

For short spontaneous speech, try the [interview scorer](interviews.md#try-it-locally). It adds 9.08 MiB of text weights and settings. Use the reading scorer for someone reading a script. For a long interview, start with plain file mode. The [results on continuous speech](interviews.md#continuous-speech) were less clear than on short clips.

The fast file command reads the entire recording into memory. For speech with natural pauses, this command starts a new search on each side of a gap of at least 0.8 seconds and joins the answers in order.

```bash
.venv/bin/python scripts/transcribe_fast.py --split-on-pauses --jobs 4 --threads 4 interview.m4a
```

With a single input, the workers process different stretches of speech in parallel. With multiple files, they process separate files. The pause detector preserves every sample. Starting a new search loses some surrounding context, so check the words at each boundary. If the speaker rarely pauses, try ordinary file mode. An hour of float32 audio at 16 kHz takes about 220 MiB for one copy, before decoder memory.

We joined 20 clips with 1.2 seconds of silence between them. On the M5 Pro, four workers processed this four-minute sample in **0.91 seconds**, down from 3.88 seconds with the original pause splitter. Without splitting, the faster file decoder took 3.28 seconds. These timings include the whole command. A recording with fewer pauses gives the workers less independent work.

On [three real recordings](#how-much-time-do-you-save-on-a-real-interview), four workers helped only on the longest one. For a single speaker with few pauses, try [eight threads on one worker](#how-many-threads-for-a-long-recording) first. That keeps the surrounding words available throughout the search.

### One executable with the model inside

The `all` build creates a self-contained `tools/fast/native/khuskhus` executable. It includes the compact model and Silero voice detector. Copy the executable to another directory on the same computer and it still works offline. It needs no Python, model folder or internet access. Rebuild it on another computer because the default build uses local CPU instructions.

```bash
tools/fast/native/khuskhus note.wav
tools/fast/native/khuskhus --json first.flac second.wav
tools/fast/native/khuskhus --threads 8 --json interview.wav
set -o pipefail
ffmpeg -v error -nostdin -xerror -i interview.m4a -vn -ac 1 -ar 16000 -f s16le - | tools/fast/native/khuskhus -
```

WAV and FLAC files must be mono at 16 kHz. A dash reads one recording from standard input as raw signed 16-bit little-endian samples. The last example requires FFmpeg to convert the recording. The command keeps the audio in memory and prints the final result when input ends. For provisional words as you speak, use [live mode](#see-words-as-you-speak).

Check that the pipeline succeeded before saving the transcript. If FFmpeg stops early, the decoder can mistake a partial recording for a complete one. In Bash or Zsh, `pipefail` propagates a failure in either command.

Use `--json` for word times. Put options before the first file. The executable uses **four threads** by default and accepts `--threads N` from 1 to 16. The search always uses a beam width of four. It runs plain file recognition. For a second pass, use [the Python command](#one-file-or-a-folder-of-clips).

On the M5 Pro, eight threads transcribed a **six-minute monologue in 4.69 seconds**, down from 5.93 seconds with the original four-thread executable. For a 9.78-second note, eight threads saved only 5 ms while using 54% more CPU time. [Compare the thread settings](#how-many-threads-for-a-long-recording) before changing the default for short clips.

The [embedded build](../patches/embedded.patch) uses the same WAV and FLAC readers as `quick`. It checks both model files before compiling. To build just this program after preparing the weights, run `.venv/bin/python scripts/build_fast.py --mode standalone`.

Rust can include local source paths in a binary. To omit your home directory from those paths, rebuild with the command below. The executable contains the model and Silero voice detector, so keep the [license and credits](../MODEL_LICENSE.md) with any copy you share. Build on a compatible CPU.

```bash
RUSTFLAGS="-C target-cpu=native --remap-path-prefix=$HOME=/build" \
  .venv/bin/python scripts/build_fast.py --mode standalone --offline
```

We timed a fresh process on the same 9.78-second recording in ten rounds on each computer. The table shows medians at four threads. Both Rust commands avoided starting Python. These timings used the [original standalone build](https://github.com/strickvl/khuskhus-asr/blob/f6d78860bf9f474a2c9dee042081e42b3bf6aa1e/patches/embedded.patch), before the thread option was added.

| CPU | Original command | `quick` with separate weights | Single executable | Executable size |
|---|---:|---:|---:|---:|
| M5 Pro | 344 ms | 97 ms | **96 ms** | 42.6 MiB |
| Ryzen 9 7950X | 590 ms | 146 ms | **145 ms** | 42.8 MiB |

### Short recordings where startup matters

The [preparation step](../scripts/prepare_fast.py) in the full setup uses **66 MiB of extra disk space** to skip decompression and graph conversion at startup. It writes verified copies of the speech and reading models to `models/khuskhus-ready/`.

For **16 kHz mono WAV or FLAC** you can run `quick` directly from the project root. It uses four CPU threads, beam four and the prepared speech weights. No Python process starts. In JSON, `words` lists each token of displayed text (`t`) and its estimated start and end in seconds (`s`, `e`). These are model estimates, so check the boundaries before using them as subtitles.

```bash
tools/fast/native/quick note.wav
tools/fast/native/quick --json note.wav lecture.flac
```

On the M5 Pro, a fresh process transcribed a 9.78-second clip in **106 ms** with `quick`, **212 ms** with the prepared Python command and **358 ms** with the original Python command. All 12 rounds returned the same words. These numbers include process startup with the files already in the operating system's cache.

For other input formats or a reading pass, use the prepared copies with Python. For interview mode, keep the default compressed model because the interview scorer checks its exact file hash.

```bash
.venv/bin/python scripts/transcribe_fast.py --model models/khuskhus-ready/model.tzf note.wav
.venv/bin/python scripts/transcribe_fast.py --model models/khuskhus-ready/model.tzf \
  --rescore models/khuskhus-ready note.wav
```

For repeated recordings, the biggest saving is usually passing several paths to one command. It loads the weights just once per worker.

## See words as you speak

Run the new live decoder on a file to simulate microphone input. Or pipe raw mono PCM at 16 kHz into the same program.

```bash
.venv/bin/python scripts/transcribe_live.py recording.wav
.venv/bin/python scripts/transcribe_live.py --pcm s16le --json < mono-16k.pcm
```

The second command accepts little-endian 16-bit signed samples without a WAV header. Use `--pcm f32le` for little-endian 32-bit floating-point samples. A final incomplete sample is an error. File replay reads as fast as the machine allows. On stdin, the recorder controls the pace.

- **Plain text** shows a draft on standard error. Redirect standard output to save only the final text.
- **JSON** sends a line for each visible change. When `event` is `draft`, append `delta` verbatim, including leading spaces. A draft can stop partway through a word. When `event` is `final`, replace the whole draft with `text`. The final pass can change earlier words.
- **Timing** starts with 457.5 ms of input, then advances by 320 ms. The first nonempty draft took a median **1.42 seconds of audio** on the development recordings. This measures speech consumed. Time to load the model and run the decoder is additional.

The live runner uses the same speech weights for two searches. A quick greedy search supplies previews. The [incremental encoder](../patches/incremental.patch) keeps recent attention keys and values, convolution history and running statistics. Each update only needs to encode the new block. The ordinary file search retains context until a segment closes and sends its transcript at the end. PCM from stdin can be discarded as segments close. The final words accumulate in memory. There is no second-pass text model in this mode.

The older `--mode stream` command replays a file and returns preview statistics with a final transcript. Its decisions depend partly on elapsed time. Across the 1,031 development and test recordings, the accelerated version of that older mode changed four final transcripts on the Mac and six on Linux compared with each machine's saved stream predictions. For stable final text, use the new live decoder or file mode.

### How much the drafts changed

We measured the text on screen just before the final answer replaced it. This counts any missing tail of the recording as an error. The first prototype reprocessed six blocks of history every 320 ms. The current version carries the previous calculations forward. It retains a longer useful history and avoids resetting running averages each time the window moves.

| Last unfinished draft | Previous prototype | Incremental | Fewer word errors |
|---|---:|---:|---:|
| M5 Pro, 305 development clips | 31.98% | 27.95% | 210 |
| M5 Pro, 726 test clips | 32.30% | 27.76% | 608 |
| Ryzen 9 7950X, 305 development clips | 31.94% | 27.86% | 213 |
| Ryzen 9 7950X, 726 test clips | 32.22% | 27.79% | 593 |

Both versions used a median 1.42 seconds of audio before the first visible text. The final answers matched the original file-mode text on every clip on both machines. The very first draft and the last unfinished draft can have different accuracy. Let the final event replace the earlier text.

On Linux we also ran the live and single-file decoders on [190 longer recordings](interviews.md#continuous-speech). Together they contain 5 hours and 24 minutes of continuous audio. Both decoders reproduced the original file decoder's final text and all **37,931 word timestamps**. See the [long recording results](../results/compact-long.json).

On the M5 Pro, the live decoder took a median **76 ms** to finish after the last block of audio in the 20-file speed sample. The slowest finish across six rounds took about 125 ms. Each 320 ms update used at most 4.2 ms of decoder time in those runs. These are measurements inside the Rust decoder. They leave out the microphone, pipes and display.

### Avoiding pauses in the draft

For PCM arriving in real time, add `--paced`. The usual live runner sometimes finishes decoding an earlier stretch of speech before sending the next draft. The [paced runner](../patches/paced-runner.patch) sends the draft first. It can then finish that work while the recorder gathers the next 320 ms of audio. The same speech search still runs. This helps most when a long recording contains several stretches of speech.

```bash
set -o pipefail
ffmpeg -v error -nostdin -xerror -re -i interview.m4a -vn -ac 1 -ar 16000 -f s16le - | \
  .venv/bin/python scripts/transcribe_live.py --pcm s16le --paced --json
```

Here, FFmpeg's `-re` plays the recording at its original speed. If FFmpeg fails, discard the incomplete result. A microphone or other source that already sends samples in real time can replace the first command. For a saved recording where you want the complete text straight away, use file mode.

Across 1,031 recordings per computer, every draft update matched ordinary live mode. That is 26,913 updates on the Mac and 26,926 on Linux. All final words and timestamps matched too.

We replayed the longest development recording (39.9 seconds) twice in each mode. The **longest wait for a visible draft** fell from 106.9 to 20.6 ms on the M5 Pro and from 86.4 to 5.6 ms on the Ryzen 9. These are the largest waits we saw in these four trials per machine. This short check cannot establish a latency guarantee.

The [timing check](../scripts/check_paced.py) starts each measurement with a warm decoder and feeds blocks at the recording's original speed. Delay starts when a block is scheduled to be available and ends when Python receives a nonempty update. It includes local scheduling and pipes. Capture and display are outside this measurement. A late draft can still occur if the previous work takes longer than one block or the last block is short.

The diagnostic `elapsed_s` counts decoder work. On paced updates this includes work after the previous draft, also shown as `previous_file_s`. The final response includes any outstanding work. Use a clock at the receiver to measure when text becomes visible.

To repeat the timing and transcript checks, use a GitHub checkout with both live decoders from the [full setup](#set-up-once). Follow [the benchmark setup](#repeat-the-checks) with both `fleurs-dev` and `fleurs-test`.

```bash
.venv/bin/python scripts/check_paced.py --mode pilot --out data/benchmarks/paced-pilot.json
.venv/bin/python scripts/check_paced.py --mode all --out data/benchmarks/paced-dev.json
.venv/bin/python scripts/check_paced.py --mode all --split test_fleurs --out data/benchmarks/paced-test.json
.venv/bin/python scripts/check_paced.py --mode timing --out data/benchmarks/paced-timing.json
```

## How we measured speed

The [full results](../results/fast.json) include per-round timings, file and model checksums, peak memory samples and transcript comparisons on each computer. The original file command is [transcribe.py](../scripts/transcribe.py). The faster one is [transcribe_fast.py](../scripts/transcribe_fast.py).

We sampled 20 short Nepali FLEURS development recordings with seed 20261231, kept the order and decoded identical samples on both builds. A warm run includes loading each recording, conversion to 16 kHz, decoding and reading the answer. It excludes process startup, the first warm-up recording and shutdown. We ran each build with a single four-thread worker and rotated the order. The table shows medians across eight rounds. Higher throughput is better.

| CPU and task | Original | Faster runner | Throughput gain |
|---|---:|---:|---:|
| Apple M5 Pro, file | 76.14× | 144.49× | 1.90× |
| Apple M5 Pro, read-speech scorer | 27.96× | 50.79× | 1.82× |
| Apple M5 Pro, interview scorer | 30.23× | 55.00× | 1.82× |
| Ryzen 9 7950X, file | 72.17× | 133.20× | 1.85× |
| Ryzen 9 7950X, read-speech scorer | 18.57× | 29.84× | 1.61× |
| Ryzen 9 7950X, interview scorer | 19.97× | 31.75× | 1.59× |

Throughput is seconds of recorded audio per second of elapsed time. A speed of 100× means processing 100 seconds of speech in one second. The interview row uses the [interview text model](interviews.md) with both decoders on the same 20 read-speech recordings as the other rows. A fresh command, a different recording length or a busy computer changes that number.

When we replayed the same audio as quickly as possible, the new live decoder ran at 60.20× on the Mac and 51.58× on the Ryzen 9. The old streaming decoder ran at 5.03× and 4.35× respectively. Each median covers six rounds. The two versions use different draft searches, so the numbers compare the time needed to process a recording in each mode. They do not mean words appear twelve times sooner while a person speaks.

### Did the faster code change any words?

On each computer we checked the faster commands against the original decoder on **305 development and 726 test recordings** from Nepali FLEURS. The faster file and rescored commands matched the corresponding text on every recording. We also checked the first-pass transcript before rescoring. In a separate replay, the standalone command matched the original file text and every reported word and time, covering 18,478 output words on the Mac and 18,489 on Linux.

On the M5 Pro, the [updated executable](../results/standalone-threads.json) also matched the original transcripts and all 18,478 word timestamps at both four and eight threads. The two CPUs can give slightly different transcripts on the same weights. These checks cover the recordings and compiler versions we used.

### Timing the entire command

These times include Python startup, model loading and process exit. The single-file trial used six rounds, the others four. The joined recording consists of the 20 development clips with 1.2 seconds of added silence at each join. It has predictable pauses and is only a stress test. The 100-file trial contains 1,020.48 seconds of natural short clips. We compared text against the original command using the same pause setting for each trial.

| M5 Pro workload | Original | Faster, four threads | With extra preparation or parallelism |
|---|---:|---:|---:|
| One 9.78 s clip | 343 ms | 283 ms | 200 ms with prepared files, one worker |
| Same clip, rescored | 668 ms | 498 ms | 407 ms with prepared files, one worker |
| 100 files | 13.97 s | 7.59 s | 2.20 s |
| 100 files, rescored | 37.71 s | 21.04 s | 5.12 s |
| 243.36 s joined, continuous | 3.60 s | 3.28 s | |
| Same recording, continuous and rescored | 11.70 s | 7.74 s | |
| Same recording, split on pauses | 3.88 s | 2.43 s | 0.91 s |
| Same recording, split and rescored | 10.04 s | 5.79 s | 2.04 s |

| Ryzen 9 7950X workload | Original | Faster, four threads | With extra preparation or parallelism |
|---|---:|---:|---:|
| One 9.78 s clip | 589 ms | 539 ms | 296 ms with prepared files, one worker |
| Same clip, rescored | 1167 ms | 938 ms | 683 ms with prepared files, one worker |
| 100 files | 14.63 s | 8.33 s | 2.80 s |
| 100 files, rescored | 56.31 s | 35.82 s | 8.22 s |
| 243.36 s joined, continuous | 4.18 s | 3.88 s | |
| Same recording, continuous and rescored | 18.01 s | 12.15 s | |
| Same recording, split on pauses | 4.37 s | 2.78 s | 1.29 s |
| Same recording, split and rescored | 14.67 s | 9.77 s | 3.41 s |

The parallel batch uses eight workers with two threads each. The parallel split uses four workers with four threads each. Both increase the CPU budget to 16 threads. Peak memory is the maximum sampled sum of resident memory across the process and children. Sampling can miss brief peaks and count shared pages more than once. The sampling interval is 25 ms for long and batch runs and 5 ms for the standalone executable comparison. We did not flush filesystem caches.

### How much time do you save on a real interview?

We also timed three unedited [IndicVoices recordings](interviews.md#continuous-speech). We chose the median-length conversation and the longer of the two middle monologues by duration from the 89 calibration intervals, plus the longest recording. These examples show what happens when the pauses vary naturally. They are too few to predict a typical speedup.

| CPU | Recording | One search, original | One search, faster | Pieces after splitting | Split, original | Split, faster | Split, four workers |
|---|---|---:|---:|---:|---:|---:|---:|
| M5 Pro | 66.8 s, conversation | 1.41 s | 1.24 s | 3 | 1.49 s | 1.31 s | 1.35 s |
| M5 Pro | 89.9 s, monologue | 1.63 s | 1.43 s | 1 | 1.75 s | 1.56 s | 1.62 s |
| M5 Pro | 358.7 s, longest | 6.84 s | 6.30 s | 2 | 7.24 s | 6.75 s | 5.16 s |
| Ryzen 9 | 66.8 s, conversation | 1.80 s | 1.63 s | 3 | 1.85 s | 1.67 s | 1.77 s |
| Ryzen 9 | 89.9 s, monologue | 2.02 s | 1.87 s | 1 | 2.14 s | 1.96 s | 2.08 s |
| Ryzen 9 | 358.7 s, longest | 8.09 s | 7.59 s | 2 | 8.40 s | 7.96 s | 6.26 s |

Each entry is the median of five fresh commands. Each worker used four threads. The transcript always matched the original command with the same split setting. Starting a new search at each pause can change the text, so we compare one continuous search and split mode separately.

### How many threads for a long recording?

**Keep four threads for short notes. Try eight for a long recording if you have spare CPU capacity.** Elapsed time measures how long you wait. CPU time adds up the work across all threads.

For the [standalone executable](#one-executable-with-the-model-inside), we measured three workloads on the M5 Pro. Every command printed JSON. The times are medians, including startup.

| Workload | Four threads | Eight threads | Change in CPU time |
|---|---:|---:|---:|
| One 9.78 s note, 18 rounds | 97 ms | 92 ms | +54% |
| 20 clips in one command, 6 rounds | 1.54 s | 1.35 s | +50% |
| Three long recordings in separate commands, 6 rounds | 8.14 s | 6.47 s | +31% |

The short trials used the updated executable at both settings. The long trial alternated the original four-thread executable with the eight-thread update on the [three recordings above](#how-much-time-do-you-save-on-a-real-interview). Total elapsed time fell by 21% while CPU time rose from 27.3 to 35.8 seconds. The [full trial results](../results/standalone-threads.json) include the timings and build hashes.

For the **Python command**, try `.venv/bin/python scripts/transcribe_fast.py --threads 8 interview.m4a`. Going from four to eight threads shortened the wait by 19% on the Mac and 11% on the Ryzen 9. Total CPU time rose by 30% and 18% respectively. The default stays at four threads.

| CPU | Four threads | Six threads | Eight threads |
|---|---:|---:|---:|
| M5 Pro | 8.95 s (28.9 CPU s) | 7.71 s (33.1 CPU s) | 7.23 s (37.7 CPU s) |
| Ryzen 9 7950X | 11.00 s (30.4 CPU s) | 10.03 s (32.4 CPU s) | 9.79 s (35.8 CPU s) |

Each round runs the faster file command once on each of the three recordings, without splitting, for 515.42 seconds of audio in total. Times are medians over six rounds with the thread order rotated. The transcripts matched the original four-thread command throughout.

## Where the time went

1. **Skip work the model cannot use.** The released Nepali checkpoint has no end-of-turn prediction head. TinyASR could still run the speech encoder a second time to ask that head how a recording ended. [Removing the unused pass](../patches/exact.patch) accounted for most of the speedup on short files. There is only one end to a long recording, so this saves proportionally less there.
2. **Process audio in larger blocks.** The [voice detector](../patches/vad.patch) batches its feed-forward calculations while retaining the original recurrent state and overlap between windows. The [x86 kernels](../patches/simd.patch) build on the [TakTak experiments](https://github.com/strickvl/taktak-asr/blob/main/docs/rust_speed_experiment.md). The [Apple silicon changes](../patches/apple-workers.patch) give each worker larger blocks and shorten the time workers spin while idle.
3. **Avoid copying the same guess.** The [search patch](../patches/search.patch) reuses prefixes, caches repeated decoder inputs and keeps the original order when scores tie. A [trigram index](../patches/trigram-speed.patch) reduces lookup work.
4. **Score common prefixes once.** The [optional ONNX implementation](../scripts/fast_rescore.py) shares text-model computations for alternatives that start the same way. Very close decisions go through the original graph because floating-point reductions can differ. Use `--stock-rescore` to keep the original scorer for every choice. The speech search stays optimized.

## Repeat the checks

Use the full GitHub checkout for these checks. After [setup](#set-up-once), run `.venv/bin/python -m unittest discover -s tests -p test_standalone_threads.py` to test the thread option with generated audio. To time your own mono 16 kHz file, run `time tools/fast/native/khuskhus --threads 4 --json interview.wav > /dev/null` and repeat with `--threads 8`.

The benchmarks below use just the [Nepali FLEURS](data.md#speech) development split. To check the test recordings too, add `fleurs-test` after `fleurs-dev` in both commands. Skip this step if you already have the audio and manifests.

```bash
.venv/bin/python scripts/download.py fleurs-dev
.venv/bin/python scripts/prepare.py fleurs-dev
```

Each report needs a new path. The benchmark scripts refuse a changed development manifest. The reports exclude recordings and individual transcripts.

```bash
uv pip install --python .venv/bin/python psutil==7.2.2
.venv/bin/python scripts/benchmark_fast.py --variants stock native --modes file rescore \
  --rounds 8 --out data/benchmarks/offline.json
.venv/bin/python scripts/benchmark_fast.py --variants stock native --modes interview \
  --rounds 8 --out data/benchmarks/interview.json
.venv/bin/python scripts/benchmark_fast.py --variants stock native --modes stream live \
  --rounds 6 --out data/benchmarks/previews.json
.venv/bin/python scripts/benchmark_batch.py --clips 100 --rounds 4 \
  --workers 1 4 --workers 4 4 --workers 8 2 --out data/benchmarks/batch.json
.venv/bin/python scripts/benchmark_batch.py --clips 20 --join --split --rounds 4 \
  --workers 1 4 --workers 4 4 --workers 8 2 --out data/benchmarks/turns.json
.venv/bin/python scripts/benchmark_batch.py --clips 20 --join --rounds 4 \
  --out data/benchmarks/continuous.json
.venv/bin/python scripts/benchmark_batch.py --clips 1 --rounds 6 \
  --prepared models/khuskhus-ready --out data/benchmarks/one.json
.venv/bin/python scripts/benchmark_batch.py --clips 1 --rounds 12 --modes file \
  --prepared models/khuskhus-ready --quick --out data/benchmarks/quick.json
.venv/bin/python scripts/benchmark_batch.py --clips 1 --rounds 10 --modes file \
  --prepared models/khuskhus-ready --quick --standalone --out data/benchmarks/standalone.json
```

Save predictions with the [original decoder](../scripts/evaluate.py) on the same computer, then use [check_fast.py](../scripts/check_fast.py) to compare a full split. It checks hashes for the recording manifest, original audio files, model weights, voice detector and original predictions. Use the original **file** result as the reference for the new live mode.

To check words and timestamps from `quick`, use [check_quick.py](../scripts/check_quick.py) with the manifest, original file-mode predictions and `--out`. Add `--standalone` to check the executable with embedded weights and its PCM input. The program reads each recording through the original Python loader and the standalone Rust reader. It checks the original transcript and compares every word and both timestamps with a fresh reference run. Use `--pilot` first for eight clips spanning the full range of lengths.

For continuous speech, first [extract the IndicVoices intervals](interviews.md#check-the-longer-intervals). The [live check](../scripts/check_live_long.py) compares words and timestamps from the original file decoder, live decoder and standalone executable. The [timing trial](../scripts/benchmark_long.py) uses three recordings from the calibration speakers and rotates the order of the five commands.

```bash
.venv/bin/python scripts/check_live_long.py --pilot --out data/benchmarks/live-long-pilot.json
.venv/bin/python scripts/check_live_long.py --out data/benchmarks/live-long.json
.venv/bin/python scripts/benchmark_long.py --pilot --out data/benchmarks/long-pilot.json
.venv/bin/python scripts/benchmark_long.py --out data/benchmarks/long.json
.venv/bin/python scripts/benchmark_threads.py --reference data/benchmarks/long.json --pilot \
  --out data/benchmarks/threads-pilot.json
.venv/bin/python scripts/benchmark_threads.py --reference data/benchmarks/long.json \
  --out data/benchmarks/threads.json
```
