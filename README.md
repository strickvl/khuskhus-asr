# KhusKhus (खुसखुस)

**Transcribe Nepali on your laptop.** KhusKhus turns speech into Devanagari text using a **35 MiB** model and a CPU. After setup you can disconnect from the internet. Your recordings stay on your machine.

*खुसखुस means whispering. Like [TakTak](https://github.com/strickvl/taktak-asr), KhusKhus is designed for recordings you’d prefer to keep to yourself.*

[Run it](#transcribe-a-recording) · [Hugging Face](https://huggingface.co/strickvl/khuskhus-asr) · [Accuracy](#how-accurate-is-it) · [Speed](#how-fast-is-it) · [Training recipe](docs/training.md)

On an Apple M5 Pro, KhusKhus transcribed **3 minutes 41 seconds of speech in 1.53 seconds** across 20 short files. For more accuracy, choose a second pass for [interviews](docs/interviews.md) or [reading aloud](#does-the-second-pass-always-help). Both run on the same laptop.

Our best result on Google’s Nepali read-speech test is **17.74% word error** with the [GPU transcript selector](docs/selector.md). That system uses a separate 31 GB speech model. The laptop version scores **20.85%** with its 53 MiB reading setup.

## Transcribe a recording

On macOS or Linux, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [stable Rust with Cargo](https://rustup.rs/). You’ll also need Bash, Git, curl, gzip and a system linker (Xcode Command Line Tools on macOS or `build-essential` on Ubuntu). Run these commands once on the computer you’ll use for transcription.

```bash
git clone https://github.com/strickvl/khuskhus-asr.git
cd khuskhus-asr
bash scripts/setup_fast.sh
```

You can now disconnect from the internet. Replace `recording.m4a` with your own file. WAV, FLAC, MP3, M4A and Ogg all work. This saves the transcript in `recording.txt`.

```bash
.venv/bin/python scripts/transcribe_fast.py recording.m4a > recording.txt
```

**For a second pass**, pick the command that fits your recording. A small Nepali text model chooses from up to 64 possible transcripts. This is called *rescoring*. The setup above includes both models.

```bash
.venv/bin/python scripts/transcribe_fast.py --rescore models/khuskhus-ne-spoken interview.m4a
.venv/bin/python scripts/transcribe_fast.py --rescore models/khuskhus-ne-lm reading.wav
```

<details>
<summary>One executable, word timestamps, long recordings and live previews</summary>

For **16 kHz mono WAV or FLAC**, the [standalone program](docs/fast.md#one-executable-with-the-model-inside) includes the speech model and voice detector. It runs without Python. Add `--json` for word timestamps. It uses four CPU threads by default. Try eight for a long recording on a machine with spare cores.

```bash
tools/fast/native/khuskhus --threads 8 --json recording.wav
```

For long recordings with natural pauses, try splitting at gaps of at least 0.8 seconds. Check sentence boundaries. The Python commands load the entire file into memory. For [live previews](docs/fast.md#see-words-as-you-speak), the final pass may revise earlier words.

```bash
.venv/bin/python scripts/transcribe_fast.py --split-on-pauses interview.m4a
.venv/bin/python scripts/transcribe_live.py recording.wav
```

For the [smallest download](docs/fast.md#set-up-once), replace `bash scripts/setup_fast.sh` with these three commands. You can still use `transcribe_fast.py` for plain files. This skips the second passes, live previews and standalone program.

```bash
bash scripts/setup.sh runtime
.venv/bin/python scripts/download.py khuskhus-file
.venv/bin/python scripts/build_fast.py --mode file
```

Both setups create a Python 3.12 environment, fetch the voice detector and check the downloaded weights against the evaluation hashes.

</details>

The [clean-install test](.github/workflows/clean-install.yml) uses one public [Google FLEURS](https://huggingface.co/datasets/google/fleurs) recording ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). With networking blocked, it checks that the same clip produces identical text before and after two seconds of silence, and that silence produces no text.

## How accurate is it?

On all **726 Nepali FLEURS test recordings**, KhusKhus made **27% fewer word errors** than TinyASR-ne at almost the same size. It made 3,185 errors compared with 4,372. The reading model brought that down to 2,791. Word error rate (WER) counts missing, extra and incorrect words per 100 reference words. Lower is better.

![KhusKhus scored 23.80% at 35.27 MiB and 20.85% with the reading model at 53.08 MiB. TinyASR-ne scored 32.66% and 28.05% respectively.](docs/charts/compact.png)

We also tested the [newer bilingual TinyASR v3](docs/baselines.md#bilingual-tinyasr-v3) in a separate Mac run. In Nepali-only mode it scored 31.14% WER against **23.77%** for KhusKhus on the same files with the same decoder. The original comparison ran on Linux.

### Does the second pass always help?

The reading model learned mostly from writing. On the conversational part of IndicVoices, turning it on raised word error from **22.31% to 25.45%**. A [second model trained on interview transcripts](docs/interviews.md) brought conversation error down to **21.58%**.

Across all 4,560 IndicVoices test clips from India, interview mode saved **546 word errors** compared with plain file mode, from 18.35% to 17.47%. The speech and interview models together take 44.35 MiB. In the chart, the upper bar shows the reading model and the lower bar shows the interview model. Bars extending left mean fewer errors.

![The reading model scored best on FLEURS, PVSpeech, OpenSLR 54 and podcasts. Interview mode scored best on OpenSLR 43, IndicVoices and phone calls. File mode scored best on mixed lectures. All modes struggled on calls, lectures and podcasts.](docs/charts/second-pass.png)

Three limits matter when choosing a model.

- **English mixed into Nepali.** On 10,214 podcast clips from Nepal, all three KhusKhus modes had about **61% word error**. None matched any of the 46,800 Latin-script words with the exact spelling. For that kind of audio, [try the bilingual TinyASR v3 weights](docs/podcasts.md#a-better-option-for-mixed-speech). They scored **36%** in the same decoder.
- **Telephone calls.** Expect substantial editing. File mode scored 43.11% WER on 78 [NepTel](docs/results.md#results-across-seven-test-sets) segments. Kriti Telephony v2 scored 32.54%.
- **Who was recorded.** FLEURS labels every Nepali test clip male. The [other evaluations](docs/results.md#results-across-seven-test-sets) include women reading, people speaking without a script and conversations recorded in India. These samples cannot represent every variety of Nepali.

### How close is it to larger models?

| Recognizer | Nepali FLEURS WER | Character error |
|---|---:|---:|
| KhusKhus | 23.80% | 7.92% |
| Indic Canary, Nepali INT8 | 21.96% | 8.11% |
| KhusKhus with rescoring | **20.85%** | **7.35%** |
| OmniASR 7B v2, greedy | 20.27% | 6.06% |
| OmniASR 7B v2, three speeds | 19.84% | 5.94% |
| OmniASR 7B v2 with our Nepali text models | 18.15% | 5.80% |
| Same system with the transcript selector | **17.74%** | **5.72%** |

Just **78 word errors in 13,385 words** separated rescored KhusKhus and greedy OmniASR. The [uncertainty interval](docs/results.md#how-certain-are-the-differences) is too wide to call a winner between them.

The [GPU system](docs/accuracy-card.md) keeps Meta’s speech weights unchanged. The [selector](docs/selector.md) checks possible transcripts against both the audio and Nepali text models. It saved **54 word errors** across 726 recordings. It still repeated phrases on phone calls, where its WER was 85.65%.

**Is that state of the art?** On [LTDI’s one-hour comparison](docs/ltdi.md), the selector scored **16.88%** against **16.44%** for ElevenLabs Scribe v3. It would take 27 more net corrections to beat that score. LTDI uses 334 of the same FLEURS recordings with different scoring rules.

[Full results and error counts](docs/results.md) · [How spelling changes the ranking](docs/reference-styles.md) · [What would it take to lead?](docs/next-steps.md)

## How fast is it?

On the same short recordings, the faster file decoder processed **1.90 times as much audio per second** on an Apple M5 Pro and **1.85 times as much** on a Ryzen 9 7950X. The main saving comes from skipping an extra pass at the end of each recording. Expect a smaller gain on one long interview.

![Time to transcribe 20 short recordings with four CPU threads fell from 2.90 to 1.53 seconds on the M5 Pro and from 3.06 to 1.66 seconds on the Ryzen 9. Both text models also ran faster on both machines.](docs/charts/fast.png)

We timed eight rounds after warm-up, including reading and converting the files. The [speed guide](docs/fast.md#how-we-measured-speed) also covers startup, folders of clips, long recordings and live previews. The [original release timings](docs/speed.md) are still available.

## How it was built

We started from [Telegram’s Bengali TinyASR](https://huggingface.co/TelegramMessenger/TinyASR), replaced its vocabulary and output layers, then trained on a pool of **577 hours** of screened Nepali speech. The compact model uses mostly four-bit weights. The reading model learned from filtered Nepali web text and training prompts. The interview scorer learned from 167,118 transcribed IndicVoices clips.

- Run `python3 -I -S tests/audit_release.py` to [check the published counts and timings](tests/audit_release.py) with Python 3.10 or later. This works offline without downloading audio or models.
- [Rerun the CPU evaluation](docs/baselines.md#reproduce-khuskhus-on-a-cpu) or regenerate the charts with `uv run` and the [original](scripts/charts.py), [second pass](scripts/chart_rescoring.py) or [speed](scripts/chart_runtime.py) script.
- [Training recipe](docs/training.md) and [development experiments](docs/development.md) explain the choice of Bengali, compression and text models.
- [Further training experiments](docs/compact-experiments.md) show which changes helped and [why the Nepali-English trial needs more work](docs/mixed-training.md).
- [Data sources](docs/data.md), [scoring rules](docs/protocol.md) and [model card](docs/model-card.md) document what the tests cover.

## License

The [KhusKhus models](MODEL_LICENSE.md) use **CC BY-SA 4.0**. The [code](LICENSE) uses **Apache 2.0**. See [NOTICE](NOTICE) for upstream credits and changes. The release includes the trained models, code and aggregate scores. Training audio, source transcripts and individual predictions stay out of both repositories.
