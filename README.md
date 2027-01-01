# KhusKhus (खुसखुस)

**Transcribe Nepali on your laptop.** KhusKhus turns speech into Devanagari text using a **35 MiB** model and a CPU. After setup you can disconnect from the internet. Your recordings stay on your machine.

*खुसखुस means whispering. Like [TakTak](https://github.com/strickvl/taktak-asr), KhusKhus is designed for recordings you’d prefer to keep to yourself.*

[Download the model](https://huggingface.co/strickvl/khuskhus-asr) · [Run it](#transcribe-a-recording) · [Compare results](docs/results.md) · [Train it](docs/training.md)

On an Apple M5 Pro, KhusKhus transcribed **3 minutes 41 seconds of audio in 2.8 seconds**. That’s the median for 20 short files on four CPU threads after warm-up. On Google’s Nepali read-speech test, it made **27% fewer word errors** than the original TinyASR-ne at almost the same size.

![KhusKhus had the lowest word error among these compact recognizers. Its 35.27 MiB file model scored 23.80%, and its 53.08 MiB rescored version scored 20.85%. TinyASR-ne scored 32.66% and 28.05% respectively.](docs/charts/compact.png)

## Transcribe a recording

You’ll need [uv](https://docs.astral.sh/uv/getting-started/installation/), [stable Rust and Cargo](https://rustup.rs/), Bash, Git, curl and gzip on macOS or Linux. Run these commands once. Setup creates a Python 3.12 environment, builds the two CPU decoders and fetches a voice detector. The download command checks each model file against the hashes from the evaluation.

```bash
git clone https://github.com/strickvl/khuskhus-asr.git
cd khuskhus-asr
bash scripts/setup.sh nbest
.venv/bin/python scripts/download.py khuskhus
```

Replace `interview.m4a` with your own file. WAV, FLAC, MP3, M4A and Ogg all work.

```bash
.venv/bin/python scripts/transcribe.py interview.m4a > interview.txt
```

**For interviews, start there.** For someone reading aloud, try a second pass. A small Nepali text model picks from up to 64 possible transcripts. This is called *rescoring*. It brings the model files to 53 MiB.

```bash
.venv/bin/python scripts/transcribe.py --rescore models/khuskhus-ne-lm reading.wav
```

<details>
<summary>Smaller install, long recordings and streaming</summary>

For the smallest install, substitute `bash scripts/setup.sh runtime` and `.venv/bin/python scripts/download.py khuskhus-file` for the last two setup commands. File and stream modes both work. Both installations also download a 2.10 MiB Silero voice detector.

For longer files with natural pauses, the full setup can split at gaps of at least 0.8 seconds. Check sentence boundaries. The CLI loads the entire recording into memory either way.

```bash
.venv/bin/python scripts/transcribe.py --split-on-pauses interview.m4a
.venv/bin/python scripts/transcribe.py --mode stream --json recording.wav
```

The second command replays a file in 320 ms chunks. It prints the final text and preview statistics. The [Rust session](tools/tinyasr-eval/src/main.rs) can produce partial results as audio arrives. The final pass can change earlier words.

</details>

## How accurate is it?

On all **726 Nepali FLEURS recordings**, KhusKhus made 3,185 word errors compared with 4,372 for TinyASR-ne. Rescoring brought that down to 2,791. Word error rate (WER) counts missing, extra and incorrect words per 100 reference words. Lower is better.

We also tested the [newer bilingual TinyASR v3](docs/baselines.md#bilingual-tinyasr-v3) in a separate Mac run. In Nepali-only mode it scored 31.14% WER against **23.77%** for KhusKhus on the same files with the same decoder. The original comparison ran on Linux.

### Does the second pass always help?

It helped on read speech. On the conversational part of IndicVoices, turning it on raised word error from **22.31% to 25.45%**. The text model learned mostly from writing.

![Across seven test sets rescoring reduced word errors on PVSpeech, FLEURS and both OpenSLR sets. It increased errors on IndicVoices, phone calls and mixed-language lectures.](docs/charts/recordings.png)

Three limits matter when choosing a model.

- **English mixed into Nepali.** Neither compact mode preserved any of the 2,365 Latin-script words on [300 technical lecture clips](docs/results.md#mixed-nepali-and-english). An English word written phonetically in Devanagari gets no credit on this measure.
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

Just **78 word errors in 13,385 words** separated rescored KhusKhus and greedy OmniASR. The [uncertainty interval](docs/results.md#how-certain-are-the-differences) is too wide to call a winner between them.

The last row is a [separate GPU experiment](docs/accuracy-card.md). We kept Meta’s speech weights unchanged and trained two Nepali text models. It led our read-speech comparison, but on calls it repeated phrases and reached 99.96% WER. It needs a separate 31 GB download. For private transcription on a laptop, use the compact model.

[Full results and error counts](docs/results.md) · [Commercial comparison](docs/ltdi.md) · [What would it take to lead?](docs/next-steps.md)

## How fast is it?

![On an Apple M5 Pro with four CPU threads, KhusKhus processed 77.86 seconds of audio per second in file mode, 26.25 with rescoring and 4.89 in live replay.](docs/charts/speed.png)

The [speed test](docs/speed.md) used 20 short development clips and six rounds per mode. It includes reading and converting the files. A continuous meeting can behave differently. In live replay the first preview arrived after a median **1.28 seconds of audio** on FLEURS test.

## How it was built

We started from [Telegram’s Bengali TinyASR](https://huggingface.co/TelegramMessenger/TinyASR), replaced its vocabulary and output layers, then trained on a pool of **577 hours** of screened Nepali speech. The smaller model uses mostly four-bit weights. The optional second pass learned from filtered Nepali web text and training transcripts.

- [Check the result on a CPU](docs/baselines.md#reproduce-khuskhus-on-a-cpu) or [regenerate the charts](scripts/charts.py) with `uv run scripts/charts.py`.
- [Training recipe](docs/training.md) and [development experiments](docs/development.md) explain the choice of Bengali, compression and text models.
- [Data sources](docs/data.md), [scoring rules](docs/protocol.md) and [model card](docs/model-card.md) document what the tests cover.

## License

The [KhusKhus models](MODEL_LICENSE.md) use **CC BY-SA 4.0**. The [code](LICENSE) uses **Apache 2.0**. See [NOTICE](NOTICE) for upstream credits and changes. The release includes the trained models, code and aggregate scores. Training audio, source transcripts and individual predictions stay out of both repositories.
