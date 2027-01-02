---
license: cc-by-sa-4.0
base_model: TelegramMessenger/TinyASR
base_model_relation: finetune
library_name: tinyasr
inference: false
language:
- ne
pipeline_tag: automatic-speech-recognition
tags:
- nepali
- speech-recognition
- tinyasr
- int4
- zapformer
- on-device
- streaming
datasets:
- google/fleurs
- ai4bharat/IndicVoices
- kiranpantha/no-filter-raw-NepaliParliamentDSv2
- ai4bharat/IndicCorpV2
---

# KhusKhus (खुसखुस)

**Transcribe Nepali on your laptop.** KhusKhus turns speech into Devanagari text using a **35 MiB** speech model. After setup, the CPU tools work offline. Recordings stay on your machine.

[GitHub](https://github.com/strickvl/khuskhus-asr) · [Speech weights](https://huggingface.co/strickvl/khuskhus-asr/resolve/main/models/khuskhus-ne.tzf.gz) · [Full evaluation](https://github.com/strickvl/khuskhus-asr/blob/main/docs/results.md) · [Training recipe](https://github.com/strickvl/khuskhus-asr/blob/main/docs/training.md)

| Choose this for | Model files | Measured result |
|---|---:|---|
| A quick draft on a CPU | 35.27 MiB | 20 short recordings in 1.53 seconds on an M5 Pro |
| [Interviews](https://github.com/strickvl/khuskhus-asr/blob/main/docs/interviews.md) | 44.35 MiB | 17.47% word error on 4,560 IndicVoices clips from India |
| Reading aloud | 53.08 MiB | 20.85% word error on 726 Nepali FLEURS clips |
| [Short read speech on an NVIDIA GPU](https://github.com/strickvl/khuskhus-asr/blob/main/docs/accuracy-card.md) | 92.53 MiB plus two external speech models | 17.74% word error on the same FLEURS clips |

The first three modes share the same speech weights. Each CPU setup also needs a 2.10 MiB voice detector. The GPU system uses OmniASR and IndicConformer. Its setup requires a separate download of roughly 31 GB for OmniASR alone. File sizes exclude the runtime and working memory.

## Run locally

Use macOS or Linux with Bash, [uv](https://docs.astral.sh/uv/getting-started/installation/), [stable Rust with Cargo](https://rustup.rs/), Git, curl and gzip. The `.tzf.gz` speech weights need the TinyASR runtime. A standard Transformers pipeline cannot load them.

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) for the complete package. For just the CPU files, use the [GitHub quickstart](https://github.com/strickvl/khuskhus-asr#transcribe-a-recording).

```bash
hf download strickvl/khuskhus-asr --local-dir khuskhus-asr
cd khuskhus-asr
bash scripts/setup_fast.sh
.venv/bin/python scripts/transcribe_fast.py recording.m4a
```

Replace `recording.m4a` with your own file. The command reads the recording into memory, converts it to 16 kHz mono and prints one transcript per input. It leaves the recording unchanged. Setup builds the decoder for your CPU and downloads its dependencies and the Silero voice detector. To check the package, run `sha256sum -c SHA256SUMS` on Linux or `shasum -a 256 -c SHA256SUMS` on macOS.

**For a second pass**, choose the text model that fits the recording. The first command is for interviews. The second is for reading aloud. Both choose from up to 64 transcripts.

```bash
.venv/bin/python scripts/transcribe_fast.py --rescore models/khuskhus-ne-spoken interview.m4a
.venv/bin/python scripts/transcribe_fast.py --rescore models/khuskhus-ne-lm reading.wav
```

**For word timestamps**, use the standalone command with a 16 kHz mono WAV or FLAC file. It includes the speech model and voice detector. It uses four CPU threads by default and accepts `--threads 1` through `--threads 16`.

```bash
tools/fast/native/khuskhus --json recording.wav
```

For longer recordings with natural pauses, try `--split-on-pauses` with the Python command. Check the boundaries because a pause can split a sentence. For [live drafts](https://github.com/strickvl/khuskhus-asr/blob/main/docs/fast.md#see-words-as-you-speak), run `.venv/bin/python scripts/transcribe_live.py recording.wav`. Let the final text replace earlier guesses.

## Where to use it

Try it for private drafts, search and personal notes. Check names, numbers, acronyms, word boundaries and passages that switch languages. Expect plain text with inconsistent punctuation and capitalization. The model does not identify speakers, translate, or certify the accuracy of a transcript. Review important content against the recording.

## Evaluation

We selected the original compact weights and settings on 305 Nepali FLEURS development recordings. We then evaluated the exported CPU decoder on **all 726 [Nepali FLEURS test recordings](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ne_np)**. These contain 13,385 words across 343 distinct prompts, including multiple readings. The source labels all 726 recordings male. This test measures read speech.

Word error rate (WER) counts missing, extra and incorrect words per 100 reference words. Lower is better. KhusKhus made **27% fewer word errors** than TinyASR-ne at almost the same size.

![KhusKhus scored 23.80% at 35.27 MiB and 20.85% with the reading model at 53.08 MiB. TinyASR-ne scored 32.66% and 28.05% respectively.](charts/compact.png)

| CPU decoder | Word errors | Word error rate | Character error rate |
|---|---:|---:|---:|
| [TinyASR-ne](https://github.com/strickvl/khuskhus-asr/blob/main/docs/baselines.md#historical-checkpoint), file | 4,372 | 32.66% | 12.75% |
| KhusKhus, file | 3,185 | 23.80% | 7.92% |
| KhusKhus, original stream final | 3,190 | 23.83% | 7.94% |
| TinyASR-ne, matched offline search | 3,755 | 28.05% | 11.57% |
| KhusKhus, reading model | 2,791 | **20.85%** | **7.35%** |

The two read-speech rescoring runs used a beam of 32, up to 64 candidates, vocabulary-specific trigrams learned from the same text and the same neural text model. The change from TinyASR-ne to KhusKhus was −8.87 percentage points in file mode and −7.20 with offline scoring. The 95% paired bootstrap intervals were −9.91 to −7.86 and −8.27 to −6.21 respectively, using 10,000 draws grouped by prompt.

The Linux evaluation folds case, normalizes to NFC, maps Devanagari digits to ASCII, ignores format controls and separates punctuation. It retains letters, vowel marks, viramas and numbers. Character errors count Unicode code points including spaces. We count all insertions, substitutions and deletions. The offline result used each original file without splitting on pauses.

For the 193 clips containing a digit or Latin letter, the reading model’s WER was 25.33%, compared with 19.05% on the other 533. These are whole-clip scores. Review numbers and mixed-language material against the audio.

### Other recordings

**Use the interview model for short stretches of spontaneous speech.** It saved 546 word errors on 4,560 IndicVoices clips, reducing WER from 18.35% to **17.47%**. The reading model raised it to 19.97%. On conversation alone, the three results were 22.31% for file mode, 21.58% for interviews and 25.45% for reading. The 19 test speakers were all in India. Evidence is weaker for [long interviews](https://github.com/strickvl/khuskhus-asr/blob/main/docs/interviews.md#continuous-speech).

![The reading model helped most on FLEURS, PVSpeech and OpenSLR 54. The interview model helped most on OpenSLR 43 and IndicVoices. All three CPU modes struggled with phone calls, mixed-language lectures and podcasts.](charts/second-pass.png)

All recordings count, including empty transcripts. On IndicVoices, file mode returned an empty transcript on 35 clips, interview mode on 38 and the reading model on 108. Check for omissions on short clips.

**Avoid this model when English words must stay in Latin script.** On [10,214 Nepali-English podcast clips from Nepal](https://github.com/strickvl/khuskhus-asr/blob/main/docs/podcasts.md), all three modes scored near 61% WER. None matched any of the 46,800 Latin-script words exactly. This measure gives no credit for writing an English term phonetically in Devanagari. A separate bilingual TinyASR v3 benchmark scored 36% WER with the same decoder.

The [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) and [OpenSLR 54](https://www.openslr.org/54/) tests are project holdouts within larger collections. Our training excluded those speaker groups and matching prompts. The training histories of other systems may overlap. [OpenSLR 43](https://www.openslr.org/43/) contains women reading. [PVSpeech](https://huggingface.co/datasets/ampixa/pvspeech) and [NepTel](https://huggingface.co/datasets/ampixa/neptel) are small samples. The [NepASR-Bench](https://huggingface.co/datasets/DontHash/nepasr-bench) lecture transcripts are silver labels and may contain errors. See the [comparison protocol](https://github.com/strickvl/khuskhus-asr/blob/main/docs/protocol.md) for scoring rules and limitations.

## Speed and portability

![Time to transcribe 20 short recordings fell from 2.90 to 1.53 seconds on an Apple M5 Pro and from 3.06 to 1.66 seconds on a Ryzen 9 7950X. Both second passes also ran faster.](charts/fast.png)

We measured eight warm runs on four CPU threads, including file reading and conversion. The 20 recordings contained 220.56 seconds of speech. The medians above describe a batch of short files. For longer audio, see [measurements on real interviews](https://github.com/strickvl/khuskhus-asr/blob/main/docs/fast.md#how-much-time-do-you-save-on-a-real-interview). The live decoder needed a median 1.42 seconds of audio for its first draft on the development recordings.

On each machine the fast decoder reproduced the original file and reading transcripts on all 1,031 development and test recordings. Results can vary between CPUs. On the full test, macOS file WER was 23.77% and reading WER was 20.85%. Despite the same total word error count as Linux with the reading model, 65 of 726 normalized transcripts differed across the native builds.

## GPU transcript selector

On the same 726 FLEURS clips, the [GPU selector](https://github.com/strickvl/khuskhus-asr/blob/main/docs/selector.md) reduced WER from 18.15% to **17.74%**. It saved 54 errors by choosing among OmniASR transcripts using Nepali text models and a second check against the audio. Telephone WER was 85.65%, with frequent repetitions.

On [LTDI’s one-hour comparison](https://github.com/strickvl/khuskhus-asr/blob/main/docs/ltdi.md), the selector scored 16.88% against 16.44% for ElevenLabs Scribe v3. LTDI uses 334 of those same recordings and scores them differently.

The download includes the selector’s text models in `models/khuskhus-accuracy/` and `data/selector/`. Follow the [GPU installation guide](https://github.com/strickvl/khuskhus-asr/blob/main/docs/accuracy-card.md#run-locally) for the external speech models, Linux requirements and lower-memory command. The CPU recognizer runs independently of these files.

## Model and training

We started from [Telegram's Bengali TinyASR checkpoint](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/checkpoints/float32/bn), replaced its vocabulary-dependent layers and trained a Nepali tokenizer with 1,536 local pieces and 32 shared entries. The recognizer is a Zapformer transducer that predicts tokens and their durations. We trained the new layers for 1,000 updates with the encoder frozen, then all layers for 9,600 updates. We continued for another 24,000 updates with more conversational speech. Each of the two full training stages ended by averaging the three checkpoints with the lowest development loss.

We then ran 2,716 small updates on 24,285 screened training examples, optimizing the probability of their reference transcripts. The selected export uses 192 training recordings to calibrate quantization. It contains 63.87 million model values across 570 tensors. About 93% of those values are 4-bit integers. Other layers use 8-bit integers or 32-bit floats. The four auxiliary training tensors are absent from this file.

The reading model uses a trigram table during search and a 4.62 million parameter Transformer to rank up to 64 transcripts. It searches with a beam width of 32. The text model learns from filtered web text and then from a mixture of web text and 1,500 distinct FLEURS training prompts.

The [interview scorer](https://github.com/strickvl/khuskhus-asr/blob/main/docs/interviews.md) learned from 167,118 transcribed IndicVoices training clips. Its search omits the trigram table. We calibrated the settings on seven connected groups of development speakers and checked them on seven other groups before scoring the test speakers. The measurement combines both changes to search and text scoring.

## Data

The full training pool contains 360,933 recordings or segments totaling 577.12 hours after screening. Training samples the four sources at different rates. In the 24,000-update stage the optimizer saw 359,395 distinct examples, covering 569.95 hours before repeats and speed changes. The final update reuses a subset of the same pool.

| Speech source | Hours available | Publisher's license |
|---|---:|---|
| [Google FLEURS, Nepali train](https://huggingface.co/datasets/google/fleurs) | 11.145 | CC BY 4.0 |
| [OpenSLR 54](https://www.openslr.org/54/) | 146.494 | CC BY-SA 4.0 |
| [Nepali Parliament DS v2, Kiran Pantha](https://huggingface.co/datasets/kiranpantha/no-filter-raw-NepaliParliamentDSv2) | 30.227 | CC BY 4.0 |
| [IndicVoices, AI4Bharat](https://huggingface.co/datasets/ai4bharat/IndicVoices) | 389.249 | CC BY 4.0 |

The Parliament filter used agreement with the historical TinyASR-ne by [siddarthan007](https://huggingface.co/siddarthan007). It kept the source transcription or rejected the example. IndicVoices contains Nepali recorded in India. It cannot establish coverage of the regional varieties spoken across Nepal.

The language model uses [AI4Bharat IndicCorpV2](https://huggingface.co/datasets/ai4bharat/IndicCorpV2), listed by the publisher as CC0. The filtered collection contains 46.2 million sentences. The filter removes duplicate sentences and paragraphs matching evaluation prompts or longer shared spans. The speech audit excludes matching recording IDs, exact PCM digests and complete normalized evaluation prompts from the adaptation data. These checks cannot identify all near-duplicates or establish what earlier model developers used.

## Attribution and distribution

The [KhusKhus models](https://github.com/strickvl/khuskhus-asr/blob/main/MODEL_LICENSE.md) use **CC BY-SA 4.0**. The [code](https://github.com/strickvl/khuskhus-asr/blob/main/LICENSE) uses **Apache 2.0**. See [NOTICE](https://github.com/strickvl/khuskhus-asr/blob/main/NOTICE) for upstream credits, changes and source terms. The package excludes training recordings, raw text corpora and individual benchmark outputs.
