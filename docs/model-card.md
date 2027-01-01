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

**Nepali speech to Devanagari text, offline on a CPU.** KhusKhus uses a 35 MiB TinyASR fine-tune. Start with file mode for interviews. For someone reading aloud, an optional Nepali text model can pick a better transcript from a list of alternatives.

[Code and training recipe](https://github.com/strickvl/khuskhus-asr) · [Test results](https://github.com/strickvl/khuskhus-asr/blob/main/docs/results.md) · [Speech weights](https://huggingface.co/strickvl/khuskhus-asr/resolve/main/models/khuskhus-ne.tzf.gz)

On all 726 Nepali FLEURS test recordings, word error fell from **32.66%** for the original TinyASR-ne to **23.80%** for KhusKhus. Rescoring brought it down to **20.85%**. This test covers read speech. For mixed Nepali and English, especially if you need English words written in Latin script, see the limitations below.

![Word error on Nepali FLEURS for compact recognizers. KhusKhus scored 23.80% in file mode and 20.85% with rescoring.](charts/compact.png)

The speech model is **35.27 MiB**, or **53.08 MiB** including the offline language files. Both modes also need a 2.10 MiB Silero voice detector downloaded at setup. These are file sizes. The decoder, audio and working buffers use additional memory.

## Run locally

The `.tzf.gz` file needs the TinyASR runtime. A standard Transformers pipeline cannot load this format. Use macOS or Linux with Bash, [uv](https://docs.astral.sh/uv/getting-started/installation/), [stable Rust with Cargo](https://rustup.rs/), Git, curl and gzip.

To get the full inference package, including the optional research files, use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). To download just the compact models, follow the [GitHub quickstart](https://github.com/strickvl/khuskhus-asr#transcribe-a-recording).

```sh
hf download strickvl/khuskhus-asr --local-dir khuskhus-asr
cd khuskhus-asr
bash scripts/setup.sh nbest
source .venv/bin/activate
python scripts/transcribe.py speech.wav
python scripts/transcribe.py --rescore models/khuskhus-ne-lm speech.wav
```

Replace `speech.wav` with your own recording. To verify the download, run `sha256sum -c SHA256SUMS` on Linux or `shasum -a 256 -c SHA256SUMS` on macOS. Setup downloads dependencies, the pinned Rust runtime and the Silero voice detector. The programs then work offline. The CLI loads each recording into memory, converts it to 16 kHz mono and prints one result per input. It leaves the recording unchanged.

- File mode can use surrounding speech to revise a transcript. It uses a beam width of four by default.
- Offline rescoring adds a trigram during decoding and a neural language model after decoding. Keep the matching model and language files together.
- For long files with pauses, try `--split-on-pauses` after the `nbest` setup. It makes a separate recognition pass on each side of a detected pause of at least 0.8 seconds. It keeps all the audio. The voice detector may miss a pause or split a sentence in the wrong place. With `--json`, check `segment_count` to see how many pieces it decoded.
- `python scripts/transcribe.py --mode stream --json speech.wav` replays a file through a live session in 320 ms chunks. It returns the final transcript, preview counts and the amount of audio needed for the first preview. The final pass can change earlier guesses.

## Where to use it

Try it for private drafts, search and personal notes. Check names, numbers, acronyms, word boundaries and passages that switch languages. Expect plain text with inconsistent punctuation and capitalization. The model does not identify speakers, translate, or certify the accuracy of a transcript. Review important content against the recording.

## Evaluation

We selected the weights and settings on 305 Nepali FLEURS development recordings, then evaluated the exported CPU decoder on **all 726 [Nepali FLEURS test recordings](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ne_np)**. These contain 13,385 words across 343 distinct prompts, including multiple readings. The source labels all 726 recordings male. This test measures read speech.

| CPU decoder | Word errors | Word error rate | Character error rate |
|---|---:|---:|---:|
| [TinyASR-ne](https://github.com/strickvl/khuskhus-asr/blob/main/docs/baselines.md#historical-checkpoint), file | 4,372 | 32.66% | 12.75% |
| KhusKhus, file | 3,185 | 23.80% | 7.92% |
| KhusKhus, stream final | 3,190 | 23.83% | 7.94% |
| TinyASR-ne, matched offline search | 3,755 | 28.05% | 11.57% |
| KhusKhus, offline rescoring | 2,791 | **20.85%** | **7.35%** |

Both offline runs used a beam of 32, up to 64 candidates, vocabulary-specific trigrams learned from the same text and the same neural text model. The change from TinyASR-ne to KhusKhus was −8.87 percentage points in file mode and −7.20 with offline scoring. The 95% paired bootstrap intervals were −9.91 to −7.86 and −8.27 to −6.21 respectively, using 10,000 draws grouped by prompt.

The Linux evaluation folds case, normalizes to NFC, maps Devanagari digits to ASCII, ignores format controls and separates punctuation. It retains letters, vowel marks, viramas and numbers. Character errors count Unicode code points including spaces. We count all insertions, substitutions and deletions. The offline result used each original file without splitting on pauses.

For the 193 clips containing a digit or Latin letter, offline word error was 25.33%, compared with 19.05% on the other 533. These are whole-clip scores. Review numbers and mixed-language material against the audio. The live decoder showed at least one preview for all 726 clips. The median first preview followed 1.28 seconds of audio. The result above scores the final transcript only.

### Other recordings

![Rescoring helped on the four read-speech tests. File mode performed better on IndicVoices, calls and mixed lectures.](charts/recordings.png)

The same frozen settings gave the following word error rates in percent. All recordings count, including empty outputs. Each offline column uses the matching decoder and text scoring setup for that speech model.

| Recording set | Clips | TinyASR-ne file | KhusKhus file | TinyASR-ne offline | KhusKhus offline |
|---|---:|---:|---:|---:|---:|
| PVSpeech, two speakers | 50 | 18.35 | 14.89 | 14.36 | 11.17 |
| OpenSLR 43, women reading | 2,064 | 24.15 | 21.69 | 20.93 | 19.79 |
| OpenSLR 54, four reserved speakers | 1,105 | 15.19 | 15.41 | 17.29 | 13.89 |
| IndicVoices, 19 reserved speakers | 4,560 | 17.74 | 18.35 | 21.60 | 19.97 |
| NepTel v0.2, telephone | 78 | 50.06 | 43.11 | 48.51 | 43.56 |
| NepASR-Bench, mixed-language lectures | 300 | 53.05 | 51.96 | 52.94 | 52.38 |

**Use file mode first for conversation.** On the conversational part of IndicVoices, word error rose from 22.31% to 25.45% with offline rescoring. The text model also hurt on the telephone and mixed-language sets. On the full IndicVoices test, file mode returned an empty transcript on 35 clips and offline mode on 108, usually very short clips. Check for omissions.

**Avoid this model when English words must stay in Latin script.** On the 300 NepASR-Bench lecture clips, neither compact mode emitted any Latin letters. Both matched zero of the 2,365 Latin-script tokens under the benchmark's v0 rules. This measure gives no credit for writing an English term phonetically in Devanagari. The model did produce Latin letters on some FLEURS recordings.

The [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) and [OpenSLR 54](https://www.openslr.org/54/) tests are project holdouts within larger collections. Our training excluded those speaker groups and matching prompts. The training histories of other systems may overlap. [OpenSLR 43](https://www.openslr.org/43/) contains women reading. [PVSpeech](https://huggingface.co/datasets/ampixa/pvspeech) and [NepTel](https://huggingface.co/datasets/ampixa/neptel) are small samples. The [NepASR-Bench](https://huggingface.co/datasets/DontHash/nepasr-bench) lecture transcripts are silver labels and may contain errors. We applied the same text rules as for FLEURS in every row.

## Speed and portability

![Median CPU throughput on a four-thread Apple M5 Pro benchmark. File mode reached 77.86× real time, rescoring 26.25× and live replay 4.89×.](charts/speed.png)

On an Apple M5 Pro with four decoder threads, file mode processed 77.86 seconds of audio per second, offline rescoring 26.25 and live replay 4.89. These are medians over six rounds on 20 short development clips (220.56 seconds). Timings include file reading and conversion after one warm-up clip. Live replay feeds the chunks as fast as possible. Longer recordings and other hardware can behave differently.

On the full test, macOS file WER was 23.77% and offline WER was 20.85%. Despite the same total word error count as Linux in offline mode, 65 of 726 normalized transcripts differed across the native builds.

## Model and training

We started from [Telegram's Bengali TinyASR checkpoint](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/checkpoints/float32/bn), replaced its vocabulary-dependent layers and trained a Nepali tokenizer with 1,536 local pieces and 32 shared entries. The recognizer is a Zapformer transducer that predicts tokens and their durations. We trained the new layers for 1,000 updates with the encoder frozen, then all layers for 9,600 updates. We continued for another 24,000 updates with more conversational speech. Each of the two full training stages ended by averaging the three checkpoints with the lowest development loss.

We then ran 2,716 small updates on 24,285 screened training examples, optimizing the probability of their reference transcripts. The selected export uses 192 training recordings to calibrate quantization. It contains 63.87 million model values across 570 tensors. About 93% of those values are 4-bit integers. Other layers use 8-bit integers or 32-bit floats. The four auxiliary training tensors are absent from this file.

The optional offline mode uses a trigram table during search and a 4.62 million parameter Transformer to rank up to 64 transcripts. It searches with a beam width of 32. The text model learns from filtered web text and then from a mixture of web text and 1,500 distinct FLEURS training prompts. The same speech model powers all compact modes.

The [separate GPU experiment](https://github.com/strickvl/khuskhus-asr/blob/main/docs/accuracy-card.md) uses the text models in `models/khuskhus-accuracy/` and a separate 31 GB download of OmniASR. It scored 18.15% WER on FLEURS but repeated phrases on phone calls. The compact recognizer needs none of these files.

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
