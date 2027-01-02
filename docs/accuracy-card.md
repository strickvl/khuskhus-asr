---
license: cc-by-sa-4.0
language:
- ne
base_model: hf-audio/omniasr-llm-7b-v2
tags:
- nepali
- automatic-speech-recognition
- rescoring
---

# KhusKhus for OmniASR

**For short clips of Nepali read aloud.** The GPU transcript selector reduced word error from **18.15% to 17.74%** on all 726 Nepali FLEURS test recordings. It still scored 85.65% on telephone calls and often repeated phrases. For interviews, try the [compact CPU scorer](https://github.com/strickvl/khuskhus-asr/blob/main/docs/interviews.md). For live previews, see the [fast CPU decoder](https://github.com/strickvl/khuskhus-asr/blob/main/docs/fast.md).

The selector chooses among transcripts proposed by [OmniASR 7B v2](https://huggingface.co/hf-audio/omniasr-llm-7b-v2/tree/fb443900ac5b6eb2596459d3499657eb28690801). Its seven KhusKhus model files total **92.53 MiB**. You also need OmniASR and a separate [IndicConformer export](https://huggingface.co/OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-ne-onnx/tree/5b29dcf7cf27dfc6dbd2e5d2f72583cb9001ddb6). Both speech models keep their original weights.

## Run locally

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

After both downloads, set these variables in each new shell to transcribe offline. Use a free 24 GiB GPU for the regular command. Replace `recording.wav` with a complete utterance of at most 40 seconds.

```bash
export HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv-selector/bin/python scripts/transcribe_selector.py --json recording.wav
```

Each JSON line gives the text, candidate count and whether the second acoustic check contributed. Review the audio if `repeated_phrase` is true. The decoder keeps the full text, including repetitions. It rejects files shorter than 25 milliseconds. Very short fragments can still fail, as can a search with no finished candidates. Check the exit status before accepting a batch. There are no speaker labels or timestamps.

For less GPU memory, use this command with the same environment.

```bash
.venv-selector/bin/python scripts/transcribe_low_memory.py --stats --json recording.wav
```

In a [batch test on two RTX 4090s](https://github.com/strickvl/khuskhus-asr/blob/main/docs/selector.md#full-command-measurements), the regular runner with CUDA graphs processed 137 minutes of speech in 16m 50s. The lower-memory runner took 18m 07s. Both reproduced all 726 transcripts exactly. The highest samples for a single GPU process were 23.50 GiB and 10.82 GiB respectively. The second version needs substantial system RAM. We have not tested it on a 12 GiB card.

To reproduce the **original 18.15% decoder** with this installation, use the following command. It needs only the five original KhusKhus files (30.91 MiB) and OmniASR.

```bash
.venv-selector/bin/python scripts/accurate.py --settings models/khuskhus-accuracy/settings.json \
  --tokenizer models/khuskhus-accuracy/bpe.model recording.wav
```

## What changes in the decoder

1. OmniASR proposes up to eight transcripts at each of three playback speeds. A Nepali character model guides the normal-speed search. The decoder groups completed alternatives by normalized text and combines their probabilities across speeds.
2. The original GPU decoder ranks these alternatives with a second Nepali text model, a length adjustment and the recognition score.
3. The selector checks how well each alternative fits the sound using IndicConformer. It omits this check for the whole clip when any candidate cannot be represented, which happened on 114 of 726 FLEURS clips.
4. Two copies of the text models measure how well each alternative matches the style of read Nepali. The selector combines the score changes with the acoustic check and the original score, then returns one complete alternative. It cannot recover words missing from every candidate.

We trained the original text models on filtered [IndicCorpV2 Nepali](https://huggingface.co/datasets/ai4bharat/IndicCorpV2). We excluded evaluation prompts and long matching spans from the original development and test sets. The later code-switching evaluation received a separate exact-line check. We cannot rule out prior exposure in the base models.

We adapted the copies on 1,120 FLEURS training prompts mixed with original training text. We fitted the selector weights on 160 separate recordings and chose settings using 305 development clips. The [rule was frozen](https://github.com/strickvl/khuskhus-asr/blob/main/results/selector-frozen.json) before applying it to the test candidates. We already knew the original GPU scores.

## Evaluation

On all 726 [Nepali FLEURS test recordings](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ne_np), the selector made **2,375 word errors in 13,385 words**, down from 2,429. The [paired 95% interval](https://github.com/strickvl/khuskhus-asr/blob/main/results/selector-test.json) was 0.15 to 0.67 percentage points fewer errors across 343 prompts.

| Decoder | Word error rate | Character error rate |
|---|---:|---:|
| Unchanged OmniASR, greedy | 20.27% | 6.06% |
| Same three speeds and beam width without Nepali text models | 19.84% | 5.94% |
| Plus character model | 19.14% | 5.83% |
| Original GPU rescoring | 18.15% | 5.80% |
| GPU transcript selector | **17.74%** | **5.72%** |

On the [LTDI subset](https://github.com/strickvl/khuskhus-asr/blob/main/docs/ltdi.md), the original GPU system scored 17.36% and the selector **16.88%**, still 0.44 points above ElevenLabs Scribe v3's published 16.44%. The 334 clips overlap FLEURS and the scoring rules differ. Scribe's transcripts are private, so we cannot tell whether that gap is meaningful.

The scorer folds case, normalizes to NFC, maps Devanagari digits to ASCII, removes format controls and separates punctuation. It retains all letters and marks. Character error counts include spaces. The data consists of read speech, with every clip labeled male. The gain was concentrated on sentences without decimal digits or Latin letters. Check names, numbers, English words and mixed-language speech carefully.

### Other recordings

The same settings produced these [results](https://github.com/strickvl/khuskhus-asr/blob/main/docs/results.md#results-across-seven-test-sets). IndicVoices covers speakers in India. The two speaker holdouts are project splits. Earlier models may have seen some of that audio. The code-switched lectures use silver labels. Treat these comparisons as descriptive. All rates are percentages.

| Recording set | Clips | Original GPU WER | Selector WER | Selector CER |
|---|---:|---:|---:|---:|
| PVSpeech, two speakers | 50 | 12.77 | 12.50 | 3.27 |
| OpenSLR 43, women reading | 2,064 | 22.30 | 21.06 | 5.48 |
| OpenSLR 54, four reserved speakers | 1,105 | 30.81 | 26.50 | 8.40 |
| IndicVoices, 19 reserved speakers | 4,560 | 59.49 | 55.48 | 29.86 |
| NepTel v0.2, telephone | 78 | 99.96 | 85.65 | 60.58 |
| NepASR-Bench, mixed-language lectures | 300 | 62.23 | 60.62 | 47.53 |

**Repetition is a serious failure mode.** The same four consecutive words appeared at least five times, counting overlapping matches, on 14 of 78 [NepTel](https://huggingface.co/datasets/ampixa/neptel/tree/499a12dd6d3c2ef4e20f1c66c3a279828d4284b5/v0.2) outputs and 109 of 4,560 IndicVoices outputs. None of their references met this condition. We kept every output and all errors.

On IndicVoices conversations the selector reached 95.38% word error. On [NepASR-Bench](https://huggingface.co/datasets/DontHash/nepasr-bench) it preserved only 60 of the 2,365 Latin-script reference tokens under the v0 benchmark rules. Use a specialist for telephone speech or mixed Nepali and English.

## Distribution

The [Omnilingual ASR project](https://github.com/facebookresearch/omnilingual-asr), [Transformers conversion](https://huggingface.co/hf-audio/omniasr-llm-7b-v2) and [IndicConformer export](https://huggingface.co/OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-ne-onnx) have their own terms. The [KhusKhus model contributions](https://github.com/strickvl/khuskhus-asr/blob/main/MODEL_LICENSE.md) use CC BY-SA 4.0 and the [code](https://github.com/strickvl/khuskhus-asr/blob/main/LICENSE) uses Apache 2.0. See [NOTICE](https://github.com/strickvl/khuskhus-asr/blob/main/NOTICE) for credits. The package excludes the external speech models, recordings, transcripts and training corpus.
