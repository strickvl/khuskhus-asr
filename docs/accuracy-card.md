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

**For experiments on read speech. Avoid telephone calls.** The system reached 18.15% word error on Nepali FLEURS but 99.96% on NepTel v0.2. It can repeat a short phrase many times, even when it reports a completed transcript. Review the audio before relying on any output.

This research system transcribes short Nepali recordings on an NVIDIA GPU. It uses two Nepali text models, their tokenizers, the selected settings and Python decoder code. The text files and weights total **30.91 MiB**. The recognizer needs a separate download of [OmniASR 7B v2](https://huggingface.co/hf-audio/omniasr-llm-7b-v2/tree/fb443900ac5b6eb2596459d3499657eb28690801), about 31 GB. Its speech weights are unchanged. The [compact CPU model](https://huggingface.co/strickvl/khuskhus-asr) runs independently.

## Run locally

Use Linux x86-64, Python 3.12, uv, a CUDA 12.8 compatible driver and one free 24 GiB GPU. We tested on an RTX 4090. Allow space in system memory for encoder layers during search and on disk for both the base model and dependencies.

Start in the root of a fresh Git checkout. If you already ran `hf download strickvl/khuskhus-asr --local-dir khuskhus-asr`, enter that folder instead and skip the first three commands. The Hub download already includes the research text models.

```sh
git clone https://github.com/strickvl/khuskhus-asr.git
cd khuskhus-asr
uv run --no-project --python 3.12 scripts/download.py khuskhus-gpu
uv venv --python 3.12 .venv-gpu
source .venv-gpu/bin/activate
uv pip install --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements/accuracy.txt
uv pip check
hf download hf-audio/omniasr-llm-7b-v2 \
  --revision fb443900ac5b6eb2596459d3499657eb28690801 --local-dir data/raw/omni-hf
sha256sum -c configs/omni.sha256
```

If you have the exact base files elsewhere, skip the last two commands and pass `--base /path/to/omni-hf` to the decoder below. The CLI verifies the base files and text checkpoints. It uses only local files for transcription. It prints one line per input in order.

```sh
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python scripts/accurate.py --settings models/khuskhus-accuracy/settings.json \
  --tokenizer models/khuskhus-accuracy/bpe.model recording.wav
```

Use a complete file between 25 milliseconds and 40 seconds. The command converts it to 16 kHz mono. It rejects longer inputs and stops if the decoder cannot finish any candidate within 768 tokens. It provides no live previews, speaker labels or timestamps.

## What changes in the decoder

1. OmniASR searches for eight transcripts at each of three playback speeds. Only the normal speed uses a character Transformer during decoding. The slow version stays within 40 seconds.
2. The decoder groups complete transcripts by normalized text and combines their probabilities across speeds. A speed that produces no completed candidate contributes no vote.
3. A second Transformer scores the candidate texts on the CPU. The program combines that score with the speech recognizer's score and a length adjustment, then returns one transcript.

We trained both text models on filtered [IndicCorpV2 Nepali](https://huggingface.co/datasets/ai4bharat/IndicCorpV2) and chose the search and scoring settings on 305 Nepali FLEURS development recordings. The training filter excluded evaluation prompts and long matching spans from the original development and test sets. The code-switching evaluation was added later and checked for exact full lines separately. The available training history cannot rule out prior exposure in the base model.

## Evaluation

On all 726 [Nepali FLEURS test recordings](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ne_np), the final system made **2,429 word errors in 13,385 words**. The same search without the Nepali text models made 2,656. The difference in word error rate was −1.70 percentage points, with a 95% paired bootstrap interval from −2.28 to −1.13 across 343 prompts.

| Decoder | Word error rate | Character error rate |
|---|---:|---:|
| Unchanged OmniASR, greedy | 20.27% | 6.06% |
| Same three speeds and beam width without Nepali text models | 19.84% | 5.94% |
| Plus character model | 19.14% | 5.83% |
| Plus character model and final text scoring | **18.15%** | **5.80%** |

The scorer folds case, normalizes to NFC, maps Devanagari digits to ASCII, removes format controls and separates punctuation. It retains all letters and marks. Character error counts include spaces. The data consists of read speech, with every clip labeled male. The gain was concentrated on sentences without decimal digits or Latin letters. Check names, numbers, English words and mixed-language speech carefully.

### Other recordings

We kept the same settings for these six sets. The matched search uses the same three speeds, beam width and voting rule without either Nepali text model. The speech in IndicVoices was recorded in India. The two speaker holdouts are project splits. Earlier models may have seen some of that audio. The code-switched lectures use silver labels. Treat these comparisons as descriptive.

| Recording set | Clips | Greedy WER | Matched search WER | Final WER | Final CER |
|---|---:|---:|---:|---:|---:|
| PVSpeech, two speakers | 50 | 23.40 | 20.74 | 12.77 | 3.60 |
| OpenSLR 43, women reading | 2,064 | 26.99 | 26.81 | 22.30 | 5.96 |
| OpenSLR 54, four reserved speakers | 1,105 | 47.89 | 44.15 | 30.81 | 9.89 |
| IndicVoices, 19 reserved speakers | 4,560 | 60.46 | 66.67 | 59.49 | 34.07 |
| NepTel v0.2, telephone | 78 | 74.82 | 98.04 | 99.96 | 77.75 |
| NepASR-Bench, mixed-language lectures | 300 | 65.81 | 64.13 | 62.23 | 50.28 |

**Repetition is a serious failure mode.** We checked for any sequence of four consecutive words recurring at least five times within one transcript, counting overlapping matches. This happened in 27 of 78 final outputs on [NepTel](https://huggingface.co/datasets/ampixa/neptel/tree/499a12dd6d3c2ef4e20f1c66c3a279828d4284b5/v0.2) and 159 of 4,560 on IndicVoices. None of their references met this condition. The diagnostic was added after scoring. We kept every output and all errors.

Word error on the conversation portion of IndicVoices reached 100.89%. Insertions count even when the answer is longer than the reference. On [NepASR-Bench](https://huggingface.co/datasets/DontHash/nepasr-bench), the final model preserved 57 of the 2,365 Latin-script reference tokens under the v0 benchmark rules. Use a specialist for telephone speech or mixed Nepali and English.

## Distribution

The [Omnilingual ASR project](https://github.com/facebookresearch/omnilingual-asr) and the [Transformers conversion](https://huggingface.co/hf-audio/omniasr-llm-7b-v2) provide the separate speech model under their own terms. The [KhusKhus text models](https://github.com/strickvl/khuskhus-asr/blob/main/MODEL_LICENSE.md) use CC BY-SA 4.0 and the [code](https://github.com/strickvl/khuskhus-asr/blob/main/LICENSE) uses Apache 2.0. See [NOTICE](https://github.com/strickvl/khuskhus-asr/blob/main/NOTICE) for credits. The package excludes the OmniASR base, recordings, transcripts and training corpus.
