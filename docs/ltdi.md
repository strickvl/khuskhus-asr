# Nepali speech recognition on LTDI's 60-minute subset

**The GPU selector scored 16.88% word error rate (WER) on LTDI, down from 17.36% for the original GPU system.** The best published score in the [comparison below](#published-comparison) is 16.44% for ElevenLabs Scribe v3. That leaves a gap of 0.44 percentage points.

The Language Technology Development Index (LTDI) uses 334 of the same 726 Nepali FLEURS recordings with different scoring rules. On the [full test](results.md#full-fleurs-comparison), the selector scored 17.74% and the original GPU system scored 18.15%. The subset gives a comparison with commercial systems, but no independent replication. Keep these recordings out of checkpoint selection, decoder tuning and normalization changes.

## Run locally

This check needs the original test TSV and saved predictions. Neither comes with the model download. From the project root, use the Python 3.12 environment with RapidFuzz from `requirements/runtime.txt`. Pass one or more directory names under `data/preds/`.

```sh
python scripts/ltdi.py khuskhus-selector-v1 khuskhus-accuracy --out data/ltdi-replay.json
```

The script reads `data/raw/fleurs/test.tsv` and each model's existing `test_fleurs.jsonl`. It checks the TSV checksum and requires exactly one string hypothesis for every original recording ID, including empty hypotheses. The report records each predictions file's SHA-256. It reads no audio, runs no inference and makes no service calls.

## Protocol differences

The scorer implements the Nepali WER and CER calculations from [LTDI revision ca96f0c](https://github.com/sandyfritchie/ltdi-eval/tree/ca96f0c835c61dd04a67e273108ac48b8217d1d9), using the same [Google FLEURS revision](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ne_np) as the main evaluation.

| Choice | Project primary score | LTDI `cap60min_clipcap_nogloss` |
|---|---|---|
| Recordings | All 726 | First 334 in official TSV order. Each duration is rounded to milliseconds before summing. The clip crossing 3,600 seconds counts, bringing the total to 3,608.1 seconds. |
| Reference | Official `transcription` | `raw_transcription`, with parenthesized Latin-script glosses removed on seven clips. The scorer removes the first matching normalized substring from the hypothesis for each such gloss. |
| Normalization | NFC, case folding, Devanagari digits mapped to ASCII | NFKC, lowercase, NFC, distinct digit scripts. Both scorers retain vowel marks and viramas, remove format controls and separate punctuation. |
| Error counts | All edits count. CER includes spaces. | Cap each clip's word and character edits independently at its reference length, then divide summed errors by summed lengths. CER excludes spaces. |
| Uncertainty | Paired differences clustered by prompt | `ci95` is a WER half-width from 1,000 clip-level bootstrap draws with seed 42. Repeated readings of one prompt can land in different samples. |

The script checks counts against the [LTDI manifest](https://github.com/sandyfritchie/ltdi-eval/blob/ca96f0c835c61dd04a67e273108ac48b8217d1d9/manifests/asr_fleurs_test_spec.json) and published results. It also reports uncapped WER, the count of clips affected by the word cap and WER for the 262 references with no digits after gloss removal. See LTDI's [subset and scoring logic](https://github.com/sandyfritchie/ltdi-eval/blob/ca96f0c835c61dd04a67e273108ac48b8217d1d9/ltdi_eval/asr/score.py#L130-L223) and [text rules](https://github.com/sandyfritchie/ltdi-eval/blob/ca96f0c835c61dd04a67e273108ac48b8217d1d9/ltdi_eval/asr/normalise.py#L23-L127).

## Published comparison

LTDI reported the following results on 16 December 2026. Each link points to its Nepali record.

| LTDI system | WER (%) | 95% half-width (points) | CER (%) |
|---|---:|---:|---:|
| [ElevenLabs Scribe v3](https://github.com/sandyfritchie/ltdi-eval/blob/ca96f0c835c61dd04a67e273108ac48b8217d1d9/results/asr_elevenlabs_cap60min_clipcap_nogloss_scores.json#L1539-L1561) | 16.44 | 1.36 | 5.26 |
| [Sarvam Saaras v4](https://github.com/sandyfritchie/ltdi-eval/blob/ca96f0c835c61dd04a67e273108ac48b8217d1d9/results/asr_sarvam_cap60min_clipcap_nogloss_scores.json#L195-L217) | 18.04 | 1.42 | 5.52 |
| [Google Chirp 3](https://github.com/sandyfritchie/ltdi-eval/blob/ca96f0c835c61dd04a67e273108ac48b8217d1d9/results/asr_google_cap60min_clipcap_nogloss_scores.json#L1299-L1321) | 18.09 | 1.44 | 5.66 |
| [OmniASR LLM 7B v2](https://github.com/sandyfritchie/ltdi-eval/blob/ca96f0c835c61dd04a67e273108ac48b8217d1d9/results/asr_open_omnilingual_7b_v2_cap60min_clipcap_nogloss_scores.json#L1587-L1609) | 19.74 | 1.42 | 5.79 |

[LTDI keeps the transcripts private](https://github.com/sandyfritchie/ltdi-eval/blob/ca96f0c835c61dd04a67e273108ac48b8217d1d9/README.md#L13-L15). The published aggregates allow a descriptive comparison. We cannot verify per-clip outputs, recover paired confidence intervals against these providers, or establish that a small gap is meaningful. Model implementations, decoding settings and service versions can differ even under the same scorer. LTDI's [full-test OmniASR result of 20.52% WER](https://github.com/sandyfritchie/ltdi-eval/blob/ca96f0c835c61dd04a67e273108ac48b8217d1d9/results/asr_open_omnilingual_7b_v2_scores.json#L1323-L1340) uses all 726 clips without the clip cap or gloss removal.

## Results with the frozen models

We rescored the existing 726-clip predictions locally. The [original LTDI report](../results/ltdi.json) covers the [first comparison](../results/test_fleurs.json). The [protocol checks](../results/protocol-checks.json) add the GPU selector and the CPU interview scorer. The [selector report](../results/selector-test.json) gives the paired differences. All error rates below are percentages. The half-width is in percentage points.

| Decoder | WER | 95% half-width | CER | Digit-free WER | Uncapped WER | Clips capped |
|---|---:|---:|---:|---:|---:|---:|
| GPU transcript selector | **16.88** | 1.31 | 5.33 | 16.09 | 16.88 | 0 |
| Original GPU rescoring | 17.36 | 1.34 | 5.46 | 16.49 | 17.36 | 0 |
| GPU first pass | 18.05 | 1.35 | 5.38 | 17.56 | 18.05 | 0 |
| OmniASR, matched search | 18.82 | 1.35 | 5.63 | 18.58 | 18.82 | 0 |
| OmniASR 7B v2, Transformers greedy | 19.49 | 1.44 | 5.81 | 18.93 | 19.49 | 0 |
| OmniASR 7B v2, Fairseq2 | 19.67 | 1.44 | 5.79 | 18.96 | 19.67 | 0 |
| KhusKhus, read-speech rescoring | 21.85 | 1.53 | 7.89 | 19.53 | 21.87 | 1 |
| Indic Canary, Nepali INT8 | 21.89 | 1.72 | 8.47 | 17.62 | 21.97 | 2 |
| KhusKhus, interview rescoring | 23.20 | 1.61 | 8.39 | 21.27 | 23.22 | 1 |
| KhusKhus, file | 24.89 | 1.52 | 8.53 | 22.91 | 24.90 | 1 |
| KhusKhus, live final | 24.95 | 1.56 | 8.54 | 23.00 | 24.97 | 1 |
| TinyASR-ne, offline rescoring | 28.43 | 1.97 | 12.41 | 25.24 | 28.53 | 2 |
| TinyASR-ne, file | 32.84 | 2.02 | 13.60 | 29.63 | 32.99 | 2 |

The 334 clips contain **5,871 scored words** after LTDI normalization. The [selector](selector.md) made **991 errors**, down from 1,019 for the original GPU system. Resampling the 157 prompts together with their readings gave a 95% paired interval of 0.09 to 0.85 percentage points fewer errors across 10,000 draws. This answers a different question from the clip-level half-widths in the table.

Scribe v3's rounded 16.44% implies 965 errors on this denominator. Reaching 964 errors (16.42%) would take **27 more net corrections** for the selector or 319 for the compact read-speech scorer. Those counts describe the gap between point estimates. [Further experiments](next-steps.md) need separate development recordings.

The selector scored 1.16 points below Saaras v4 on this protocol. On the 262 references with no digits, Scribe v3 reported 15.74% and our selector scored 16.09%. Neither system had a clip affected by the word cap. Without Scribe's predictions we cannot tell whether the difference is statistically meaningful.

The compact read-speech scorer was close to Indic Canary INT8 on all 334 clips. On references without digits it scored 19.53%, versus 17.62% for Canary. Removing those recordings also changes the words, speakers and subject matter in the sample. This diagnostic cannot isolate the effect of digit conventions.
