# Nepali speech recognition on LTDI's 60-minute subset

This secondary evaluation compares frozen model predictions with the Language Technology Development Index (LTDI) results for commercial and open recognizers. Use the [full 726-clip protocol](protocol.md) for the project's headline scores. The subset contains test recordings, so it must stay out of checkpoint selection, decoder tuning and normalization changes.

## Run locally

From the project root, pass one or more directory names under `data/preds/`. Use the Python 3.12 environment with RapidFuzz from `requirements/runtime.txt`.

```sh
python scripts/ltdi.py MODEL1 MODEL2 --out results/ltdi.json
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

We reused the [complete FLEURS predictions](../results/test_fleurs.json) and verified that the [LTDI report](../results/ltdi.json) used exactly the same files. No audio left the evaluation machine for this comparison. All error rates below are percentages. The half-width is in percentage points.

| Decoder | WER | 95% half-width | CER | Digit-free WER | Uncapped WER | Clips capped |
|---|---:|---:|---:|---:|---:|---:|
| GPU system, final | 17.36 | 1.34 | 5.46 | 16.49 | 17.36 | 0 |
| GPU system, first pass | 18.05 | 1.35 | 5.38 | 17.56 | 18.05 | 0 |
| OmniASR, matched search | 18.82 | 1.35 | 5.63 | 18.58 | 18.82 | 0 |
| OmniASR 7B v2, Transformers greedy | 19.49 | 1.44 | 5.81 | 18.93 | 19.49 | 0 |
| OmniASR 7B v2, Fairseq2 | 19.67 | 1.44 | 5.79 | 18.96 | 19.67 | 0 |
| KhusKhus, offline rescoring | 21.85 | 1.53 | 7.89 | 19.53 | 21.87 | 1 |
| Indic Canary, Nepali INT8 | 21.89 | 1.72 | 8.47 | 17.62 | 21.97 | 2 |
| KhusKhus, file | 24.89 | 1.52 | 8.53 | 22.91 | 24.90 | 1 |
| KhusKhus, live final | 24.95 | 1.56 | 8.54 | 23.00 | 24.97 | 1 |
| TinyASR-ne, offline rescoring | 28.43 | 1.97 | 12.41 | 25.24 | 28.53 | 2 |
| TinyASR-ne, file | 32.84 | 2.02 | 13.60 | 29.63 | 32.99 | 2 |

The 334 clips contain **5,871 scored words** after LTDI normalization. Each of these three rounded scores maps to one possible integer edit count. Scribe v3’s 16.44% implies 965 errors, the GPU result implies 1,019 and the rescored CPU result implies 1,283. Reaching 964 errors would put either system just ahead at 16.42%. That means saving 55 or 319 net errors respectively. These are point estimates. [The next experiments](next-steps.md) use separate development recordings.

The GPU system's 17.36% WER is 0.92 points above Scribe v3 and 0.68 below Saaras v4 on this protocol. On the 262 references with no digits, Scribe v3 reported 15.74% and our GPU system scored 16.49%. The published Scribe results and our GPU results both had zero clips affected by the word cap. Neither comparison establishes a statistically reliable ordering.

The compact offline system's score was close to Indic Canary INT8 on all 334 clips. On references without digits the compact system scored 19.53%, versus 17.62% for Canary. Removing those recordings also changes the words, speakers and subject matter in the sample. This diagnostic cannot isolate the effect of digit conventions.
