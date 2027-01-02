# Which spelling convention are we scoring?

**Changing only the reference transcripts changed which system scored best.** On 586 Nepali FLEURS recordings, the [GPU selector](selector.md) scored **16.83%** against our usual references. On the same recordings with an alternative answer key that spells many English words and names in Latin script, it scored **24.58%**. AI Lab's six-epoch SraVaani scored **23.42%** with that answer key.

For example, one transcription might use `फोन` and another `phone`. Both could describe the same sound. A word-for-word comparison rewards whichever spelling the reference uses. The alternative references also split off some Nepali suffixes, so the number of reference words changes.

## Same recordings, three answer keys

[AI Lab Pvt. Ltd.](https://huggingface.co/datasets/ailabpvtltd/nepali-english-codemix-asr-test-outputs/tree/04c18168d1ebd9daabc3af04fe3db091fccf0d6d) published predictions from seven recognizers and two versions of the FLEURS references. The adapted models target mixed Nepali and English. We scored their supplied predictions alongside the five existing KhusKhus outputs. We used the [same text rules](protocol.md) for all twelve rows. Lower word error is better.

| Recognizer | Project references | AI Lab original | AI Lab rewritten |
|---|---:|---:|---:|
| KhusKhus file | 23.09% | 23.06% | 29.50% |
| KhusKhus with reading model | 20.18% | 20.15% | 26.95% |
| KhusKhus with interview model | 21.93% | 21.91% | 28.52% |
| Original GPU release | 17.27% | 17.24% | 25.02% |
| GPU selector | **16.83%** | **16.80%** | 24.58% |
| SraVaani 1.0, original | 22.62% | 22.60% | 30.01% |
| SraVaani, adapted for 6 epochs | 31.11% | 31.09% | **23.42%** |
| SraVaani, adapted for 12 epochs | 31.44% | 31.43% | 24.02% |
| Whisper large-v3-turbo, original | 88.32% | 88.36% | 87.92% |
| Whisper large-v3-turbo, adapted | 36.91% | 36.90% | 29.02% |
| IndicConformer, original | 22.27% | 22.24% | 29.14% |
| IndicConformer, adapted | 32.20% | 32.21% | 26.41% |
| **Reference words** | **10,582** | **10,579** | **10,916** |

- **Project references** come from the standard FLEURS transcription field. Only the 586 matched recordings count here.
- **AI Lab original** differs from the project text on 96 recordings before normalization. After normalization, only three differ, all by a space.
- **AI Lab rewritten** changes 390 recordings. The [dataset authors](https://huggingface.co/datasets/ailabpvtltd/nepali-english-codemix-asr-test-outputs) say a language model rewrote the references and that their checks were automatic. These labels give a different spelling target. They do not establish which transcript people would prefer.

For the project references, the selector saved 47 errors compared with the original GPU system, a decrease of **0.44 percentage points**. The 95% paired interval was 0.18 to 0.73 points fewer errors across 10,000 resamples of the 275 prompts. The [full comparison](../results/reference-styles.json) includes the additional paired estimates. We report the lowest scores descriptively. We did not test every pair of systems for a statistically significant difference.

## What this comparison establishes

This subset reuses 586 of the 726 recordings in the main FLEURS test. Our manifest has 588 recordings without decimal digits. Two readings of one additional prompt are absent from AI Lab's table. We compared exactly the published subset. We did not select recordings by transcript or add the two missing predictions.

We [joined by filename](../scripts/compare_references.py) and verified the duration and each of the 103,807,680 audio samples. The external files matched after scaling the original float samples by 32,767 and truncating to signed 16-bit integers. We also verified the five original prediction files against their saved hashes. We ran no new recognizers and selected no parameters from this comparison.

The external predictions were already processed by their authors. Model settings and postprocessing differ across systems. Counting words on the supplied strings before applying our own text rules reproduced all 14 published FLEURS percentages to the reported one decimal place. We separately checked all word edit counts with the [independent distance function](../tests/audit_scores.py).

These recordings are read speech. Changing the answer key does not turn them into conversations or establish performance on [podcasts from Nepal](podcasts.md). The comparison measures sensitivity to writing conventions.

## Repeat the comparison

Use the [training environment](training.md#environment) with PyArrow 27.0.0, the official test manifest and audio, and the five predictions under `data/preds` from the [release](protocol.md), [selector](selector-replay.md) and [interview experiment](interviews.md). The Parquet file is roughly 209 MB. The pilot checks the first eight external recordings.

```bash
d=data/selector/ai-fleurs
mkdir -p "$d"
curl -fL 'https://huggingface.co/datasets/ailabpvtltd/nepali-english-codemix-asr-test-outputs/resolve/04c18168d1ebd9daabc3af04fe3db091fccf0d6d/data/fleurs.parquet' -o "$d/fleurs.parquet"
.venv/bin/python scripts/compare_references.py --pilot --out "$d/pilot.json"
.venv/bin/python scripts/compare_references.py --out "$d/report.json"
```

This comparison uses AI Lab's [published research outputs](https://huggingface.co/datasets/ailabpvtltd/nepali-english-codemix-asr-test-outputs) under CC BY-NC 4.0 and their version of the [FLEURS references](https://huggingface.co/datasets/google/fleurs) under CC BY 4.0. The local package includes only aggregate results for this comparison. We did not use any of the external predictions or rewritten labels to train a model.
