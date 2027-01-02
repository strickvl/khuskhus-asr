# What would it take to lead on Nepali speech recognition?

**The [new transcript selector](selector.md) closed about half the gap on LTDI.** It made 991 word errors on the 334 Nepali clips, down from 1,019. Beating the published Scribe v3 score would take 27 more net corrections. The compact model remains the one to use on a laptop. Improving it on conversations and mixed Nepali and English calls for different training data.

## What score would we have to beat?

On [LTDI’s one-hour Nepali comparison](ltdi.md#published-comparison), ElevenLabs Scribe v3 reported **16.44%** word error. The same scoring rules give **17.36%** for the [original GPU release](accuracy-card.md), **16.88%** for the new selector and **21.85%** for the [compact model with rescoring](../README.md#transcribe-a-recording). Across 5,871 reference words the selector saved 28 of the 55 errors the original GPU system needed to fix to beat the published number. The compact model still needs 319 net corrections. Every new error counts against the ones we fix.

This is a target for one test. LTDI uses 334 of the 726 FLEURS recordings, changes the text rules and caps errors per clip. On the full FLEURS test with [our scoring rules](protocol.md), the GPU result went from [18.15%](results.md) to [17.74%](selector.md). LTDI keeps individual transcripts private, so we cannot tell whether the small lead for Scribe would hold up on another sample.

## Can we pick better transcripts?

Sometimes the recognizer has already found a better answer and the final scoring step picks the wrong one. We checked how often this happened on **305 development recordings**, separate from the test comparisons above. For each recording we used the reference transcript to find the alternative with the fewest word errors.

| System | Options per clip | Clips with a better option | Actual word errors | Errors with a perfect choice |
|---|---:|---:|---:|---:|
| [OmniASR with Nepali text models](../results/choice-gpu-dev.json) | Up to 24 | 143 | 912 | 691 |
| [Compact with rescoring](../results/choice-cpu-dev.json) | Up to 64 | 176 | 1,079 | 814 |

A perfect choice requires the answer key. The 221 and 265 avoidable errors measure what the existing lists contain. We cannot assume that a learned selector will recover them or that these savings will carry over to LTDI.

[Two simple rules](../results/ranking-probe-dev.json) failed to improve the GPU result. A weighted vote for the transcript closest to the other candidates made 918 errors. Favoring transcripts that agreed with the compact model made 917. Both differences were small enough to be consistent with chance. Our earlier [speech fine-tuning experiments](development.md#larger-recognizer) also failed to improve development word error.

## From a better selector to a fair comparison

The [chosen selector](selector.md#where-the-improvement-came-from) learned three weights from pairs of alternatives on 160 training recordings. An [overlap check](../scripts/selector_data.py) compared recording IDs, decoded audio and normalized prompts with nine evaluation sets. It found no exact matches. We used the 305 FLEURS development recordings to choose among variants, then froze the rule before scoring it on the existing tests. The selected rule made 898 development errors, 14 fewer than the release.

FLEURS does not provide speaker IDs here. We cannot confirm that the same people never appear in different splits. We also know little about earlier exposure during pretraining.

The strongest next comparison would use new recordings from speakers kept out of training and development. Freeze the model and text rules before opening the answers. [Changing how English names and loanwords are written](reference-styles.md) changed which recognizer had the lowest error on 586 readings. Run current commercial systems and the [checkpoints we could not access](baselines.md#coverage-limits) on the same permitted recordings. Keep per-clip scores so that a confidence interval for the difference can account for repeated speakers or prompts. Report a lead only for the task and model versions tested.

## Where a better selector falls short

On the 67 development clips containing digits or Latin letters, the compact decoder offered an exact match only **three times**. A selector cannot add a missing word. The [mixed-language test](results.md#mixed-nepali-and-english) also exposed a specific problem with English spelling. We need training recordings with verified Latin-script English, names and numbers, and we need to score those words separately.

The [matched training runs](compact-experiments.md) gave the current speech model another 16,800 updates each. Neither run improved word error. The new [interview mode](interviews.md) saved 546 word errors on IndicVoices in India. On [podcasts from Nepal](podcasts.md), nearly one word in three used Latin script and the same mode missed every one on an exact spelling check. Only 0.024% of the words in our speech training transcripts contained a Latin letter.

We checked [all 64 alternatives per podcast clip](podcasts.md#could-a-better-text-model-pick-the-right-english-words). Even choosing with the answer key could recover at most **two of the 46,800** Latin-script words in reading mode and **one** in interview mode. The speech vocabulary can spell at least 46,781 of them letter by letter. For immediate use, [TinyASR v3 in bilingual mode](podcasts.md#a-better-option-for-mixed-speech) worked better on those recordings.

We then [trained the compact recognizer on 2.54 hours of mixed speech](mixed-training.md) from three people, alongside the original Nepali material. On 625 recordings from a fourth speaker, correct Latin-script words increased from two to 1,259. The cost was high. On the regular FLEURS development set, the model made 180 more word errors, 134 on clips with no Latin letters in either answer or the reference.

The next experiment should test a **separate bilingual mode** on new speakers. Keep the current weights for Nepali reading. Use a larger variety of names and English words, then measure how often the recognizer gets spellings absent from the update. In the first trial it recovered only 42 of 487 such words. Reserve complete speakers and recordings before choosing how much mixed speech to use.

One lead is the [DOAI and ILPRL-KU collection](https://huggingface.co/datasets/DOAIxILPRL-KU/nepali-english-codeswitched). Its authors describe 10,000 mixed-language training clips and 300 separate evaluation clips. Access requires sharing Hugging Face account information. We have not requested access or used these recordings. Before training, verify permission to use the source audio, sample the English transcriptions and check for speakers, recordings and prompts shared with the evaluation sets.

For calls and interviews, collect licensed, speaker-diverse spontaneous speech from Nepal, including real telephone channels. Keep entire speakers and conversations together when splitting the data. Test for repeated phrases, missing speech and empty outputs alongside word error. On 78 telephone clips the [original GPU system](accuracy-card.md#evaluation) triggered 27 repetition warnings. The [new selector](selector.md#other-kinds-of-speech) triggered 14 and still made 85.65% word error. Use the compact file model for calls and check the text carefully.

## Reproduce the development analysis

These commands use the original development candidate lists and predictions from the [training recipe](training.md). The public release contains aggregate results. It excludes the individual transcripts.

```bash
python scripts/choice_analysis.py data/nbest/ref-act-f15-32 data/preds/refact-tfsa-ort
python scripts/choice_analysis.py data/nbest/omni-native40-3x8 data/preds/omni-native40-3x8-tf-small-full
python scripts/ranking_probe.py
```
