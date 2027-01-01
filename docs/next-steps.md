# What would it take to lead on Nepali speech recognition?

**The best near-term chance is read speech on a GPU.** The compact model is the one to use on a laptop. Improving it on conversations and mixed Nepali and English calls for different training data.

## What score would we have to beat?

On [LTDI’s one-hour Nepali comparison](ltdi.md#published-comparison), ElevenLabs Scribe v3 reported **16.44%** word error. Our [OmniASR system](accuracy-card.md) scored **17.36%** and the [compact model with rescoring](../README.md#transcribe-a-recording) scored **21.85%** with the same scoring rules. Across 5,871 reference words, beating that published number would take **55 fewer net word errors** on the GPU or **319 fewer** on the CPU. Every new error counts against the ones we fix.

This is a target for one test. LTDI uses 334 of the 726 FLEURS recordings, changes the text rules and caps errors per clip. The GPU score of [18.15% on all 726](results.md) belongs to a different comparison. LTDI keeps individual transcripts private, so we cannot tell whether the small lead for Scribe would hold up on another sample.

## Can we pick better transcripts?

Sometimes the recognizer has already found a better answer and the final scoring step picks the wrong one. We checked how often this happened on **305 development recordings**, separate from the test comparisons above. For each recording we used the reference transcript to find the alternative with the fewest word errors.

| System | Options per clip | Clips with a better option | Actual word errors | Errors with a perfect choice |
|---|---:|---:|---:|---:|
| [OmniASR with Nepali text models](../results/choice-gpu-dev.json) | Up to 24 | 143 | 912 | 691 |
| [Compact with rescoring](../results/choice-cpu-dev.json) | Up to 64 | 176 | 1,079 | 814 |

A perfect choice requires the answer key. The 221 and 265 avoidable errors measure what the existing lists contain. We cannot assume that a learned selector will recover them or that these savings will carry over to LTDI.

[Two simple rules](../results/ranking-probe-dev.json) failed to improve the GPU result. A weighted vote for the transcript closest to the other candidates made 918 errors. Favoring transcripts that agreed with the compact model made 917. Both differences were small enough to be consistent with chance. Our earlier [speech fine-tuning experiments](development.md#larger-recognizer) also failed to improve development word error.

## The next experiment

1. **Collect alternatives on separate training audio.** Start with a few hundred verified recordings from speakers and prompts held out of model fitting. Keep the final evaluation recordings out of this process. Check that the lists contain better answers often enough to justify a larger run. The base recognizer may already know much of the FLEURS training split.
2. **Train a small model to choose between two candidates.** Give it the speech score, text scores, agreement across playback speeds, length, repeated phrases and number or script differences. Teach it which of the two transcripts made fewer errors. At inference it sees only the candidates and their scores. Compare it with the existing selector on separate development speakers, including the cost in time and memory.
3. **Run a fresh comparison.** Freeze the model, text rules and primary test before seeing the answers. Compare with current commercial systems and the [checkpoints we could not access](baselines.md#coverage-limits) on the same permitted audio. Preserve per-clip scores and resample matched prompts or speakers together. Report a lead only for the task tested, with a confidence interval for the difference and the model versions.

## Where a better selector falls short

On the 67 development clips containing digits or Latin letters, the compact decoder offered an exact match only **three times**. A selector cannot add a missing word. The [mixed-language test](results.md#mixed-nepali-and-english) also exposed a specific problem with English spelling. We need training recordings with verified Latin-script English, names and numbers, and we need to score those words separately.

For calls and interviews, collect licensed, speaker-diverse spontaneous speech from Nepal, including real telephone channels. Keep entire speakers and conversations together when splitting the data. Test for repeated phrases, missing speech and empty outputs alongside word error. The GPU system [repeated phrases on 27 of 78 telephone clips](accuracy-card.md#evaluation). A read-speech win would leave that problem open.

## Reproduce the development analysis

These commands use the original development candidate lists and predictions from the [training recipe](training.md). The public release contains aggregate results. It excludes the individual transcripts.

```bash
python scripts/choice_analysis.py data/nbest/ref-act-f15-32 data/preds/refact-tfsa-ort
python scripts/choice_analysis.py data/nbest/omni-native40-3x8 data/preds/omni-native40-3x8-tf-small-full
python scripts/ranking_probe.py
```
