# A second pass for spoken Nepali

**On 4,560 Nepali clips from India, interview mode cut the word error rate from 18.35% to 17.47%.** That’s 546 fewer errors. The speech weights stayed the same. A wider search produced more candidate transcripts, and a small text model trained on spoken Nepali helped choose among them.

Use it for short interviews and spontaneous speech. The gains were less clear on [longer recordings](#continuous-speech). For a [podcast mixing Nepali and English](podcasts.md), expect to spend time correcting English words and names.

## Try it locally

From the root of the GitHub checkout or the complete Hugging Face package, run the [CPU setup](fast.md#set-up-once) once. It downloads the models if needed and builds both decoders. Replace `interview.m4a` with your own recording.

```bash
bash scripts/setup_fast.sh
.venv/bin/python scripts/transcribe_fast.py --rescore models/khuskhus-ne-spoken interview.m4a
```

The interview scorer adds **9.08 MiB** to the 35.27 MiB speech model. Together they take 44.35 MiB, plus the voice detector and runtime. All scoring runs offline on your computer.

If you already built the original `nbest` decoder in a GitHub checkout, you can add interview mode without building the faster commands.

```bash
.venv/bin/python scripts/download.py khuskhus-interview
.venv/bin/python scripts/transcribe.py --rescore models/khuskhus-ne-spoken interview.m4a
```

For a person reading a script, use `--rescore models/khuskhus-ne-lm`. For the quickest result, leave out `--rescore`. The two text models make different mistakes. You can try both without changing the speech weights. Each command reads the entire input into memory.

For a long interview, start with plain file mode. If there are natural pauses, try adding both `--rescore models/khuskhus-ne-spoken` and `--split-on-pauses`. We saw a small improvement from this combination on continuous stretches of speech, with considerable uncertainty. [See the longer recordings](#continuous-speech).

## Why a different text model?

The speech recognizer can offer more than one plausible sentence. A second model uses the surrounding words to help choose one. The reading model works well on [read speech](#does-it-help-on-other-recordings), but it often made the original interview transcriptions worse. On the development speakers reserved for the check below, the file decoder made 5,434 word errors. Adding the reading pass raised that to 5,906.

We started with the same general Nepali [text model](../scripts/language_model.py) used in the GPU system. We trained it on transcriptions of people speaking, including pauses, repetitions and the wording of interviews. It reads text alone. It never hears the audio. The [training recipe](../scripts/train_spoken.py) uses 180,162 screened IndicVoices training clips. After removing duplicate prompts, 167,118 went into training and 8,795 into text validation. We kept the third pass because it had the lowest validation loss, counting the original weights as pass zero.

The first search uses 32 beams and returns up to 64 transcripts. It skips the three-token language model that reading mode uses in its first search. The second pass adds 0.2 times the sum of the interview model's log probability and a bonus of one per text token. The result below measures this whole change, including the search. It cannot tell us how much of the gain comes from training alone.

## How we chose the settings

The [original release](protocol.md) used IndicVoices for evaluation after choosing its settings. This later experiment **uses part of the development set for calibration**. The speakers come from the Nepali portion of [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) in India.

We linked speakers who share a conversation, including indirect links. The 21 development speakers form 14 groups. A deterministic [split](../scripts/iv_compare.py) assigned seven groups to calibration and reserved the other seven for a check. No speaker, recording group, clip ID or identical audio crossed that boundary. These recordings were already part of earlier evaluations.

On the first 1,748 clips, the [selected settings](../results/spoken-choice.json) made 3,660 errors, 187 fewer than the file decoder. For comparison, the best settings with our read-speech model made 3,789 errors. A previous mix of text sources made 3,721. We compared the three models with and without the first-pass trigram. For each, the second-pass weights were 0, 0.05, 0.1, 0.2 through 0.6 in steps of 0.1, 0.8 and 1. We tried whole-number bonuses from 0 to 7, skipping redundant settings at zero weight.

We fixed the files and settings before scoring the reserved speakers. To qualify, the interview mode had to save at least 0.40 percentage points of word error, improve at least four groups, keep the character error rate within 0.10 points of file mode or better and avoid any increase in word error for either conversation or spontaneous monologue.

| Reserved development speech | Clips | File | Read-speech scorer | Interview scorer |
|---|---:|---:|---:|---:|
| Conversation | 519 | 20.76% | 23.35% | 20.33% |
| Reading | 244 | 11.15% | 11.93% | 10.01% |
| Spontaneous monologue | 1,342 | 16.28% | 17.50% | 15.41% |
| **All** | **2,105** | **16.80%** | **18.26%** | **16.00%** |

The interview scorer made **259 fewer errors** across 32,349 reference words. All seven speaker groups improved. The paired 95% interval was **0.51 to 1.21 percentage points fewer errors** when resampling the seven groups 10,000 times. Most of the saving came from monologues, which accounted for 207 of the 259 errors saved. Character error fell from 5.36% to 5.29%.

On a separate check using 305 Nepali FLEURS development recordings, the read-speech scorer was better. It made 1,079 errors, against 1,184 with the interview scorer and 1,233 in plain file mode.

## What happened on the test speakers?

The primary comparison used all 4,560 IndicVoices test clips. We ran one frozen interview mode after [eight speech training variants](compact-experiments.md) missed the development threshold. The file and read-speech results had already been published. The original [speech](../scripts/corpus.py) and [text](../scripts/filter_text.py) screening used test references to exclude overlapping training material. We used no test speakers to fit the interview model or choose its settings.

| IndicVoices test | Clips | File | Read-speech scorer | Interview scorer | Fewer errors than file |
|---|---:|---:|---:|---:|---:|
| Conversation | 1,466 | 22.31% | 25.45% | 21.58% | 101 |
| Reading | 437 | 13.03% | 13.45% | 11.11% | 74 |
| Spontaneous monologue | 2,657 | 17.57% | 18.83% | 16.74% | 371 |
| **All** | **4,560** | **18.35%** | **19.97%** | **17.47%** | **546** |

There were 61,836 reference words. Plain file mode made 11,347 errors. The wider search without the text model made 11,268, a saving of 79. Choosing a transcript with the interview scorer brought the count to 10,801, saving another 467. Compared with the read-speech mode, the total saving was 1,548 errors.

All seven connected groups improved, by 7 to 176 words each. The 95% paired interval was **0.73 to 1.03 percentage points fewer errors** when resampling the seven groups. Grouping by the 863 individual recordings instead gave 0.71 to 1.05 points. There were only 19 speakers, all in India. These intervals describe this sample. We cannot assume the same improvement for people in Nepal.

Overall character error fell from 6.73% to 6.60%. In conversation it rose slightly, by four character errors. The interview mode also returned **38 empty transcripts** compared with 35 in file mode and 108 with the read-speech scorer. We counted all of them. When we skipped the scorer's additional text normalization, word error fell from 18.79% to 17.90% against file mode. The [prepared labels](../scripts/prepare_iv.py) already exclude markup.

### Does it help on other recordings?

These six checks use the same fixed settings. They show why we offer a choice of text models. Lower word error is better.

| Test | Clips | File | Read-speech scorer | Interview scorer |
|---|---:|---:|---:|---:|
| FLEURS | 726 | 23.80% | **20.85%** | 22.61% |
| PVSpeech | 50 | 14.89% | **11.17%** | 14.89% |
| OpenSLR 43 | 2,064 | 21.69% | 19.79% | **19.43%** |
| OpenSLR 54 | 1,105 | 15.41% | **13.89%** | 14.37% |
| NepTel v0.2 | 78 | 43.11% | 43.56% | **42.39%** |
| NepASR-Bench | 300 | **51.96%** | 52.38% | 52.08% |

The speech model still struggles on calls and mixed-language speech. On NepTel the interview setting saved 19 word errors but increased character error from 21.72% to 22.06%. On the lectures it added ten word errors. For another mixed-language check, see [podcasts from Nepal](podcasts.md). These comparisons are descriptive. See [coverage and overlap](results.md#results-across-seven-test-sets).

## Continuous speech

A short clip removes what happened immediately before and after the speaker talked. We went back to the original audio and took **190 continuous stretches** without joining files or inserting silence. The [extraction script](../scripts/long_form_data.py) kept adjacent labels from the same person on one channel, with no missing label, at most two seconds between labels and at most 20 milliseconds of overlap. Each stretch lasted at least 45 seconds. We checked the audio and transcript for each constituent clip against the original development set.

We tested whether to start a new search at pauses. On 89 calibration intervals, leaving the recording alone made 2,572 errors. Splitting at pauses of 0.8 seconds made 2,576, shortening that to 0.32 seconds made 2,663, and aiming for quiet spots near 12-second intervals made 2,618. We kept whole-file mode and checked it against the existing 0.8-second option on the reserved speakers.

The remaining 101 intervals contain 19,534 words over 2 hours and 46 minutes. Of these, 92 are spontaneous monologues and nine are conversations. They come from six of the reserved speaker groups. These are longer versions of speech evaluated above, so they give no additional independent samples. The labels describe the main voice and can omit speech or sounds in the gaps.

| Processing on the 101 intervals | File errors | File WER | Interview errors | Interview WER |
|---|---:|---:|---:|---:|
| Whole recording | 3,142 | 16.08% | 3,156 | 16.16% |
| Restart on pauses of at least 0.8 seconds | 3,172 | 16.24% | 3,100 | 15.87% |

In plain file mode, leaving the audio together saved 30 word errors. It helped four groups, but the paired 95% interval includes no difference, from 0.41 points lower to 0.06 higher word error. The [full results](../results/compact-long.json) include character error rates, segment counts and the six-group comparison.

The interview scorer added 14 errors on whole recordings and saved 72 when split at pauses. Both paired intervals include no improvement. On split audio, for example, the difference ranged from 0.98 points better to 0.06 worse. A well-placed pause gives each stretch its own list of candidate transcripts. It can also break the flow of a sentence.

### One choice per section

The speech model already divides a long recording into sections of up to about 20 seconds. The usual second pass [combines the lists](../tools/nbest/src/main.rs) and keeps at most 64 candidate transcripts for the entire recording. If one section has many plausible choices, the best wording for another section can disappear from that list. The [section command](../scripts/transcribe_pieces.py) lets the text model choose a transcript separately for every section. It preserves the speech search and audio boundaries but gives up language context across each cut. We tested this option only on calibration speakers.

```bash
.venv/bin/python scripts/transcribe_pieces.py --json interview.wav
```

On the 89 **calibration** recordings this saved 95 errors across 18,530 words, from 2,560 to 2,465 (13.82% to 13.30%). It changed 83 recordings and helped six of seven groups. The paired interval was 0.18 to 0.81 percentage points fewer errors. Character error fell from 3.99% to 3.97%. We verified the scoring choices on all 89 whole-file lists and all 846 section lists against the original ONNX graph. We have no separate evaluation on new speakers for this method. We left the 101 reserved intervals and the test comparisons above out of this experiment.

The gain came from the 84 monologues, where choosing by section saved 101 errors. On the five conversations it added six, from 113 to 119 errors across 618 words. That is too few conversations to tell whether this method helps in an interview. The [section comparison](../scripts/long_form_eval.py) uses the same model for both commands, on recordings that contributed to its calibration.

### Check the longer intervals

Start with the [CPU setup](fast.md#set-up-once) in a full GitHub checkout. You need the [five IndicVoices archives](data.md#speech) to recreate the development split. This step prepares about 412 hours of audio, so allow room for the archives and extracted clips. Skip it if you already have the archives, audio and `data/manifests/dev_iv.jsonl`.

```bash
uv pip install --python .venv/bin/python requests==2.34.2
.venv/bin/python scripts/archives.py iv --workers 3
.venv/bin/python scripts/prepare_iv.py --versions 1 2 3 4 5
.venv/bin/python scripts/partition.py iv
```

Run the small case first. It extracts two examples and compares both pause modes with the original decoder. The standard run checks the reserved intervals with and without shared prefixes for the interview scorer. The two commands with `--pieces` use only the calibration recordings.

```bash
source .venv/bin/activate
python scripts/long_form_data.py 1 --pilot
python scripts/long_form_eval.py --pilot --out data/long-pilot.json
python scripts/long_form_eval.py --pilot --pieces --out data/sections-pilot.json
for n in 1 2 3
do
  python scripts/long_form_data.py "$n"
done
python scripts/long_form_eval.py --out data/long-check.json
python scripts/long_form_eval.py --pieces --out data/sections-calibration.json
```

## Repeat the short-clip experiment

To retrain the text model, use a full GitHub checkout on Linux. Follow the [training environment and data recipe](training.md) to prepare the original `nbest` runner, screened `extend` cuts, speech tokenizer and [nine reserved manifests](protocol.md#code-switching-stress-test). Keep the published `results/` directory for this replay. The scripts check the [selection](../results/selection.json), [input audit](../results/extend-inputs.json) and [interview settings](../results/spoken-choice.json). Start with fresh paths for `data/selector/cycle-audit.json` and `exp/interview/`.

The download command fetches the compact speech model, both CPU text models for comparison and the starting text checkpoint and tokenizer from `khuskhus-gpu`. You do not need OmniASR.

```bash
source .venv/bin/activate
python scripts/download.py khuskhus khuskhus-interview khuskhus-gpu
python scripts/check_continuation.py --out data/selector/cycle-audit.json
python scripts/train_spoken.py corpus
python scripts/train_spoken.py pilot
python scripts/train_spoken.py fit --device cuda
python scripts/train_spoken.py export
```

The [input audit](../scripts/check_continuation.py) must cover the exact files you use. Rebuilding the cuts can change timestamps in the gzip headers, so rerun the audit after rebuilding. The [training script](../scripts/train_spoken.py) checks the recording IDs, ordered transcripts and encoded training data against the original run.

The [exporter](../scripts/export_lm.py) checks ONNX scores against the PyTorch checkpoint. A new run writes to `exp/interview/fit/bundle`. The export uses the saved scale and bonus. It does not choose them again. On a second full run starting from the public text model, the training text, chosen weights, vocabulary, ONNX model and configuration each matched the first run byte for byte. This check used the same GPU machine and software.

For the speaker check, use the three evaluators on the same recordings. Replace `models/khuskhus-ne-spoken` with the path to your export to check retrained weights. Choose fresh output names if you already have predictions.

```bash
dev=data/manifests/dev_iv.jsonl
python scripts/evaluate.py --name file-replay --threads 4 --warmup "$dev"
python scripts/evaluate.py --name read-replay --threads 4 --warmup --rescore models/khuskhus-ne-lm "$dev"
python scripts/evaluate.py --name spoken-replay --threads 4 --warmup --rescore models/khuskhus-ne-spoken "$dev"
python scripts/score.py "$dev" spoken-replay file-replay read-replay --paired --breakdown scenario --out data/interviews.json
python -I -S tests/audit_scores.py data/interviews.json
python scripts/iv_compare.py data/interviews.json --out data/interview-speakers.json
```

The first report groups clips by recording. The last report joins all recordings from connected speakers and gives the two development halves separately. The [saved results](../results/interviews.json) include the original calibration comparisons, both development checks and the model hashes. The fast implementation reproduced the first pass and the final text on **all 8,883 test clips** and 3,853 development clips on Linux. We also verified all 305 FLEURS development clips on the Mac.
