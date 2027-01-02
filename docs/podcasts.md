# Does the interview model work on podcasts from Nepal?

**None of the compact modes is ready for Nepali-English podcasts.** Across 10,214 clips from Nepal, word error ranged from **60.73% to 61.08%**. Interview mode saved 261 word errors relative to plain file mode, a gain of 0.18 percentage points. All three modes missed every one of the 46,800 expected Latin-script words on an exact spelling check.

The interview model learned from transcriptions of people in India. For a check on different speech, we used [SamaFiroz's Nepali-English podcast benchmark](https://huggingface.co/datasets/SamaFiroz/nepali-english-codeswitch-podcasts/tree/740e25277698d71ca5688bd3152910efc712da24). Its publisher describes the episodes as recorded in Nepal. Many speakers switch languages mid-sentence. The transcripts use Devanagari for Nepali and Latin script for English, including loanwords.

## What we measured

We scored the original compact file decoder and the same recognizer with either text model. The [interview settings](../results/spoken-choice.json) were already fixed before we found this benchmark. There was no training, parameter choice or text-rule fitting on these recordings. The [IndicVoices test](interviews.md) remains the main comparison for interview mode. This is a separate check on whether its results carry over.

The training transcripts and the podcast references follow very different conventions. Of 3,728,531 words in the speech training pool, just **889 (0.024%)** contained a Latin letter. In the podcast test, **46,800 of 142,127 (32.93%)** did. The script tells us how a word was written. It cannot tell us which language a speaker intended. A loanword written in Devanagari does not count.

| Compact decoder | Word errors | Word error | Character error | Empty answers |
|---|---:|---:|---:|---:|
| File | 86,814 | 61.08% | 45.19% | 58 |
| With read-speech scorer | 86,314 | 60.73% | 46.18% | 164 |
| With interview scorer | 86,553 | 60.90% | 45.60% | 101 |

Interview mode uses a wider speech search and a text scorer. The search saved 112 errors and the scorer saved another 149. In read-speech mode, the first pass already used a trigram language model. It made 86,055 errors (60.55%). The second pass added 259 errors.

The interview mode beat plain file mode on 17 episodes, lost on seven and tied on one. Its 95% paired interval was 0.06 to 0.27 percentage points fewer errors when resampling 25 episodes. Grouping by show gave a wider range, from 0.27 points fewer to 0.10 more. Both second passes raised character error and returned more empty transcripts. Empty answers count as errors.

## Where the system struggled

For a reference with `phone` and an answer with `फोन`, the scorer counts a word error. That can mean the system heard the right word but used a different script. We also counted exact Latin-script matches within each clip, after folding case. Each occurrence gets credit at most once. This second check ignores word order and gives no credit for a word in the next clip.

The file and interview modes produced no words with Latin letters. The read-speech scorer produced five, with zero matches. Even in the clips without Latin letters in the reference, the best word error was **43.41%**. A change of alphabet alone would leave a large accuracy problem.

| Reference text | Clips | File WER | Read-speech scorer | Interview scorer |
|---|---:|---:|---:|---:|
| At least one word with Latin letters | 8,227 | 63.52% | 63.21% | 63.40% |
| No Latin letters | 1,987 | 44.00% | 43.41% | 43.41% |

The two groups differ in length and content. They do not measure the effect of script in isolation. For training, the most useful next data would be licensed conversational recordings from Nepal with checked transcriptions that retain the spellings of English words. Reserve entire speakers and shows for evaluation.

### Could a better text model pick the right English words?

After the evaluation, we [collected every alternative](../scripts/podcast_candidates.py) the two text models had to choose from. We verified the first and final transcript for every clip against the original run. Each mode offered 64 choices per clip, or 653,696 entries including repeats.

| Choice from one whole transcript per clip | Read-speech mode | Interview mode |
|---|---:|---:|
| Clips with a Latin letter in any choice | 29 | 21 |
| Most possible Latin-script matches out of 46,800 | 2 | 1 |
| Fewest possible word errors | 76,655 | 77,523 |
| Lowest possible word error rate | 53.93% | 54.54% |

We used the answer key twice, first to maximize exact Latin-script matches, then separately to minimize total word errors. The two calculations can pick different answers. Neither is an achievable score at inference time. The [counts and hashes](../results/podcast-candidates.json) cover only the lists we observed.

The [speech model's vocabulary](../scripts/podcast_vocabulary.py) contains all 26 lowercase English letters. No longer text token in that vocabulary contains a Latin letter. A sequence of individual character tokens could spell at least **46,781 of the 46,800** reference occurrences after normalization. A [small training experiment](mixed-training.md) later showed that the recognizer can learn to switch scripts on a different collection. We kept that experiment separate and did not run its model on these podcasts.

## A better option for mixed speech

For a recording with frequent English words, try [TinyASR-ne-en-cs-v3](baselines.md#bilingual-tinyasr-v3) in its default bilingual mode. It is another team's 35.95 MiB recognizer. Use the [fast file decoder](fast.md#set-up-once) with that model and **without either KhusKhus text model**. The first command downloads the separate weights. After that, transcription runs offline.

```bash
.venv/bin/python scripts/download.py tiny-v3
.venv/bin/python scripts/transcribe_fast.py --threads 4 \
  --model data/raw/tiny-v3/ne_en_cs_v3_qat_soup.tzf.gz podcast.wav
```

With the same file decoder, v3 made **35,652 fewer word errors** on these recordings. It matched 30,858 of 46,800 expected Latin-script words (65.9%). This count requires the correct spelling within the same clip and counts repeated words only as often as both sides contain them. It ignores word order. The word error rate takes order into account.

| File model | Word errors | Word error | Character error | Empty answers |
|---|---:|---:|---:|---:|
| KhusKhus | 86,814 | 61.08% | 45.19% | 58 |
| TinyASR v3, bilingual | 51,162 | 36.00% | 20.47% | 7 |

This advantage depends on the task. On the [Nepali reading test](baselines.md#bilingual-tinyasr-v3) with the same Mac, plain KhusKhus scored 23.77% and bilingual v3 scored 38.16%. We did not build an automatic switch. Choose the speech model before transcribing.

We used the same Apple M5 Pro, four threads, beam width of four and language code `ne` throughout the podcast comparison. No external language model or text rewriting was involved. The [full results](../results/podcast-bilingual.json) include the 25-episode comparison and the split by presence of Latin words. Across all 10,214 clips, the accelerated Rust decoder returned the same raw transcripts as the original decoder with v3.

The [v3 authors](https://huggingface.co/siddarthan007/TinyASR-ne-en-cs-v3/tree/5f81e793ade853b5eb8598b9d46b9b7d6e12d7db) had already reported results on this benchmark and describe using validation material in a separate language model experiment. We cannot establish independence from the benchmark. This check tells us which weights worked better in our decoder on these particular files.

## Limits of this check

The official test split contains **10,214 clips from 25 episodes of three shows**. It lists 11.90 hours of speech. The WAVs contain 12.18 hours, with an extra 100 milliseconds on 10,212 clips and 50 milliseconds on the other two. We fed the recognizers the complete files. We used the official split, which has six fewer entries across validation and test than the combined metadata list. All 10,214 test identifiers and transcripts matched the published audio tables.

The validation and test splits share 13 episodes. We used ten validation clips to check audio preparation and decoder output. After freezing the results, we also checked the alternative transcript counts and error calculation on those ten clips. We excluded them from all reported scores and fitted nothing on them.

We drew 10,000 paired samples of whole episodes for the interview and file comparison, then repeated this by show. There are only three shows, and some people may appear on more than one. The intervals in the [report](../results/podcasts.json) do not cover the full range of Nepali speakers.

We compared every test waveform and normalized reference against the 360,933 recordings in the speech training pool. No decoded audio matched. Seven transcripts of one or two words also appeared in training. Excluding those seven clips left the word error rates unchanged to two decimal places. We did not audit the original pretraining corpus or the full web text for this new set.

The test set contained no duplicate decoded waveforms. We rechecked raw and normalized error counts with an independent implementation. On an Apple M5 Pro, the [faster CPU commands](fast.md) matched the original transcripts for all 10,214 clips in all three modes. The two second passes also matched the original first-pass choices before text scoring.

## Repeat the check

Use the [faster CPU setup](fast.md#set-up-once) with both text models and the [original speech training cuts](training.md). The published dataset card provides no explicit license for reusing its contents. We kept these public benchmark files local and used them only for evaluation. This package contains aggregate measurements and code. Run the commands from the root of a fresh checkout. Use the same computer for each comparison.

```bash
uv pip install --python .venv/bin/python pyarrow==27.0.0
source .venv/bin/activate
python scripts/prepare_podcasts.py --pilot
m=data/manifests/pilot_podcast.jsonl
python scripts/evaluate.py --name pod-file --threads 4 --warmup "$m"
python scripts/evaluate.py --name pod-rescore --threads 4 --warmup --rescore models/khuskhus-ne-lm "$m"
python scripts/evaluate.py --name pod-interview --threads 4 --warmup --rescore models/khuskhus-ne-spoken "$m"
python scripts/prepare_podcasts.py
python scripts/check_continuation.py --out data/selector/cycle-audit.json
python scripts/podcast_overlap.py
```

The [overlap check](../scripts/podcast_overlap.py) reads only SHA-256 fingerprints of the new clips and labels. It can run on a separate training machine. Copy `data/selector/podcast/test_podcast/hashes.json` there and return `overlap.json` in the same directory. The speech cuts are unnecessary on the scoring computer in that case.

```bash
m=data/manifests/test_podcast.jsonl
d=data/selector/podcast/test_podcast
python scripts/evaluate.py --threads 4 --warmup --name pod-file "$m"
python scripts/evaluate.py --threads 4 --warmup --name pod-rescore --rescore models/khuskhus-ne-lm "$m"
python scripts/evaluate.py --threads 4 --warmup --name pod-interview --rescore models/khuskhus-ne-spoken "$m"
for mode in file rescore interview; do
  python scripts/check_fast.py "$m" "data/preds/pod-$mode/test_podcast.jsonl" --mode "$mode" --jobs 2 --out "$d/$mode-fast.json"
done
python scripts/score.py "$m" pod-interview pod-file pod-rescore --paired --out "$d/scores.json"
python -I -S tests/audit_scores.py "$d/scores.json"
python scripts/podcast_report.py --out "$d/verified.json"
```

To check the limits of those candidate lists, run the following after the full evaluation. The ten validation clips check the calculation separately.

```bash
python scripts/podcast_vocabulary.py
for mode in interview rescore; do
  python scripts/podcast_candidates.py --pilot --mode "$mode" --out "$d/alternatives-pilot-$mode.json"
  python scripts/podcast_candidates.py --mode "$mode" --out "$d/alternatives-full-$mode.json"
done
```

To check how much a bilingual recognizer of a similar size helps, download the [pinned v3 model](baselines.md#bilingual-tinyasr-v3). These commands assume that the pilot and full `pod-file` runs above have finished. The loop checks ten validation clips before running on the full test.

```bash
python scripts/download.py tiny-v3
v3=data/raw/tiny-v3/ne_en_cs_v3_qat_soup.tzf.gz
for split in pilot_podcast test_podcast; do
  m=data/manifests/$split.jsonl
  d=data/selector/podcast/$split
  flags=()
  if [ "$split" = pilot_podcast ]; then flags=(--pilot); fi
  python scripts/evaluate.py --name pod-v3 --model "$v3" --threads 4 --warmup "$m"
  python scripts/evaluate.py --name pod-v3-fast --model "$v3" --threads 4 --warmup \
    --bin tools/fast/native/tinyasr-eval "$m"
  python scripts/score.py "$m" pod-v3 pod-file pod-v3-fast --paired --out "$d/bilingual-scores.json"
  python -I -S tests/audit_scores.py "$d/bilingual-scores.json"
  python scripts/podcast_bilingual.py "${flags[@]}" --scores "$d/bilingual-scores.json" --out "$d/bilingual.json"
done
```
