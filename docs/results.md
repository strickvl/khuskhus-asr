# Nepali speech recognition results

**The [GPU selector](selector.md) reached 17.74% word error rate (WER) on Nepali FLEURS**, the lowest in our full comparison. It saved 54 errors over the original GPU system at 18.15%. On [LTDI's overlapping subset](ltdi.md), it scored 16.88%, still 0.44 percentage points above ElevenLabs Scribe v3's published 16.44%. We cannot test the significance of that gap without Scribe's transcripts.

**For everyday use, start with the [fast CPU decoder](fast.md).** For short interviews, a [second pass](interviews.md) cut WER from 18.35% to 17.47% on IndicVoices. The GPU selector scored 55.48% there. See the [seven test sets](#results-across-seven-test-sets), [phone failures](#why-the-gpu-result-does-not-transfer-to-calls) and [mixed Nepali and English](#mixed-nepali-and-english) before choosing a decoder.

**The compact fine-tune made 1,187 fewer word errors than TinyASR-ne on Nepali FLEURS.** WER fell from 32.66% to 23.80%, a 27.15% relative reduction. Both ran on a CPU with the same decoder and a beam width of four. The [compressed models](baselines.md#size-of-the-local-comparison-models) occupy 35.27 MiB for KhusKhus and 34.17 MiB for TinyASR-ne, excluding the common 2.10 MiB voice detector.

For a finished recording of someone reading aloud, the **53.08 MiB offline package** reached **20.85%**. That is 78 more errors than standard greedy OmniASR 7B v2 on 13,385 words. This difference is too uncertain to establish a winner or equivalence. With a matching offline search and the same neural text model, TinyASR-ne scored 28.05%.

The offline gain came in two steps. The wider search with a trigram table reduced errors from 3,185 to 3,009 (22.48% WER). The neural text model then picked a transcript from the alternatives, bringing the count to 2,791. The first step changes both the beam width and the scoring rule, so it cannot isolate the effect of either one.

The **original GPU system** uses Meta's unchanged OmniASR 7B v2 speech weights with two Nepali text models we trained. Giving OmniASR the same three playback speeds and eight search paths per speed yielded 19.84% without those text models. The character model at normal speed prevented 94 word errors in aggregate. Reranking the alternatives saved another 133, bringing WER to 18.15%. The selector chooses from the same alternatives with a second acoustic check and two adapted text models.

The overall Nepali ranking remains open. [Several checkpoints](baselines.md#coverage-limits) were inaccessible. The [ranking changes with the reference spellings](reference-styles.md), especially for English words and names. The [development experiments](development.md) include unsuccessful attempts to adapt OmniASR's speech weights. The small recognizer is the speech fine-tune.

For a smaller download, [check the two compact scores on a CPU](baselines.md#reproduce-khuskhus-on-a-cpu). A [separate comparison with bilingual TinyASR v3](baselines.md#bilingual-tinyasr-v3) uses a Mac build and leaves the original Linux results below unchanged.

## What we measured

The [primary report](../results/test_fleurs.json) covers all 726 [Google FLEURS Nepali test recordings](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ne_np), including the two longer than 30 seconds. They contain 8,224.14 seconds of read speech, with 343 distinct prompt IDs. The source labels every recording male. The test says little on its own about women, calls or conversational Nepali.

The [original selection record](../results/selection.json) fixes the models, settings, code, evaluation data and baseline predictions as of 1 January 2027 at 13:30 UTC. We already knew those results when we developed the [selector](../results/selector-frozen.json) and [interview scorer](../results/spoken-choice.json). We fixed each new rule before applying it to the test data.

We used the [same scoring rules](protocol.md#scoring) for every row. Count substitutions, insertions and deletions, then divide by the number of reference words or characters. Character error rate (CER) counts 88,128 normalized Unicode code points including spaces. We preserve vowel marks and viramas and match Devanagari digits with their ASCII equivalents. All rates in these tables are percentages. Lower is better.

### Full FLEURS comparison

| Decoder | WER | CER | Word errors |
|---|---:|---:|---:|
| GPU transcript selector | **17.74** | **5.72** | **2,375** |
| Original GPU rescoring | 18.15 | 5.80 | 2,429 |
| GPU first pass | 19.14 | 5.83 | 2,562 |
| OmniASR, matched search | 19.84 | 5.94 | 2,656 |
| OmniASR 7B v2, Transformers greedy | 20.27 | 6.06 | 2,713 |
| OmniASR 7B v2, Fairseq2 | 20.49 | 6.10 | 2,742 |
| KhusKhus, read-speech rescoring | 20.85 | 7.35 | 2,791 |
| Indic Canary, Nepali INT8 | 21.96 | 8.11 | 2,939 |
| SeamlessM4T v2 large | 22.23 | 7.74 | 2,975 |
| KhusKhus, interview rescoring | 22.61 | 7.86 | 3,026 |
| KhusKhus, file | 23.80 | 7.92 | 3,185 |
| KhusKhus, live final | 23.83 | 7.94 | 3,190 |
| Kriti Telephony v2, published outputs | 24.27 | 8.42 | 3,248 |
| Bengali transfer at 9,600 updates | 25.00 | 8.28 | 3,346 |
| Nepal Get Online v3 | 25.51 | 8.19 | 3,414 |
| Himalaya Whisper | 25.68 | 8.98 | 3,437 |
| TinyASR-ne, offline rescoring | 28.05 | 11.57 | 3,755 |
| IndicConformer INT8 | 28.89 | 10.02 | 3,867 |
| Shrota Swara, WebAssembly | 31.29 | 11.52 | 4,188 |
| TinyASR-ne, file | 32.66 | 12.75 | 4,372 |
| TinyASR-ne, original file run | 32.66 | 12.75 | 4,372 |
| TinyASR-ne, original live run | 32.69 | 12.73 | 4,375 |
| TinyASR-ne, live final | 32.69 | 12.73 | 4,376 |
| Shruti Nepali | 42.44 | 18.77 | 5,680 |
| Ratna (Ampixa Labs) | 56.60 | 28.27 | 7,576 |

The original 23 runs include repeated controls and intermediate outputs. The [selector](../results/selector-test.json) and [interview reports](../results/interviews.json) add two rows. The two TinyASR-ne file runs gave identical text. Six of its live finals changed on replay, adding one word error overall.

The original KhusKhus live decoder produced at least one preview on every recording. Its median first preview came after 1.28 seconds of audio. The live WER is for the final transcript, which can revise earlier guesses. The [new live decoder](fast.md#see-words-as-you-speak) matched file mode on every clip. Its first visible text took a median 1.42 seconds of audio on the development set. See the [original speed measurements](speed.md) for what replay measures.

We found no empty transcripts in these 25 runs. Both three-speed GPU searches completed every view. No top-ranked output hit the token limit. Without text normalization, WER was 26.06% for the compact file model, 23.30% with read-speech rescoring, 24.84% with interview rescoring, 19.42% for the original GPU system and 19.06% for the selector.

The [comparison notes](baselines.md) identify each model, source and decoding method. The Kriti row uses the authors' complete predictions. The Ratna model is from Ampixa Labs. The Indic Canary INT8 result applies to that export. Built with Indic-Transcribe from Bodhan AI / AI4Bharat.

### How certain are the differences?

On individual recordings, the compact file model made fewer word errors than TinyASR-ne on 467, tied on 153 and made more on 106. The original GPU system beat the matched search on 258 recordings, tied on 346 and lost on 122. Its largest gain on any one prompt, counting all readings, was 13 of the net 227 errors saved. Compared with that GPU system, the selector improved 71 clips, tied on 620 and worsened 35. A tie means the same number of errors. The texts can differ.

We drew 10,000 bootstrap samples of the 343 prompts, keeping every reading of a prompt together and using the same sample for both models. Each change is the first WER minus the second, in percentage points, calculated before rounding. Negative means fewer errors for the first decoder. Intervals describe sampling variation across these prompts. They cannot account for repeated speakers, checkpoint variation or trying many comparisons.

| First decoder | Second decoder | WER change | 95% interval |
|---|---|---:|---:|
| KhusKhus, file | TinyASR-ne, file | −8.87 | −9.91 to −7.86 |
| KhusKhus, file | Shrota Swara, WebAssembly | −7.49 | −8.46 to −6.54 |
| KhusKhus, file | Bengali transfer at 9,600 updates | −1.20 | −1.69 to −0.71 |
| KhusKhus, live final | TinyASR-ne, live final | −8.86 | −9.91 to −7.86 |
| KhusKhus, live final | KhusKhus, file | +0.04 | −0.02 to +0.11 |
| KhusKhus, read-speech rescoring | KhusKhus, file | −2.94 | −3.46 to −2.43 |
| KhusKhus, read-speech rescoring | TinyASR-ne, offline rescoring | −7.20 | −8.27 to −6.21 |
| KhusKhus, read-speech rescoring | Indic Canary, Nepali INT8 | −1.11 | −2.30 to +0.02 |
| KhusKhus, read-speech rescoring | OmniASR 7B v2, Transformers greedy | +0.58 | −0.31 to +1.45 |
| Original GPU rescoring | OmniASR 7B v2, Transformers greedy | −2.12 | −2.71 to −1.55 |
| Original GPU rescoring | OmniASR, matched search | −1.70 | −2.28 to −1.13 |
| GPU first pass | OmniASR, matched search | −0.70 | −1.06 to −0.37 |
| Original GPU rescoring | GPU first pass | −0.99 | −1.48 to −0.52 |
| GPU transcript selector | Original GPU rescoring | −0.40 | −0.67 to −0.15 |

### Numbers and mixed scripts

The 193 references with at least one decimal digit or Latin letter contain 3,845 words. The remaining 533 contain 9,540. The rates below cover **every word or character** in those groups. They do not measure digit recognition in isolation.

| Decoder | Digits or Latin WER | Other WER | Digits or Latin CER | Other CER |
|---|---:|---:|---:|---:|
| TinyASR-ne, file | 41.90 | 28.94 | 19.57 | 10.16 |
| KhusKhus, file | 28.27 | 21.99 | 11.25 | 6.66 |
| KhusKhus, read-speech rescoring | 25.33 | 19.05 | 10.32 | 6.22 |
| Indic Canary, Nepali INT8 | 33.63 | 17.25 | 16.30 | 5.01 |
| OmniASR 7B v2, Transformers greedy | 24.76 | 18.46 | 9.03 | 4.93 |
| OmniASR, matched search | 23.75 | 18.27 | 8.79 | 4.86 |
| Original GPU rescoring | 23.80 | 15.87 | 9.21 | 4.51 |
| GPU transcript selector | 23.64 | 15.37 | 9.20 | 4.40 |

All of the original GPU system's net gain over matched search came from the other 533 recordings. It made 229 fewer word errors there and two more on the 193 with digits or Latin letters. The selector then saved 48 errors on the other 533 recordings and six on the 193 mixed ones. Indic Canary also illustrates how the ranking changes with the input mix. It did better than the rescored compact model on the other 533 but worse on the mixed group.

### Alternative FLEURS scoring

The [LTDI report](ltdi.md#results-with-the-frozen-models) applies different text rules to 334 recordings. The selector made 991 errors in 5,871 words (16.88%), down from 1,019 (17.36%). Saving 27 more errors would beat Scribe v3's published point estimate.

The [NepASR-Bench v0 read-speech track](protocol.md#code-switching-stress-test) uses 250 recordings from this same test set. On that track, the selector scored 18.01% WER, the original GPU system 18.75%, matched OmniASR 20.10%, greedy OmniASR 20.78%, KhusKhus read-speech rescoring 21.31%, interview rescoring 23.18% and file mode 24.50%. The best complete prediction file in the pinned benchmark release scored 35.37% (NepTrans v4 and v4.1, identical outputs). Neither subset adds independent test recordings. See the [protocol checks](../results/protocol-checks.json).

## Results across seven test sets

Read-speech rescoring helped file mode on FLEURS, PVSpeech and both OpenSLR sets. It increased errors on IndicVoices, telephone calls and mixed-language lectures. Interview rescoring did best among the compact modes on IndicVoices, OpenSLR 43 and NepTel. The GPU selector led on FLEURS but performed poorly on spontaneous speech.

The table covers **8,883 test recordings** (15.69 hours, 107,443 reference words). File, Reading and Interview use the same compact KhusKhus speech weights. The selector uses OmniASR. The last two columns give the lowest comparison WER on the same recordings under our text rules, including OmniASR with matched search. The [comparison models](baselines.md) vary by set. Each recording link gives the original counts. The [interview](../results/interviews.json) and [selector](../results/selector-test.json) reports give the two new columns.

| Recording set | Clips | File | Reading | Interview | GPU selector | Best comparison | WER |
|---|---:|---:|---:|---:|---:|---|---:|
| [FLEURS, read speech](../results/test_fleurs.json) | 726 | 23.80 | 20.85 | 22.61 | 17.74 | OmniASR, matched search | 19.84 |
| [PVSpeech, two speakers](../results/test_pvspeech.json) | 50 | 14.89 | 11.17 | 14.89 | 12.50 | Indic Canary, Nepali INT8 | 10.11 |
| [OpenSLR 43, women reading](../results/test_slr43.json) | 2,064 | 21.69 | 19.79 | 19.43 | 21.06 | Indic Canary, Nepali INT8 | 15.00 |
| [OpenSLR 54, four reserved speakers](../results/test_slr54.json) | 1,105 | 15.41 | 13.89 | 14.37 | 26.50 | Shrota Swara, WebAssembly | 13.98 |
| [IndicVoices, 19 reserved speakers](../results/test_iv.json) | 4,560 | 18.35 | 19.97 | 17.47 | 55.48 | Indic Canary, Nepali INT8 | 13.90 |
| [NepTel v0.2, telephone](../results/test_neptel.json) | 78 | 43.11 | 43.56 | 42.39 | 85.65 | Kriti Telephony v2, published outputs | 32.54 |
| [NepASR-Bench, mixed-language lectures](../results/test_nepbench.json) | 300 | 51.96 | 52.38 | 52.08 | 60.62 | Indic Canary, Nepali INT8 | 47.34 |

Against TinyASR-ne, the compact fine-tune reduced file WER on five of seven sets. With matched offline text scoring it reduced WER on all seven. These are differences on the available recordings. A count of wins ignores sample size, uncertainty and possible prior exposure.

- **PVSpeech** has just 376 reference words. Four errors separate KhusKhus with read-speech rescoring from Indic Canary INT8.
- **OpenSLR 43** contains women reading. With read-speech rescoring, KhusKhus had lower WER than TinyASR-ne (19.79% versus 20.93%) but higher CER (6.11% versus 5.85%).
- **OpenSLR 54** has four reserved speakers. KhusKhus with read-speech rescoring made 457 errors and Shrota Swara made 460. Three errors are too thin a basis for a general claim. Some comparison training histories may overlap these recordings.
- **NepTel** contains 78 telephone segments totaling 31.5 minutes. Kriti Telephony v2 had 862 word errors, KhusKhus file had 1,142, interview rescoring had 1,123 and the GPU selector had 2,269.

### IndicVoices and everyday speech

This [speaker holdout](data.md) consists of Nepali recorded in India. It covers 19 speakers, 437 read, 2,657 extempore and 1,466 conversation clips. Extempore means a speaker talks without reading a script. We reserved connected speaker and recording groups and excluded matching prompts from our full training data. We cannot make the same guarantees for earlier checkpoints from other publishers. These numbers do not establish coverage across Nepal.

| Decoder | Read | Extempore | Conversation | Overall | Empty outputs |
|---|---:|---:|---:|---:|---:|
| KhusKhus, file | 13.03 | 17.57 | 22.31 | 18.35 | 35 |
| KhusKhus, read-speech rescoring | 13.45 | 18.83 | 25.45 | 19.97 | 108 |
| KhusKhus, interview rescoring | 11.11 | 16.74 | 21.58 | 17.47 | 38 |
| TinyASR-ne, file | 11.94 | 16.79 | 22.40 | 17.74 | 58 |
| TinyASR-ne, offline rescoring | 14.62 | 19.96 | 28.80 | 21.60 | 246 |
| Indic Canary, Nepali INT8 | 7.82 | 13.24 | 17.71 | 13.90 | 0 |
| Nepal Get Online v3 | 16.94 | 16.12 | 20.75 | 17.21 | 0 |
| OmniASR 7B v2, Transformers greedy | 36.31 | 55.05 | 84.54 | 60.46 | 0 |
| OmniASR, matched search | 36.73 | 54.71 | 113.35 | 66.67 | 0 |
| Original GPU rescoring | 33.06 | 48.86 | 100.89 | 59.49 | 0 |
| GPU transcript selector | 27.97 | 45.41 | 95.38 | 55.48 | 0 |

The [interview scorer](interviews.md#what-happened-on-the-test-speakers) made **10,801 word errors**, 546 fewer than file mode's 11,347. All seven connected speaker groups improved. The paired 95% interval was 0.73 to 1.03 percentage points fewer errors across these seven groups. Empty outputs rose from 35 to 38. The evidence is strongest for short clips. See the separate [continuous speech check](interviews.md#continuous-speech).

With read-speech rescoring, the wider search with trigrams made 11,314 errors. Final text ranking raised that to 12,349. Among the 108 empty outputs, 58 had a nonempty first choice before ranking. The median duration of the 108 recordings was 0.64 seconds. We scored all 151 reference words on those clips as deletions.

On the [separate IndicVoices development set](../results/dev_iv.json) of 3,853 clips from 21 other speakers, KhusKhus scored 15.65% in file mode and 17.06% with read-speech rescoring. TinyASR-ne scored 15.13% and 18.34% respectively. The original release used no settings fitted on this set. We later [calibrated the interview scorer](interviews.md#how-we-chose-the-settings) on 1,748 clips and checked the fixed rule on the remaining 2,105.

### Why the GPU result does not transfer to calls

The first five numerical columns show word error rates with the same OmniASR speech weights. Greedy takes one path. Matched search combines alternative transcripts at three speeds. The next column adds the character model at normal speed. The original GPU system also ranks completed transcripts with a second text model. The selector adds IndicConformer's acoustic check and the two adapted text models.

| Recording set | Greedy | Matched search | With character model | Original GPU | Selector | Selector CER |
|---|---:|---:|---:|---:|---:|---:|
| FLEURS, read speech | 20.27 | 19.84 | 19.14 | 18.15 | 17.74 | 5.72 |
| PVSpeech, two speakers | 23.40 | 20.74 | 16.22 | 12.77 | 12.50 | 3.27 |
| OpenSLR 43, women reading | 26.99 | 26.81 | 24.61 | 22.30 | 21.06 | 5.48 |
| OpenSLR 54, four reserved speakers | 47.89 | 44.15 | 53.48 | 30.81 | 26.50 | 8.40 |
| IndicVoices, 19 reserved speakers | 60.46 | 66.67 | 85.96 | 59.49 | 55.48 | 29.86 |
| NepTel v0.2, telephone | 74.82 | 98.04 | 123.78 | 99.96 | 85.65 | 60.58 |
| NepASR-Bench, mixed-language lectures | 65.81 | 64.13 | 64.69 | 62.23 | 60.62 | 47.53 |

A model can insert more words than the reference contains. Each insertion counts, so WER can exceed 100%. On the conversation portion of IndicVoices, the original GPU decoder made 13,917 edits in 13,794 words. The selector still made 13,157. On NepTel even the greedy base model performed poorly. Our search amplified the problem.

We added a [repetition check](../results/repetition.json) **after** scoring to investigate the failures. For each normalized transcript, we counted every overlapping sequence of four consecutive words. We flagged the clip if any sequence appeared at least five times. None of the 8,883 references met this condition. The check cannot distinguish a real repetition from an error by itself.

- On NepTel, the check flagged 1 greedy output, 9 matched searches, 34 first passes with the character model, 27 original GPU outputs and 14 selector outputs. The largest repeat count fell from 86 to 47 with the selector. Neither original compact KhusKhus mode met this condition.
- On IndicVoices, the counts were 9, 119, 485, 159 and 109. Each original compact KhusKhus mode had one flagged output.
- On FLEURS the check flagged no outputs from the original systems or the selector.

We kept all the flagged transcripts in the scores. No three-speed search lost every complete candidate for a clip. On IndicVoices, the matched search lost all eight alternatives at one speed 11 times, and the search with the character model did so 8 times. On NepTel, the matched search lost one such group. These speeds cast no vote. Neither decoder chose an unfinished top transcript. The [selection and verification procedure](protocol.md#frozen-runs-and-reports) checks these counts.

### Mixed Nepali and English

The [NepASR-Bench v0 code-switch track](protocol.md#code-switching-stress-test) uses 300 technical lecture clips from three channels. The following table uses the benchmark's own text rules and published predictions. It shows percentages after converting the fractions in the [original report](../results/test_nepbench.json) and [protocol checks](../results/protocol-checks.json). The WER intervals use 2,000 clip-level draws. The transcripts are silver labels and may contain errors.

| Decoder | WER | 95% interval | CER | Latin tokens matched | Recall |
|---|---:|---:|---:|---:|---:|
| NepTrans v4.1 | 29.50 | 27.34 to 31.95 | 14.36 | 1,788 | 75.60 |
| NepTrans v4 | 30.43 | 28.35 to 32.82 | 14.55 | 1,788 | 75.60 |
| Indic Canary, Nepali INT8 | 47.39 | 45.70 to 49.18 | 41.11 | 0 | 0.00 |
| Nepal Get Online v3 | 48.24 | 46.56 to 50.05 | 41.39 | 0 | 0.00 |
| KhusKhus, file | 52.00 | 50.35 to 53.75 | 43.23 | 0 | 0.00 |
| KhusKhus, interview rescoring | 52.11 | 50.47 to 53.86 | 43.11 | 0 | 0.00 |
| KhusKhus, read-speech rescoring | 52.41 | 50.75 to 54.18 | 43.50 | 0 | 0.00 |
| TinyASR-ne, file | 53.11 | 51.55 to 54.84 | 43.92 | 0 | 0.00 |
| GPU transcript selector | 60.66 | 58.45 to 63.52 | 47.62 | 60 | 2.54 |
| Original GPU rescoring | 62.30 | 59.85 to 65.31 | 50.38 | 57 | 2.41 |
| OmniASR 7B v2, Transformers greedy | 65.87 | 63.93 to 67.82 | 47.38 | 96 | 4.06 |
| Kiran Pantha Whisper large v3 | 74.00 | 72.25 to 75.88 | 55.51 | 0 | 0.00 |
| Whisper large v3 | 86.33 | 84.04 to 88.77 | 55.78 | 515 | 21.78 |

The benchmark checks how many of 2,365 Latin-script tokens also appear in the prediction for the same clip, counting repetitions and ignoring order. **None of the compact modes matched any Latin-script tokens.** A phonetic rendering in Devanagari receives no credit for preserving the Latin spelling. The GPU selector matched 60 tokens, up from 57. For technical lectures that need English words in Latin script, NepTrans v4.1 is the stronger result here. See also the [podcast comparison](podcasts.md#a-better-option-for-mixed-speech).

## Offline deployment checks

The [fast CPU checks](fast.md#did-the-faster-code-change-any-words) cover 1,031 development and test recordings per computer on Mac and Linux. In the [GPU timing runs](../results/selector-speed.json), both the CUDA graph and lower-memory runners matched all 726 selector test transcripts exactly.

For the original release, we [compared the native CPU builds](speed.md#across-machines) on the entire FLEURS test set. We then installed the CPU archive in a clean directory on an Apple M5 Pro, repeated setup, verified dependency compatibility and checked every file against its checksum. We blocked network access for the following checks after installation.

- All four paths (file, live replay, rescoring and rescoring with pause splitting) returned no words on 30 seconds of silence or 10 seconds of low-level synthetic noise. They returned text on all six short development recordings and on a 63.9-second joined version. These samples are too small to estimate the false transcription rate.
- File mode and rescoring loaded the same 6.36-second sample as a mono WAV, stereo WAV, 8 kHz FLAC, AAC in M4A, Ogg Opus and MP3. All returned nonempty text without changing the source files. A recording in a different format can produce different text.

On Linux, the original GPU installation using only the listed inference dependencies reproduced the three development transcripts checked with the CLI, including the longest development recording. Its text scorer also reproduced the benchmark's final prediction files byte for byte on PVSpeech, NepTel, both OpenSLR sets and the lecture set. The packaged code and model digests match the tested copies.

## Score verification

For the original release, the [independent scorer](../tests/audit_scores.py) reproduced raw and normalized word and character counts for 105 test runs plus six IndicVoices development runs. These cover 138,368 recording and decoder combinations, including repeated controls. We also recalculated all 17 paired FLEURS differences and intervals by counting how often each prompt appeared in each bootstrap sample. The intervals matched. These checks cover arithmetic and file identity. They cannot establish that the speech labels are correct or that all base model training sets are free of overlap. For the new runs, see the [selector audit](selector-replay.md#check-the-saved-run) and [interview checks](interviews.md#repeat-the-short-clip-experiment).

```sh
python -I -S tests/audit_scores.py results/dev_iv.json results/test_fleurs.json \
  results/test_pvspeech.json results/test_neptel.json results/test_nepbench.json \
  results/test_slr43.json results/test_slr54.json results/test_iv.json
```

The check requires the private manifests and prediction files. The [evaluation plan](protocol.md) lists the steps for regenerating them.
