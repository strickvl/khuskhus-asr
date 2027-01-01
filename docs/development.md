# Development experiments

These are selection results on 305 FLEURS Nepali development clips containing 5,216 words. The clips cover 146 different prompts. Repeated readings make those measurements dependent. We tried many variants here, so use the held-out results to judge the selected system. WER and CER are percentages. Both use the [same text rules](protocol.md) for all systems.

## What changed the small recognizer

The first experiments adapted the released Nepali checkpoint. Starting with the Bengali weights and training new output layers and a new Nepali tokenizer produced a larger gain. The two paths differ in more than the starting weights, including their symbol inventories and schedules. The [training recipe](training.md) records those differences.

| Model, file mode at beam four | WER | CER |
|---|---:|---:|
| Original TinyASR-ne | 34.53 | 13.46 |
| Nepali adaptation, 15.34-hour pilot | 33.09 | 14.03 |
| Nepali adaptation, 45.57-hour mix | 30.18 | 12.29 |
| Nepali continuation, 192-hour mix | 29.22 | 11.59 |
| Bengali transfer, 192-hour mix | 26.76 | 9.58 |
| Bengali transfer, full pool, 9,600 unfrozen updates | 25.27 | 9.03 |

The hours denote the pool size. The sampler draws some recordings repeatedly and can miss others. See the [transfer scores](../results/transfer-dev.json) and [sampling replay](../results/large-sampling.json). In the full run starting from Bengali, the three lowest validation losses occurred at updates 8,000, 8,800 and 9,600. We averaged those checkpoints before export.

The [full run starting from TinyASR-ne](../results/nepali-full-dev.json) used the same recordings with its own vocabulary and training schedule. After 8,000 updates we averaged the last three checkpoints by validation loss. The straightforward 4-bit export scored 28.89 WER. With activation calibration it reached 28.72 WER and 11.45 CER. Another 800 quantization-aware updates yielded 28.87 WER with the same calibration. The [intermediate exports](../results/nepali-progress-dev.json) show the largest gain between 4,800 and 6,400 updates. The experiments compare complete recipes. They cannot isolate the effect of the source language alone.

The [six-language control](../results/indic-comparison-dev.json) used exactly the same tokenizer, training cuts, schedule and activation calibration as the Bengali transfer. At [1,600, 4,800 and 7,200 unfrozen updates](../results/indic-progress-dev.json), Bengali led by 3.35, 2.97 and 2.01 WER points. After averaging the final three checkpoints in each run, Bengali scored 24.81 versus 25.84 for the multilingual start. The difference narrowed to 1.04 points and the paired 95% interval for Bengali minus multilingual was −2.11 to +0.04. This motivated continuing the Bengali run. It does not establish that Bengali initialization will always work better.

### Vocabulary size

We repeated the first Bengali training schedule with twice as many Nepali pieces. The two workers' ordered batch hashes in the [3,072-piece run](../results/large3k-exposure.json) matched the [1,536-piece sampler replay](../results/large-sampling.json). Each saw the same estimated 323,310 distinct recordings across both workers, totaling 471.66 hours. Only the later run recorded hashes at the optimizer.

| Local pieces | WER at 4,800 updates | WER at 7,200 | Averaged INT4 WER | Activation-calibrated WER | With adapted text model |
|---|---:|---:|---:|---:|---:|
| 1,536 | 26.28 | 25.94 | 25.27 | 24.81 | 21.40 |
| 3,072 | 27.82 | 26.19 | 25.71 | 25.04 | 21.45 |

The [intermediate scores](../results/vocabulary-progress-dev.json) use individual INT4 exports. We [averaged the final three checkpoints](../results/vocabulary-dev.json) in each run, then compared the exports and [repeated the text calibration](../results/vocabulary-text-dev.json) with a trigram for each vocabulary. After activation calibration, the larger vocabulary made 12 more word errors, a difference of +0.23 points with a 95% interval from −0.77 to +1.29. The model file grew by 1.41 MiB and the trigram grew from 8.73 to 25.66 MiB. The larger vocabulary showed no clear advantage.

### Removing OpenSLR 54

We removed OpenSLR 54 from tokenizer training and speech adaptation, and sampled Parliament and IndicVoices more frequently. The available pool fell to 430.62 hours. [Both workers matched the sampler replay](../results/noslr-exposure.json) over all 9,600 unfrozen updates, visiting 204,327 distinct examples or 412.35 hours. Parliament screening still used TinyASR-ne.

The [4,800 and 7,200 update checkpoints](../results/noslr-progress-dev.json) reached 28.59 and 27.89 WER. After averaging the final three checkpoints, [activation calibration](../results/noslr-dev.json) gave 26.63 versus 24.81 with all four sources. This is 95 additional errors, or +1.82 points with a 95% interval from +0.82 to +2.82. The comparison changes both the speech mixture and the learned vocabulary. It does not isolate a causal effect of the additional hours.

### Continuing the Bengali transfer

The [next run](../results/extend-checkpoints-dev.json) started from the averaged weights, introduced a fresh learning-rate schedule and changed the sampling weights and order. The first checkpoint gave worse results. By update 19,200 the standard INT4 export made 47 fewer word errors than the best initial transfer export. The paired difference was −0.90 points with a 95% interval from −1.70 to −0.12. We inspected several checkpoints on this set, so that interval is descriptive.

| Additional updates | Standard INT4 WER | Activation-calibrated INT4 WER |
|---|---:|---:|
| 0 | 25.27 | 24.81 |
| 1,200 | 27.59 | |
| 4,800 | 26.65 | |
| 9,600 | 25.73 | |
| 14,400 | 25.15 | 24.39 |
| 19,200 | 23.91 | 24.25 |
| 21,600 | 24.08 | |
| 22,800 | 23.93 | |
| 24,000 | 24.16 | |

Empty cells indicate an export we did not evaluate. At update 14,400 the [second pass](../results/extend-text-progress-dev.json) with the 192-wide text model gave 21.09 WER, versus 20.95 using the 512-wide text model. At update 19,200 the corresponding scores were 21.13 and 20.97. Within each pair the acoustic model was identical.

The [three lowest validation losses](../results/history/bn-extend-full.json) came at 22,800, 21,600 and 24,000 updates. [Averaging the three checkpoints](../results/extend-averaged-dev.json) before compression gave 24.06 WER with the standard INT4 export. Fitting the quantization scales reduced this to 23.83 WER and 8.46 CER. Activation calibration gave 23.87 WER and 8.39 CER. Only two word errors separated these methods. Compared with the best 9,600-update export, fitted scales after extended training gave 51 fewer word errors, a difference of −0.98 points with a 95% prompt bootstrap interval from −1.78 to −0.20.

Another [1,200 quantization-aware updates](../results/history/bn-extend-qat.json) gave 24.69 WER with the default export and 24.50 with activation calibration. Neither improved on fitting the scales directly.

The [offline text comparison](../results/extend-text-dev.json) gave 20.82 WER for the fitted-scale model and 20.76 for the activation-calibrated model with the adapted 192-wide Transformer. The CPU ONNX and PyTorch scorers agreed on all 305 transcripts for the fitted-scale model. Increasing the width to 512 gave 20.69 and 20.61 WER respectively. That improvement of seven or eight word errors came with about six times as many text parameters.

### Final update on training transcripts

We compared [two objectives](training.md#short-final-speech-update) on the same 37.565 hours of the original pool. Both started from the averaged extension weights. The pilot used 1,500 examples before filtering. The [full comparison](../results/refinement-dev.json) used 24,285 after filtering.

| Objective | Standard INT4 WER | Fitted scales WER | Activation-calibrated WER |
|---|---:|---:|---:|
| Before this update | 24.06 | 23.83 | 23.87 |
| Expected word edits with a reference penalty | 24.73 | 24.31 | 23.93 |
| Reference transcription only | 23.89 | 23.77 | 23.64 |

With activation calibration, the reference-only control made 15 fewer word errors than the expected-edit model. Its paired difference was −0.29 points, with an interval of −0.85 to +0.28. It made ten fewer errors than the previous best fitted-scale export. These small differences do not establish that one training objective is generally better.

The [incremental replay](../results/refinement-stream-dev.json) finished at 23.60 WER and 8.42 CER. All 305 recordings produced a preview. Median audio consumed before the first preview was 1.28 seconds. The [offline second pass](../results/refinement-text-dev.json) reached 20.69 WER with the adapted 192-wide text model and 20.46 with the 512-wide text model. The grouped estimates were 20.76 and 20.82 respectively. The 192-wide export reproduced every PyTorch transcript on the Linux CPU.

On an [independent macOS build](../results/portable-ref-dev.json), the same files scored 23.68 WER in file mode, 23.83 for live finals and 20.57 with rescoring. The Mac and Linux transcripts differed on 30, 34 and 22 recordings respectively. Small differences in the aggregate can hide many changes to individual predictions.

We [repeated file recognition on Linux with four threads](../results/threads-dev.json) to match the final evaluation. The original development runs used three. All 305 transcripts matched for both the reference-only model and the basic 9,600-update Bengali transfer. The reference-only repeat also added a warm-up.

Before freezing the recognizers we changed the two Rust input readers to parse four-byte samples with fixed-size arrays. We rebuilt both programs and [repeated the seven compact development runs](../results/runtime-replay.json) on Linux. Every transcript in the five file-mode runs matched. In live replay the final transcript changed on three recordings for KhusKhus and two for TinyASR-ne. WER went from 23.60 to 23.77 and from 34.55 to 34.59 respectively. Live decoding depends on [elapsed processing time](speed.md#how-to-read-the-report). Load differed, so the repeats cannot isolate an effect of the build. The selection uses the second run for all seven entries.

### Compact selection

Of the exported four-bit models, the reference-only refinement with activation calibration had the lowest standalone file WER at beam four. We selected this same 35.27 MiB file for all three modes. For offline use we chose the adapted 192-wide text model because its grouped estimate was slightly better than that of the larger one. The test recordings played no part in this choice.

## Compression

The [compression comparison](../results/bn-compression.json) uses the same full Bengali transfer. The quantization-aware variants update weights for another 800 steps. The other exports use identical floating-point weights. Activation calibration uses only training waveforms.

| Export | WER | CER |
|---|---:|---:|
| Default INT4 | 25.27 | 9.03 |
| INT4 with fitted scales | 25.50 | 9.11 |
| INT4 with activation calibration | 24.81 | 8.87 |
| Quantization-aware training, default INT4 | 25.35 | 8.91 |
| Quantization-aware training and activation calibration | 25.27 | 8.95 |
| INT8 | 24.65 | 8.77 |

The 35.27 MiB activation-calibrated export made eight more word errors than the 63.68 MiB INT8 version. We kept both as references while optimizing the small model.

The [binary inventory](../results/size-dev.json) covers the reference-only refinement and the original TinyASR-ne release. In the refinement, the training checkpoint stores 65,480,801 parameters. The TZF7 exporter drops four training-only tensors and retains 63,872,033 values. Of these, 59,240,448 use four bits, 3,145,728 use eight bits and 1,485,857 use float32. There are also 943,360 float16 scale values. We parsed all 570 tensors and 1,568 tokenizer entries in the actual file and checked the retained count against the floating-point checkpoint.

The [incremental replay](../results/stream-large-dev.json) of that 4-bit export produced at least one partial transcript on each of the 305 development recordings. The median first partial came after 1.28 seconds of audio. The live session finished at 24.77 WER, versus 34.55 for TinyASR-ne. The paired difference was −9.78 points with a 95% prompt bootstrap interval from −11.39 to −8.18. Preview timing measures audio consumed, and the final pass may revise those previews.

## Offline text scoring

We gave the original Nepali recognizer and the activation-calibrated Bengali transfer the same text model and search budget. Their acoustic tokenizers require different trigram tables, built from the same screened text. Both use 32 beams, up to 64 final candidates and a 192-wide Transformer adapted to the spellings in unique training prompts. Each model gets the same calibration grid. The CPU ONNX implementation selected the same 305 transcripts as its PyTorch reference for each model.

| System | WER | CER |
|---|---:|---:|
| Original TinyASR-ne with text scoring | 28.34 | 11.93 |
| Bengali transfer with text scoring | 21.40 | 8.18 |

At beams 8, 16 and 32 the [offline results](../results/text-dev.json) were 22.12, 21.55 and 21.40 WER respectively. Holding out groups of prompts during calibration raised those estimates to 22.32, 22.12 and 21.80. This cross-validation covers the two calibration parameters. Choosing architectures on this same development set can still make the results optimistic.

The [decoder check](../results/tdt-parity-32.json) compared all 19,520 ranked alternatives from a separate 7,200-update checkpoint before and after the search optimization. Every string and score agreed. Across machines, [the same 9,600-update models](../results/portable-bn-dev.json) gave 24.81 and 24.94 standalone WER on Linux x86-64 and macOS ARM64. With text scoring those values were 21.40 and 21.41. The two hosts differed on 30 standalone outputs and 22 rescored outputs.

We repeated the [exact search check at beam 64](../results/tdt-parity-64.json). All 39,040 ranked alternatives agreed in both content and score. Execution times were excluded from the equality check. These tests apply to the pinned builds and files used here.

### Text model size and training mix

The [512-wide text model](../results/text-capacity-dev.json) improved next-token perplexity on a reserved sample of news and web text from 36.58 to 24.71 relative to the 192-wide model. For the Bengali transfer, the best of these larger variants reduced word errors by nine out of 5,216 words, from 21.40 to 21.22 WER. The grouped estimates were 21.80 and 21.65. For TinyASR-ne the larger model reached 28.24 versus 28.34. All of these figures use the PyTorch CPU scorer. Given the small differences, we prioritized the smaller model for the offline build.

We also [tested text adaptation](../results/mix-lm-dev.json) on the training transcripts from all four speech datasets. Filtering and deduplication left 256,029 prompts. One pass with an equal token budget of replay text reached 21.80 WER. Two further passes over the 1,500 unique FLEURS training prompts with replay reached 21.49. Adapting only on the FLEURS prompts reached 21.40. These results concern read speech. They do not measure conversational performance.

With the same small text model adapted to FLEURS, the 8,000-update recognizer initialized from TinyASR-ne reached 25.25 WER. This still trailed the Bengali transfer with the same search settings by 3.85 points.

## Larger recognizer

The [OmniASR pilots](../results/accuracy-pilots.json) compare direct adaptation with wider search and an independently trained Nepali text model. The first epoch of decoder LoRA increased greedy WER from 21.22 to 21.34. An augmented run reached 22.60. At the same four-beam setting with a text model, unmodified OmniASR reached 19.36 versus 19.94 with the first adapter. We therefore kept the unmodified recognizer as a candidate and tested further changes separately.

At 20 beams the unmodified speech model scored 21.09 before rescoring and 18.58 with the 192-wide Transformer trained on the full filtered text. These are offline GPU experiments. They do not measure the small CPU recognizer.

The [larger text model comparison](../results/accuracy-text-dev.json) gave 18.63 WER on the same 20 beams. When we averaged token probabilities in log space across three playback speeds and kept six beams, the smaller and larger text models reached 18.71 and 18.77 respectively.

The [unmodified recognizer on a training-split sample](../results/omni-train-probe.json) had 5.72 WER on 305 recordings with distinct prompts. Greedy decoding on 305 development recordings had 21.22 WER. The splits differ in recording and speaker mix. The [Omnilingual ASR paper, section 5.7.2](https://arxiv.org/pdf/2511.09690#page=29) includes FLEURS in the ASR training mixture. The difference is consistent with prior exposure. It cannot identify which particular examples the v2 checkpoint saw. We did not fit recognition scores on the training sample.

The [first character-model experiment](../results/char-first-dev.json) used a 384-wide LSTM during the 12-beam search. This yielded 19.79 WER. Rescoring the finished candidates with the 512-wide text Transformer yielded 18.23. The paired difference versus the previous 20-beam result with the smaller Transformer was −0.35 points, with a 95% prompt bootstrap interval from −0.80 to +0.13. These runs differ in both search width and text scoring.

The [audio adapter](../results/audio-adaptation-dev.json) trained 1,048,576 parameters in the last 16 encoder layers. One epoch used 8,070 recordings, totaling 17.15 hours, from the four audited speech sources. The decoder remained frozen. After 611 updates the development loss fell from 0.2863 to 0.2607. Greedy WER rose from 21.22 to 21.41, a difference of +0.19 points with a 95% prompt bootstrap interval from −0.39 to +0.84. We retained the original speech weights.

The [beam cache check](../results/gpu-cache-check.json) tested a way to share the audio prompt across beams while keeping separate generated text states. With three speeds and six beams, seven recordings had 42 identical alternatives in the same order with identical scores. Peak reserved GPU memory was 19.06 GiB with sharing and 23.04 GiB without. Both runs used the same slow-down limit on the 39.9-second recording. A comparison against an earlier build without this limit disagreed on that recording.

The [character Transformer](../results/char-transformer-dev.json) reduced first-pass WER to 19.38 with 12 beams, weight 0.2 and a bonus of one per character. The 192-wide text model then reached 18.04 WER with a grouped estimate of 18.33. The 512-wide text model reached 18.08 and 18.50. Without character fusion, increasing the search to 32 beams and using the larger text model reached 18.29. The comparison motivated trying searches that can disagree about a word before the final vote.

### Choosing the GPU decoder

We ran [ten searches](../results/accuracy-finalists-dev.json) from development audio, checked the complete candidate lists and [calibrated two text models for each](../results/accuracy-tuning-dev.json). Each recognizer uses the same original OmniASR speech weights. For the pooled searches it runs independently on normal, slower and faster versions of each recording. The character model can help all three searches or just the normal-speed one. The final text model ranks completed transcripts.

| Three speeds, eight beams per speed | Text width | First pass WER | Final WER | Grouped WER | Final CER |
|---|---:|---:|---:|---:|---:|
| No character model | 192 | 20.71 | 18.10 | 18.21 | 5.93 |
| No character model | 512 | 20.71 | 17.93 | 17.93 | 5.91 |
| Character weight 0.4 at all speeds | 512 | 18.56 | 17.35 | 17.62 | 5.99 |
| Character weight 0.4 at normal speed | 512 | 19.38 | 17.47 | 17.56 | 5.86 |
| **Character weight 0.4 at normal speed** | **192** | **19.38** | **17.48** | **17.48** | **5.87** |

We chose the last row before test decoding. It made 912 word errors against 905 for the lowest fitted WER. The difference was +0.13 points with a 95% prompt bootstrap interval of −0.52 to +0.77. In return it made 42 fewer character errors, gave the lowest grouped WER and used a final text model with 4.62 million parameters instead of 29.37 million. This saving concerns the text model only. The speech model still requires a large GPU.

The chosen system made 195 fewer word errors than greedy recognition and 168 fewer than the unmodified recognizer searching the same three speeds. Removing the character model while retaining the same final text model cost 32 words after recalibration. These comparisons describe development speech and share selection data. None of the 20 fitted combinations failed to produce a complete hypothesis on any of the 305 clips.
