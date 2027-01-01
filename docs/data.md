# KhusKhus data and provenance

The [training recipe](training.md#replay-the-screening-without-tinyasr-ne) includes a verified way to repeat the Parliament selection without the original quality-control model.

The speech and text files, utterance-level predictions, vocabulary training text and unquantized checkpoints stay in ignored directories. The scripts fetch original sources directly. The public model cards and dataset notices below describe the authors' license statements. An upstream license on one component does not settle the license of the whole trained bundle.

## Speech

| Source | How it was used | Publisher's license |
|---|---|---|
| [Google FLEURS, ne_np](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ne_np) | Train on the official training split. Select on all 305 development recordings. Score all 726 test recordings. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [OpenSLR 54, Nepali ASR](https://www.openslr.org/54/) | Read speech. Preserve the supplied speaker IDs and transcripts. Four speakers are reserved for a diagnostic check. | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [Nepali Parliament DS v2, Kiran Pantha](https://huggingface.co/datasets/kiranpantha/no-filter-raw-NepaliParliamentDSv2/tree/78e292d5372e8d1b458d93b32cc3345545409fe6) | Train on screened parliamentary speech. The original transcripts can be noisy. Never use generated transcripts as replacements. | CC BY 4.0 |
| [AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices#accessing-full-length-audio-files) | Use the five public full-recording Nepali *train* archives and normalized timed segments. These are Indian recordings, including conversational speech. They cannot establish geographic coverage of Nepal. | CC BY 4.0 |
| [OpenSLR 43, Nepali female voices](https://www.openslr.org/43/) | Evaluation only, 2,064 read clips. | CC BY-SA 4.0 |
| [Ampixa Labs NepTel v0.2](https://huggingface.co/datasets/ampixa/neptel/tree/499a12dd6d3c2ef4e20f1c66c3a279828d4284b5/v0.2) | Evaluation only, 78 telephone segments. Resample to 16 kHz without inventing missing high frequencies. | CC BY 4.0 |
| [Ampixa Labs PVSpeech](https://huggingface.co/datasets/ampixa/pvspeech/tree/83dd31d7af18914d4e05554d124740474aba3d94) | Evaluation only, 50 short recordings from two speakers. | CC BY 4.0 |

Google's release has 3,332 training recordings and 1,504 training prompts. The published gender field is male on every dev and test clip. Repeated recordings share a prompt ID. The two test files longer than 30 seconds remain in the denominator. The development-loss loader has 302 examples because of the acoustic duration limit and two labels with out-of-vocabulary characters. Every reported development WER uses all 305, including those three.

The SLR54 archives yielded 157,905 clips, 527 speaker IDs and 154.64 hours before filtering. We reserved 1,105 clips (1.06 h) by grouping known speakers and checking for duplicate PCM. Matching prompts excluded 1,558 more recordings in the initial experiments and 1,591 after adding the IndicVoices evaluation sets. Inherited Nepali weights may have trained on the same voices and prompts. The Bengali and six-language transfers start outside this known Nepali lineage.

For Parliament the first filter removed 193 missing or placeholder references, two empty decodes and 1,549 large disagreements, leaving 25,570 clips. The stricter filter for subsequent full-data experiments removed another six short labels. Both training branches use this screen, including the Bengali initialization. Teacher agreement can favor the teacher's strengths. It cannot certify transcription quality.

For IndicVoices, combine each conversation, its known speakers across sessions and versions, and any identical recordings into connected components. Restrict components used for early experiments to training. Select test and dev groups in a seeded order and remove exact duplicates. The duration limit on individual groups favors shorter conversations. Missing or misleading original speaker identifiers remain possible. Ambiguous labels, unaligned segments and non-primary voices are rejected. The loader removes sound-event tags and English glosses and records the rejection counts. Audio is downmixed, resampled, then written as mono 16 kHz PCM16 FLAC.

The five archives contained 43,698 recordings. Our segmentation retained 215,687 clips totaling 411.96 hours. An initial one-hour target gave just four test speakers and three development speakers. Before either full-corpus training run, we increased the target to eight hours per split and rebuilt the manifests. The [partition check](../results/iv-split.json) verifies that no speaker ID, recording group, clip ID or PCM fingerprint crosses a split. The resulting diagnostic sets cover 19 test and 21 development speakers. Of the 8.10 test hours, 5.79 are extempore speech, 1.61 conversation and 0.71 read speech.

All full training recipes use the same recordings. The hours below describe the available recordings before training samples them with different probabilities.

| Corpus | Recordings | Hours |
|---|---:|---:|
| FLEURS train | 3,319 | 11.145 |
| OpenSLR 54 | 151,900 | 146.494 |
| Parliament | 25,552 | 30.227 |
| IndicVoices | 180,162 | 389.249 |
| Total | 360,933 | 577.115 |

Some recordings in the earlier pilots share short prompts with the later IndicVoices splits. We exclude those prompts from the full training sets. The [retrospective audit](../results/earlier-inputs.json) records the overlaps. Use the speaker diagnostics only for models whose entire training history permits that comparison.

## Text and vocabulary

The rescoring data come from [AI4Bharat IndicCorpV2, Nepali](https://huggingface.co/datasets/ai4bharat/IndicCorpV2/tree/2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f/data). The publisher identifies the dataset as [CC0](https://creativecommons.org/publicdomain/zero/1.0/). The initial 1 GiB experiment used the first 1,073,741,824 bytes and dropped the incomplete final paragraph. It screened all primary evaluation prompts, leaving 3,956,078 unique sentences and 57,566,368 space-delimited words.

The full experiment starts from the complete 14,773,136,386-byte text file. The [filter report](../results/text-filter.json) records the source digest, the eight evaluation manifest digests, 11,196 distinct excluded prompts and the cleaned text digest. Filtering and deduplication left 46,201,130 sentences and 672,892,336 space-delimited words. Each tokenizer can exclude additional sentences for unknown symbols or length.

The filter rejects a paragraph containing a normalized held-out sentence, any shared six-word sequence, a complete three-to-five-word held-out prompt or a shared span of 40 nonspace characters. It also removes obvious contact details, markup, repeated or malformed text and duplicate sentences. This cannot exclude paraphrases or identify all private information. The corpus is never shipped.

[The historical TinyASR-ne checkpoint](baselines.md#historical-checkpoint) supplies full-precision weights and an exported vocabulary. The script reconstructs the local BPE ranks from piece order, validates all 1,056 original global IDs, then appends 32 Latin characters. The original SentencePiece training file and merge history are unavailable. This check establishes the ID mapping, without proving identical segmentation for all possible strings.

The two cross-lingual comparisons initialize from the [Bengali](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/checkpoints/float32/bn) and [Gujarati, Bengali, Punjabi, Sinhala, Odia and Assamese](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/checkpoints/float32/gu-bn-pa-si-or-as) checkpoints from Telegram. Both discard the original vocabulary-specific parameters. The Parliament quality filter used predictions from TinyASR-ne in every branch, so the cross-lingual experiments share this indirect influence from the Nepali model.

## Checks and boundaries

The cuts use normalized training labels. Before building them, exclude all matching held-out IDs, exact PCM16 digests and complete normalized prompts. The independent audit reads the resulting training files and compares those values again. For IndicVoices, the audit checks the decoded PCM against the file name computed at conversion. Record which holdouts existed for each experiment. Supplementary splits added after an experiment require a retrospective audit. These checks cover our adaptation inputs. They cannot establish what an upstream checkpoint saw, detect all near-duplicate audio or prove speaker separation across different corpora.
