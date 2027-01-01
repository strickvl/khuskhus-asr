# Training recipe

This is a research workspace. No training or evaluation command logs into a model hub or uploads checkpoints. Run from the repository root in Bash. See [data sources](data.md) and [the evaluation plan](protocol.md) before beginning a new comparison.

Work in a fresh copy of the source tree without the recorded `results/`, model files or data directories. The scripts write new results with the same names, and the final selection refuses to overwrite an existing record. Retain the original results separately. The complete set of experiments used about 300 GiB in the working directory on top of shared model and package caches. Allow additional room for extraction and temporary files.

For inference or verification alone, use the [CPU quickstart](../README.md#transcribe-a-recording) and the [test-only download](baselines.md#reproduce-khuskhus-on-a-cpu). They require no training inputs.

## Replay the screening without TinyASR-ne

The historical TinyASR-ne checkpoint is [no longer available to us](baselines.md#historical-checkpoint). It supplied a quality check for Parliament and a comparison branch. The released speech weights start from Bengali. To train that branch from public inputs, use the [environment](#environment) through the two `export` lines. Then substitute the following commands for `data.sh download`, `primary` and `full`.

```bash
python scripts/download.py fleurs neptel pvspeech slr43 parliament slr54-index bn
python scripts/archives.py slr54 --workers 4
python scripts/archives.py iv --workers 3
python scripts/prepare.py fleurs neptel pvspeech slr43 parliament
bash scripts/data.sh full-replay
```

The [saved screen](../configs/parliament-screen.json) lists 1,750 excluded zero-based row positions in the pinned Kiran Pantha Parliament v2 dataset. It contains no text, audio, speaker IDs or teacher output. We checked the list against the original decisions on all 27,314 rows. The replay verifies the input digest, retains the original labels, recomputes audio fingerprints and refuses any change to the expected output digest. It reproduced all 25,564 retained rows byte for byte. Further duration, overlap and text filters leave 25,552 for training.

Follow the order below with four changes.

1. In [full audio experiments](#full-audio-experiments), start at `bash scripts/bengali.sh data large`. Skip the historical `train_full.sh` branch and sampling reports for `data/cuts/full`. Run the extension and the calibrated export as usual.
2. In [language models](#language-models), use the full text preparation, the 192-wide Transformer and its adaptation, and the trigram built from `data/tok_large`. Skip `data/tok_ne` and `parent_control.py`.
3. Prepare the code-switch diagnostics and run the [short speech update](#short-final-speech-update). For the compact [development decodes](#matching-development-runs-for-the-compact-models), skip the parent loop and the final call that takes `"$parent"`. The selected speech export is `models/mwer-ref-act.tzf.gz` and the scoring folder is `models/refact-tfsa/`.
4. Evaluate your exports directly with `scripts/evaluate.py --model` and optionally `--rescore`. The original comparison, including the historical control in `scripts/freeze.py`, still requires its exact files. We verified the replay of the input filter. We did not retrain the full model a second time for this check.

## Reproduction order

The original experiments used the following order. The full historical comparison needs the cached TinyASR-ne files.

1. Prepare the [environment](#environment) and primary speech data. The early [small experiments](#compact-model) and [trial](#cross-lingual-control) are optional.
2. Run the first [full audio block](#full-audio-experiments). The two training branches provide the adapted tokenizer for the TinyASR-ne control and the Bengali transfer used by KhusKhus. Run the extension through `bash scripts/extend.sh train`, then export `bn-large-act` as shown there. The quantization-aware, multilingual and alternate vocabulary comparisons are optional.
3. Run the first [language model block](#language-models) before adding the code-switch manifest. At this stage the full web text filter should see exactly the original eight development and test manifests. Then [prepare and audit the code-switch track](protocol.md#code-switching-stress-test).
4. Run the [short speech update](#short-final-speech-update) and [compact development decodes](#matching-development-runs-for-the-compact-models). Only the reference-only full run contributes to the final compact weights. The two speech objectives use the same list of examples.
5. To reproduce the larger system, download and verify the OmniASR base, train the character Transformer in [accuracy experiments](#accuracy-experiments) and run the [selected GPU system](#selected-gpu-system). The adapter and LSTM experiments are optional.
6. Prepare the [primary and supplementary comparisons](baselines.md) and follow the [frozen evaluation](protocol.md#frozen-runs-and-reports). Keep the generated files on the same host until evaluation is complete.

## Environment

The training host runs Linux on x86-64 with two 24 GiB RTX 4090s. Use CUDA 12.8-compatible drivers, Python 3.12, uv, a recent stable Rust compiler, Git, curl, gzip and enough local scratch space for downloads, decoded recordings and checkpoints. The reference setup uses PyTorch 2.9.1, a matching k2 wheel and pinned Icefall, TinyASR and Telegram training sources. The training scripts descend from the TakTak ASR pipeline.

The original training environment had the correct tensor libraries but lacked several ancillary dependencies declared by Icefall. The clean requirements install those and use pypinyin 0.50.0, python-dateutil 2.9.0.post0 and tabulate 0.9.0. The earlier environment used 0.56.0, 4.0.0 and 0.10.0 respectively. A fresh install passed `uv pip check` and reproduced the calibrated INT4 export from update 7,200 of the Bengali transfer byte for byte. This verifies export compatibility. Stochastic GPU training can still differ between runs.

```sh
bash scripts/setup.sh train
bash scripts/setup.sh nbest
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
bash scripts/data.sh download
bash scripts/data.sh primary
```

`data.sh download` includes the full speech archives, model initializations and a 1 GiB Nepali text sample. Downloading these files alone needs more than 110 GB. The `primary` step splits the QA pass over Parliament into four disjoint files. It scores them with the same unmodified source checkpoint. The resulting quality filter either keeps the original transcript or drops the clip. Logs and individual hypotheses stay private.

## Compact model

To reproduce the first experiments, run the early speech and text steps **before** creating the final IndicVoices splits. For the original 1 GiB text comparison the exclusion list consisted of FLEURS dev and test, NepTel, PVSpeech and OpenSLR 43. The later OpenSLR 54 and IndicVoices speaker diagnostics require a newly filtered LM.

```sh
bash scripts/data.sh text
bash scripts/data.sh pilot
CUDA_VISIBLE_DEVICES=0 bash scripts/pilot.sh
CUDA_VISIBLE_DEVICES=0 bash scripts/diverse.sh train
bash scripts/diverse.sh average
CUDA_VISIBLE_DEVICES=0 bash scripts/diverse.sh qat
CUDA_VISIBLE_DEVICES=0 bash scripts/slr.sh smoke
CUDA_VISIBLE_DEVICES=0 bash scripts/slr.sh train
CUDA_VISIBLE_DEVICES=0 bash scripts/slr.sh qat
python scripts/check_cuts.py --pilot --out results/earlier-inputs.json pilot diverse slr-mix
```

Each stage samples Lhotse cuts in proportion to the desired audio share divided by mean clip duration. An update consumes a variable number of utterances. Hours below count unique recordings before repeated sampling. Selection uses development loss at a fixed 16-frame chunk and 128-frame left context to shortlist checkpoints, then actual decoded development WER. The early runs precede the explicit seeding of Lhotse's speed transform. Even with fixed seeds, floating-point reductions and CUDA kernels may produce different checkpoints.

| Experiment | Start | Unique hours | Requested shares by duration | Updates |
|---|---|---:|---|---:|
| Pilot | TinyASR-ne with the extended vocabulary | 15.34 | FLEURS 70%, IV 30% | 1,500 |
| Diverse | Same starting point | 45.57 | FLEURS 36%, Parliament 48%, IV 16% | 3,000 |
| Read speech | Average of the three lowest-loss eligible diverse checkpoints | 192.08 | FLEURS 25%, SLR54 43%, Parliament 24%, IV 8% | 1,500 |

Training uses AdamW with separate learning rates for the vocabulary-dependent layers, BF16 autocast, a cosine schedule and a pruned token-and-duration transducer objective. For read speech, 18% of training examples receive an 8 kHz round trip and 30% receive random gain. The QAT experiments simulate the export's integer weight quantization and freeze the decoder and joiner. The `ptq` files instead quantize the averaged floating-point weights directly at export.

## Cross-lingual control

The independent control starts with the Bengali checkpoint of [Telegram TinyASR](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239), strips the seven vocabulary-dependent tensors and learns a fresh Nepali BPE. The `trial` data below reproduce the early control during the larger downloads. Use an unused tokenizer directory each time.

```sh
python scripts/make_encoder_init.py --src data/raw/bn/model.safetensors --dst data/init/bn.pt
python scripts/partition.py parliament
python scripts/corpus.py --pilot --tag trial --tok data/tok_trial --new-vocab 1536 \
  fleurs=0.16 slr54=0.53 parliament=0.23 iv=0.08
bash scripts/bengali.sh smoke trial
bash scripts/bengali.sh heads trial
bash scripts/bengali.sh full trial
```

The two-GPU smoke test checks that new heads initialize, an exported checkpoint reloads and three development clips decode. A largely blank transcript at this point is expected. The first 1,000 updates align the new vocabulary with a frozen encoder. The next 4,800 updates train all weights. Validation runs at fixed intervals. The script averages eligible checkpoints and exports a compressed TZF model.

For the first `trial` head alignment, the distributed validation sampler duplicated a single record to keep the number of batches equal on both ranks. We measured 303 visits to 302 different clips at a maximum batch duration of 310. The subsequent full training stage covered 302 once each. The current loader assigns alternating validation records to the ranks, runs each model replica independently and sums the losses and frame counts. The same 302 IDs now appear once across the ranks for all eight corpus and duration combinations checked. The separate WER evaluation has always used all 305 clips.

## Full audio experiments

Start with `download` and `primary` above. The full pipeline requires the five IndicVoices archives and all eight held-out manifests. Use a fresh directory for each training stage. The exported checkpoints contain the model weights and step. Passing one to `--init` restarts learning rates, the optimizer and the data order. It does not exactly resume an interrupted run.

```sh
bash scripts/data.sh full
bash scripts/train_full.sh data
bash scripts/train_full.sh smoke
bash scripts/train_full.sh train
bash scripts/train_full.sh qat
bash scripts/bengali.sh data large
bash scripts/bengali.sh smoke large
bash scripts/bengali.sh heads large
bash scripts/bengali.sh full large 9600
bash scripts/bengali.sh qat large
```

The inherited Nepali model has 1,088 global entries after extending its vocabulary. The Bengali transfer learns 1,536 local pieces and uses a shared block of 32. The export validates the tokenizer fingerprint on new checkpoints. Each two-GPU process sees a disjoint stream of training cuts. Progress lines show the local training loss on rank zero. Validation loss is aggregated over both ranks.

Run the six-language transfer against the same large corpus, tokenizer, initial head seed and schedule. Both cross-lingual runs transfer 567 tensors and initialize seven vocabulary-dependent tensors from scratch. This comparison varies only the source weights, subject to GPU training variability.

```sh
python scripts/download.py indic
python scripts/make_encoder_init.py --src data/raw/indic/model.safetensors --dst data/init/indic.pt
bash scripts/bengali.sh smoke large 9600 indic
bash scripts/bengali.sh heads large 9600 indic
bash scripts/bengali.sh full large 9600 indic
```

For the vocabulary comparison, keep the same training IDs, weights, validation order and Bengali initialization. Increase the local vocabulary to 3,072 pieces, then repeat the independent input checks. The number of output symbols changes, so the newly initialized heads have different shapes. Build the matching trigram after the full text filter has run.

```sh
python scripts/corpus.py --tag large3k --tok data/tok_large3k --new-vocab 3072 \
  fleurs=0.16 slr54=0.28 parliament=0.16 iv=0.40
python scripts/check_cuts.py --workers 4 --out results/large3k-inputs.json large3k
python scripts/sampler_coverage.py --mix data/cuts/large3k/mix.json --duration 195 \
  --steps 9600 --seed 42 --out results/large3k-sampling.json
bash scripts/bengali.sh smoke large3k
bash scripts/bengali.sh heads large3k
bash scripts/bengali.sh full large3k 9600
python scripts/piece_lm.py --source data/lmfull/ne.txt --workers 4 \
  --tokenizer data/tok_large3k/ne/tokenizer.model --dest data/lmfull/large3k-ngram
```

In the trigram file, the key for three consecutive symbols is the integer `(a * vocab + b) * vocab + c`. At 3,104 symbols this can exceed 32 bits. The writer uses 64-bit keys and the format marker `NE02` for these tables. It sorts observed triples to count them without allocating space for every possible triple. The reader also supports the original 32-bit `NE01` tables.

The `noslr` comparison removes OpenSLR 54 from both tokenizer training and speech adaptation. It uses the same Bengali initial weights, with more frequent sampling from Parliament and IndicVoices. The Parliament screening step still uses TinyASR-ne. This experiment measures the effects of changing the training pool and its mixture. It cannot answer how the source licenses apply to trained weights.

```sh
python scripts/corpus.py --tok data/tok_noslr --tag noslr --new-vocab 1536 \
  fleurs=0.16 parliament=0.20 iv=0.64
cp data/cuts/noslr/audit.json results/noslr-corpus.json
python scripts/check_cuts.py --workers 4 --out results/noslr-inputs.json noslr
python scripts/sampler_coverage.py --mix data/cuts/noslr/mix.json --duration 195 \
  --steps 9600 --seed 42 --out results/noslr-sampling.json
bash scripts/bengali.sh smoke noslr
bash scripts/bengali.sh heads noslr
bash scripts/bengali.sh full noslr 9600
python scripts/piece_lm.py --source data/lmfull/ne.txt --workers 4 \
  --tokenizer data/tok_noslr/ne/tokenizer.model --dest data/lmfull/noslr-ngram
```

The 577.12 hours are the available pool. Replay the two samplers on CPU to estimate how much distinct speech each unfrozen training schedule visits. The replay uses the same rank assignment, duration buckets, source weights and seeds. It counts original recording durations before speed perturbation and omits the separate head and quantization stages. For the first two runs these figures are estimates. We began recording the batch digests for the extension.

```sh
python scripts/sampler_coverage.py --mix data/cuts/large/mix.json --duration 195 \
  --steps 9600 --seed 42 --out results/large-sampling.json
python scripts/sampler_coverage.py --mix data/cuts/full/mix.json --duration 220 \
  --steps 8000 --seed 771 --out results/full-sampling.json
```

In the first Bengali transfer run the sampler replay visited roughly 472 distinct hours, including 284 of the 389 available IndicVoices hours. To reach the rest, the extension reorders the same training rows, keeps the tokenizer and validation order fixed, halves the target FLEURS share from 16% to 8%, and starts a new schedule from the averaged full-precision weights. Run the independent overlap audit again before fitting.

```sh
bash scripts/extend.sh data
bash scripts/extend.sh coverage
bash scripts/extend.sh smoke
bash scripts/extend.sh train
bash scripts/extend.sh qat
```

For the extension, each data loader keeps the ordered recording IDs before augmentation and checks that every example produced features. After each optimizer update the trainer adds that batch to a running SHA-256 digest on the corresponding GPU process. This excludes prefetched batches still in the queue when training ends. The script compares both digests, the total draw count, the input mix and the schedule against the CPU replay before writing `results/extend-exposure.json`. This checks which examples reached the optimizer. It does not establish that the floating-point updates will be identical across runs.

The [two GPU logs matched the replay](../results/extend-exposure.json) over all 24,000 updates. The extension used 359,395 of 360,933 available recordings. Repetitions brought the total to 938,174 examples or 1,367.34 hours measured at the original playback speed. The unvisited 1,538 recordings were all from IndicVoices. The two runs overlap, so their distinct hours cannot be added.

| Source | First 9,600 updates, estimated distinct hours | Next 24,000 updates, verified distinct hours |
|---|---:|---:|
| FLEURS | 11.14 | 11.14 |
| OpenSLR 54 | 146.36 | 146.49 |
| Parliament | 30.22 | 30.23 |
| IndicVoices | 283.93 | 382.08 |
| Total | 471.66 | 569.95 |

For INT4, the default exporter uses each group's maximum absolute weight divided by seven. The optional `--fit-scales` searches nearby scales, rounds them to the precision the runtime reads and keeps a change only when it reduces squared reconstruction error. It changes neither the bit layout nor the decoder. Compare both exports with `--no-int4` (INT8) on the same development manifest.

An alternative, `--activation-cuts`, runs 192 audited FLEURS training recordings through the float encoder on CUDA. It selects recordings by hashing their relative paths, makes no reference to their transcripts and runs the same chunk and left-context sizes as validation. The exporter collects the input second moments of the 159 encoder matrices that use INT4. Following [Frantar et al., GPTQ](https://arxiv.org/abs/2210.17323), it propagates rounding error to the remaining columns using a Cholesky factor of the inverse damped second moment. Damping adds 0.1 times the mean diagonal to each diagonal element.

This implementation keeps the fitted FP16 group scales and compares both rounded solutions per output channel. It keeps the original fitted row whenever compensation fails to reduce the estimated layer error. A lower calibration error does not guarantee a better transcription. Score the actual packed file on development speech after export.

```sh
python scripts/export_zapformer.py exp/bn-large/full/soup.pt data/tok_large \
  models/bn-large-act.tzf.gz --activation-cuts data/cuts/large
python scripts/evaluate.py --name bn-large-act --model models/bn-large-act.tzf.gz \
  --beam 4 --threads 3 data/manifests/dev_fleurs.jsonl
```

## Short final speech update

We compared two objectives using the same supervised recordings. Each update starts from the same model family and uses its learned Nepali tokenizer. The reference-only control maximizes the probability of the source transcription. The other objective follows the [minimum word error approach](https://arxiv.org/abs/2007.13802) using a fixed set of alternative transcripts. A beam search from the earlier model supplies the alternatives. This keeps them identical in both runs.

Prepare the [supplementary code-switch evaluation](protocol.md) first so the overlap check includes all nine development and test sets. The script reuses the audited training cuts. It draws all 3,319 FLEURS training recordings and about nine hours from each of the other three sources. The resulting 24,635 examples already belong to the existing pool. We checked the list against the evaluation IDs, normalized prompts and waveform hashes. The preparation step verifies the digest of each training list.

```sh
python scripts/mwer.py --prepare
python scripts/nbest.py --name risk-bn --model models/bn-large-act.tzf.gz \
  --beam 6 --k 8 --threads 3 data/risk/train-risk-{probe,pilot,all}.jsonl
python scripts/mwer.py --data probe --features-only
export PYTORCH_ALLOC_CONF=expandable_segments:True
python scripts/mwer.py --data pilot --seconds 80 --batch 16 --out exp/mwer-full-pilot
python scripts/mwer.py --data pilot --seconds 80 --batch 16 --reference-only --out exp/mwer-ref-pilot
python scripts/mwer.py --data all --seconds 64 --batch 12 --out exp/mwer-full
python scripts/mwer.py --data all --seconds 64 --batch 12 --reference-only --out exp/mwer-ref
python scripts/export_zapformer.py exp/mwer-ref/final.pt data/tok_large \
  models/mwer-ref-act.tzf.gz --activation-cuts data/cuts/extend
python scripts/evaluate.py --name mwer-ref-act --model models/mwer-ref-act.tzf.gz \
  --beam 4 --threads 3 data/manifests/dev_fleurs.jsonl
```

We drop recordings longer than 23 seconds and examples with more than two initial word errors when the initial error rate also exceeds 60%. Each remaining example needs a tokenizable reference and three distinct alternatives with at least one error between them. The filter kept 24,285 examples or 37.565 hours. It favors speech that the earlier model can already recognize. An improvement here might not generalize to noisy speech.

Both runs restart from `exp/bn-extend/full/soup.pt` and take 2,716 AdamW steps. We use 16-frame chunks, 128 frames of left context, no dropout, no speed augmentation and a peak learning rate of 0.000003. Each candidate gets a separate pruned token-and-duration transducer loss. The first batch checks that their sum matches the original TinyASR loss function. The word-error run converts the negative losses to probabilities with temperature 1.5. It minimizes the expected number of word edits plus 0.02 times the reference loss. Only the reference column contributes a gradient in the control. The pilot has 1,500 examples before filtering and uses a larger batch budget. Its weights do not enter either full run.

The training run used an experimental copy of the script. We then put the reference-only switch inside the objective function, added input checks and made the full-run settings the defaults. On 192 synthetic cases the earlier and current objectives returned identical losses, diagnostics and gradients with respect to the candidate costs. We also [repeated three GPU steps](../results/refinement-replay.json) twice with each version. The first batch matched the upstream loss, but an elementwise comparison of the resulting weights at absolute tolerance 0.000001 failed. Even two runs of the original script differed by up to 0.0000085. The largest difference across versions was 0.0000088 or less. These checks cover the short replay only. Use the evaluated weight hashes for exact artifact identity.

## Language models

```sh
bash scripts/data.sh text-full
CUDA_VISIBLE_DEVICES=0 python scripts/language_model.py train \
  --data data/lmfull/bpe4k --out exp/lmfull --tokens 12288 --warmup 1500
python scripts/language_model.py train --architecture transformer --width 192 \
  --data data/lmfull/bpe4k --out exp/tf-small-full --tokens 8192 --lr 0.0012 --warmup 1500
python scripts/language_model.py train --architecture transformer --width 512 \
  --data data/lmfull/bpe4k --out exp/tf-full --tokens 8192 --lr 0.0007 --warmup 2000
python scripts/adapt_lm.py --weights exp/tf-small-full/best.pt --out exp/tf-small-full-adapt
python scripts/adapt_lm.py --weights exp/tf-full/best.pt --out exp/tf-full-adapt
python scripts/piece_lm.py --source data/lmfull/ne.txt \
  --tokenizer data/tok_ne/ne/tokenizer.model --dest data/lmfull/ngram
python scripts/piece_lm.py --source data/lmfull/ne.txt \
  --tokenizer data/tok_large/ne/tokenizer.model --dest data/lmfull/large-ngram
python scripts/parent_control.py data/lmfull/ngram/trigram.bin models/full-ptq.tzf.gz \
  data/lmfull/ngram/parent.bin
```

The trigram is specific to the acoustic model's piece inventory. Substitute the corresponding tokenizer and a separate output directory for each additional inventory. A discounted trigram contributes a score to each nonblank token after acoustic shortlisting. The model stores costs in units of one twelfth of a natural log, with bigram backoff. The neural text models use a separate 4,096-piece tokenizer. They rerank the resulting transcripts after the end of the file. Only the acoustic model runs in a live session.

The optional adaptation pass mixes unique, verified FLEURS training prompts with fresh batches from the original text corpus. It uses two passes over the prompts and excludes the language model's own validation sentences from replay. The development calibration only chooses the relative weight for text scores and a length correction. It does not update neural parameters.

The following example calibrates a file decoder on development audio. It checks the acoustic model, language model, trigram, vocabulary, beam width and list size when exporting. Run a second pass through `scripts/evaluate.py --rescore` to check the actual CPU runtime against the reference predictions. Keep the candidate name consistent throughout.

```sh
name=full-qat-f15-b5-32
model=models/full-qat.tzf.gz
text=data/lmfull
trigram="$text/ngram/trigram.bin"
lm=exp/lmfull
dev=data/manifests/dev_fleurs.jsonl
python scripts/nbest.py --name "$name" --model "$model" --beam 32 --k 64 --threads 3 \
  --fusion "$trigram" --lm-scale 0.15 --lm-bonus 5 "$dev"
python scripts/language_model.py rescore --fit --name "$name-lm" --nbest "data/nbest/$name" \
  --settings "$lm/$name.json" --weights "$lm/best.pt" --tokenizer "$text/bpe4k/bpe.model" "$dev"
python scripts/export_lm.py --model "$model" --settings "$lm/$name.json" --weights "$lm/best.pt" \
  --tokenizer "$text/bpe4k/bpe.model" --beam 32 --k 64 --fusion "$trigram" --output "models/$name-lm"
python scripts/evaluate.py --name "$name-ort" --model "$model" --rescore "models/$name-lm" --threads 4 "$dev"
python scripts/score.py "$dev" "$name-ort" "$name-lm" --paired
```

For each list, add the language score and a length term to the acoustic score. Search a fixed grid of weights on FLEURS dev, preferring lower CER to break WER ties. Five additional calibration fits each exclude one fifth of prompt IDs. Those scores measure sensitivity to the calibration sample. They do not account for choosing models or beam widths using the same development set.

To adapt the spelling model, use `python scripts/adapt_lm.py --weights exp/tf-full/best.pt --out exp/tf-full-adapt`. This adds two epochs on distinct, screened FLEURS training prompts with an equal token budget of replay from the text corpus. It excludes the language model's own validation sentences. Evaluate it with the original tokenizer and a separate calibration.

### Matching development runs for the compact models

The following commands produce the development evidence for the [selection record](protocol.md#frozen-runs-and-reports). Run them after the short speech update and the full text preparation. The earlier `mwer-ref-act` evaluation supplies the standalone file comparison. For the remaining runs, use the same Rust build throughout. Create each prediction directory only once.

```sh
dev=data/manifests/dev_fleurs.jsonl
model=models/mwer-ref-act.tzf.gz
parent=data/raw/tiny-ne/ne.tzf.gz
python scripts/evaluate.py --name mwer-ref-act-stream --model "$model" \
  --mode stream --warmup --beam 4 --threads 4 "$dev"
for mode in file stream; do
  python scripts/evaluate.py --name "parent-$mode" --model "$parent" \
    --mode "$mode" --warmup --beam 4 --threads 4 "$dev"
done
python scripts/evaluate.py --name bn-large --model models/bn-large.tzf.gz \
  --warmup --beam 4 --threads 3 "$dev"

fit_offline_decoder() {
  local model_path="$1" table="$2" list="$3" bundle="$4"
  local lm=exp/tf-small-full-adapt tok=data/lmfull/bpe4k/bpe.model
  python scripts/nbest.py --name "$list" --model "$model_path" --beam 32 --k 64 \
    --threads 3 --fusion "$table" --lm-scale 0.15 --lm-bonus 5 "$dev"
  python scripts/language_model.py rescore --fit --device cpu --weights "$lm/best.pt" \
    --tokenizer "$tok" --settings "$lm/$list.json" --name "$list-tf-small-full-adapt" \
    --nbest "data/nbest/$list" "$dev"
  python scripts/export_lm.py --model "$model_path" --settings "$lm/$list.json" \
    --weights "$lm/best.pt" --tokenizer "$tok" --beam 32 --k 64 \
    --fusion "$table" --output "models/$bundle"
  python scripts/evaluate.py --name "$bundle-ort" --model "$model_path" \
    --rescore "models/$bundle" --threads 4 "$dev"
}
fit_offline_decoder "$model" data/lmfull/large-ngram/trigram.bin ref-act-f15-32 refact-tfsa
fit_offline_decoder "$parent" data/lmfull/ngram/parent.bin parent-ft-f15-32 parent-tfsa
```

The two models use the same 192-wide Transformer at update 157,231. Both trigram tables use a scale of 0.15 and a token bonus of 5. The final calibration chose a neural score weight of 0.5 and a token bonus of 2 for KhusKhus. For TinyASR-ne the values were 1 and 1. The ONNX runtime matched each model's PyTorch output on every development clip.

## Accuracy experiments

The optional larger system uses the BF16 Transformers implementation of OmniASR. Its base weights remain separate. Verify the pinned files before running an experiment. Run in an environment with PyTorch, PEFT and Transformers as listed in `requirements/train.txt`. The two LoRA runs are comparisons. They are separate from the compact model and from the text-only language models.

```sh
python scripts/download.py omni-hf
sha256sum -c configs/omni.sha256
bash scripts/accuracy.sh cache
bash scripts/accuracy.sh train
bash scripts/accuracy.sh augment
python scripts/omni.py --name omni-hf-base --batch 8 data/manifests/dev_fleurs.jsonl
bash scripts/accuracy.sh dev base hf-base-beam 4
bash scripts/accuracy.sh dev omni-fleurs/1 fleurs-e1-beam 4
```

The audio encoder and projector are frozen. The cache stores the combined prompt and acoustic embeddings. The script compares a direct forward loss with the cached one, records a training ID digest and refuses stale training embeddings. The first experiment trains rank-eight updates to the decoder's query and value projections. The second uses a separately cached speed and noise perturbation of the same training recordings and updates four attention projections. Only the development loss selects epochs for further decoding.

For wider beam searches, `--views 3` decodes the original samples and two resampled copies together. At each step the decoder averages the log probabilities for the same recording and beam across speeds, then renormalizes. Every speed keeps its own acoustic context. The script rejects diverging beam histories at output. One view uses the unmodified recording. The input processor must preserve every sample.

With `--views 3 --pool`, each speed can explore different words. Within one speed the decoder normalizes complete transcript scores to probabilities. It adds probabilities for strings equivalent under the evaluation text rules, then averages over speeds. A missing string gets zero probability from that speed. The raw alternatives stay in the list, including punctuation and digit spelling. The second pass adds the neural text score to the log of this average. With `--prior-original-only`, the character model influences the search on the original audio and the other two searches rely entirely on the speech model. Neither option changes the recorded waveform.

The optional causal text model uses eight Transformer layers and a shared embedding and output table. It starts with random weights. It learns from the same screened Nepali text as the LSTM. A width of 192 has 4,623,552 parameters. A width of 512 has 29,368,832. The CPU exporter stores 16-bit weights, computes in float32 and checks its output against PyTorch. The scorer processes 256 new pieces at a time with the preceding 64 pieces of context.

```sh
python scripts/language_model.py train --architecture transformer --width 512 \
  --out exp/tf --tokens 8192 --lr 0.0007 --warmup 500
python scripts/language_model.py train --architecture transformer --width 192 \
  --out exp/tf-small --tokens 8192 --lr 0.0012 --warmup 500
```

These last two commands reproduce the 1 GiB text experiments. Each language model must be evaluated with the tokenizer saved with its own training text.

Use `--offload` to move most of the audio encoder to CPU memory while the text decoder searches. The optional `--share-prefix` keeps a single copy of each recording's prompt keys and values per speed. It checks that the prompts are equal within each group of beams and that pruning stays inside the group. It reorders only the generated text states and reconstructs the full attention input for each layer. The control and experimental decoders must use the same search settings. Check the entire candidate list against an ordinary decode on short and long inputs before using wider search.

For the acoustic adapter, run `python scripts/omni_audio.py --cuts data/cuts/full --extra-hours 2 --out exp/omni-audio --epochs 1 --batch 3 --max-duration 28 --accum 6 --lr 5e-5`. Test with `--smoke` and a different destination first. The training IDs come from the audited cuts. The decoder stays frozen. The training targets retain the source transcription's punctuation and digit convention after checking that each normalized label matches the cut.

The character fusion experiment uses a separate character LSTM or Transformer. It adds log probabilities during beam expansion. Punctuation receives a neutral score and does not change the text model's history. A length correction is applied to LM characters. Long recordings never stretch beyond 40 seconds in the three-view experiment.

```sh
python scripts/lm_data.py --source data/lmfull/ne.txt --dest data/lmfull/char \
  --character --limit 4500000
python scripts/language_model.py train --data data/lmfull/char --out exp/chars \
  --width 384 --tokens 12288 --warmup 1200
cp data/lmfull/char/bpe.model exp/chars/
python scripts/language_model.py train --data data/lmfull/char --out exp/tf-char \
  --architecture transformer --width 320 --tokens 8192 --warmup 1200 --lr 0.001
cp data/lmfull/char/bpe.model exp/tf-char/
python scripts/omni.py --name omni-chars --offload --nbest --batch 1 --beams 12 \
  --char-dir exp/chars --char-scale 0.2 --char-bonus 1.1 data/manifests/dev_fleurs.jsonl
```

### Selected GPU system

The [development comparison](development.md#choosing-the-gpu-decoder) favored eight independent hypotheses at each of three speeds. Only the original-speed decoder uses the character Transformer. The final 192-wide text model uses the full screened corpus without speech-transcript adaptation. Run the unmodified search at the same speeds and width to measure the effect of the additional text models.

```sh
dev=data/manifests/dev_fleurs.jsonl
search=(--offload --nbest --batch 1 --share-prefix --beams 8 --views 3 --pool)
python scripts/omni.py --name omni-pool0-3x8 "${search[@]}" "$dev"
name=omni-native40-3x8
python scripts/omni.py --name "$name" "${search[@]}" --prior-original-only \
  --char-dir exp/tf-char --char-bonus 1 --char-scale 0.4 "$dev"
python scripts/language_model.py rescore --fit --device cpu \
  --name "$name-tf-small-full" --nbest "data/nbest/$name" \
  --weights exp/tf-small-full/best.pt --tokenizer data/lmfull/bpe4k/bpe.model \
  --settings "exp/tf-small-full/$name.json" "$dev"
```

The selected final scale was 0.8 with a token bonus of 2. The generated list contained 24 alternatives per recording before combining duplicates. The character model and final text model have 10,692,160 and 4,623,552 parameters respectively, counting shared weights once. One 39.9-second development recording also served as a stress test. We temporarily suppressed the end token until the last generation step to exercise the 768-token limit. The scored runs used normal stopping rules.
