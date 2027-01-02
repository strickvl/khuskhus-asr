# Which changes helped the compact recognizer?

**We kept the original speech weights.** The most promising average of three models saved three word errors in file mode and eight with the read-speech text model. The uncertainty on both differences includes zero. A separate [second pass for interviews](interviews.md) qualified for a test on different speakers.

The [original development report](development.md) describes the model on Hugging Face. This page describes later experiments with the same 35 MiB speech model and a fixed Linux decoder. All of these experiments use the same [Nepali text rules](protocol.md). Read speech, interviews and telephone calls present different problems.

[Training evidence](../results/compact-experiments.json) · [Later Nepali-English trial](mixed-training.md) · [Speed and live previews](fast.md) · [GPU selector](selector.md)

## More speech training

We asked whether the model would benefit from another pass through familiar speech. We also tested a way to make the training voices and recording channels sound more varied. The [input audit](../scripts/check_continuation.py) rechecked 360,933 distinct recordings (577.12 hours) against nine reserved sets. It found no exact match on recording ID, decoded audio or normalized prompt. It checked speaker IDs within a corpus when available. Pretraining and missing speaker IDs limit what this check can establish.

For both runs the two GPUs received the same recording IDs in the same order. We checked the batch digests from both workers against an independent CPU replay. Each run drew 666,872 examples from 355,748 distinct recordings. The 961.31 hours of exposure include repeat visits, before speed changes and other augmentation. Both runs started from the averaged Bengali transfer weights used just before the release's [short final update](training.md#short-final-speech-update).

- **Control.** Continue for 16,800 updates with the usual speed, volume, telephone-channel and masking changes.
- **Frequency perturbation.** Use the same settings, plus a small random change to the frequency scale and relative energy of high and low frequencies. On half the training examples in expectation, bend the 80 log-mel filter bands by up to 2.5 bands and tilt log energy by up to 0.46 at each end. The [transform](../scripts/selector_spectral.py) leaves padding alone and uses a separate random sequence.

Every 2,800 updates we measured loss with a 16-frame streaming chunk and 128 frames of left context. We averaged the three best of the six new checkpoints from each run. We measured each average directly and after 2,716 updates on unmodified audio with the reference transcript as the target. We also averaged the parameters of all three final models with equal weight before compression. The latter was a separate experiment planned after the control result, before the second run finished. Each variant still performs a single search at inference time.

### Did the words improve?

We evaluated all 305 FLEURS development recordings, with 5,216 reference words. **Lower counts are better.** File mode uses beam four. Rescoring uses beam 32, the original trigram and the same 192-wide read-speech text model for every row. Each new speech file has a separately bound scoring configuration. Checkpoint choice used loss, and we compared the final exported models here.

| Speech weights | File errors | Errors after rescoring | File groups improved |
|---|---:|---:|---:|
| Original | 1,233 | 1,079 | |
| Continued training | 1,253 | 1,089 | 2 of 5 |
| Frequency perturbation | 1,260 | 1,097 | 1 of 5 |
| Continued training plus final update | 1,241 | 1,091 | 2 of 5 |
| Frequency perturbation plus final update | 1,273 | 1,080 | 1 of 5 |
| Equal average of the three final models | 1,230 | 1,071 | 3 of 5 |

The average changed 155 of the 305 file transcripts. Three prompt groups improved, but one lost 11 words. The net saving of three word errors came with ten additional character errors. After rescoring, word error went from 20.69% to 20.53%. Resampling all 146 prompts 10,000 times gave a paired 95% interval from 0.59 points better to 0.29 worse after rescoring.

The first requirement for a new speech model was at least 16 fewer file errors, improvement in three of five prompt groups, a character error increase of at most 0.10 percentage points and no increase in rescored word errors. Further checks on other speakers and streaming would follow a pass. These are practical requirements for this project. They do not measure statistical significance.

## Smaller experiments

- **Context.** We repeated the release's final 2,716 updates with full attention and with alternating streaming and full attention. Full attention saved five file errors but added eight after rescoring. Only two prompt groups improved in file mode. Alternating the two contexts tied file mode and added nine rescored errors. Changing only the calibration context added ten file errors.
- **Compression.** We optimized the choice of individual four-bit weight codes and their scales using [training activations](../scripts/refine_quant.py). The development file result tied the release at 1,233 word errors. Character errors fell from 2,919 to 2,903. Those 16 character edits did not justify changing the speech model.
- **Three playback speeds.** Giving each speed its own search and voting on rescored probabilities saved seven errors, from 1,079 to 1,072. This fell short of the 21 we wanted for three searches. With the answer key, the best possible choice across those lists would make 750 errors, compared with 814 at one speed. That lower bound is unavailable at inference time.
- **A second hearing.** We asked the separate IndicConformer model from the GPU selector to check the compact decoder's alternatives. The best development variant saved 13 errors. It required another acoustic model and missed the 53-error target for that extra cost.
- **Changing spaces.** A text-only spacing model improved on written text but its best tested setting saved one file error and added one after rescoring. It also added an error to the GPU selector. The transcription commands leave spacing alone.

These are exploratory results on development prompts used in prior decisions. The intervals in the [data file](../results/compact-experiments.json) account for several readings of the same prompt. They do not account for choosing among many experiments.

## Repeat the matched training

Use the [Linux training environment](training.md), original source archives, the prepared `extend` mix, the reference-only training manifest and the starting checkpoints from the release. Run from the repository root with the training environment active. These commands create new local files. The patches apply to copies so the original trainer and reference-only update remain intact.

```bash
export PYTHONPATH="$PWD/scripts" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NCCL_NVLS_ENABLE=0 PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p data/selector logs
test ! -e logs/selector-cycle-train.py
test ! -e logs/selector-context.py
patch -o logs/selector-cycle-train.py scripts/train_nepali.py < patches/cycle.patch
patch -o logs/selector-context.py scripts/mwer.py < patches/context.patch
python scripts/check_continuation.py --out data/selector/cycle-audit.json
python scripts/sampler_coverage.py --mix data/cuts/extend/mix.json --steps 16800 \
  --duration 142 --seed 73 --out data/selector/cycle-sampling-16800.json
```

Run this block with Bash on two available NVIDIA GPUs. For a small check of the configuration, use 12 updates, a two-step warm-up and a validation and save interval of 12 in a separate experiment directory. The audit of actual batches below applies to the complete runs.

```bash
for arm in control spectral; do
  extra=()
  if [[ "$arm" == spectral ]]; then extra=(--spectral); fi
  dir=exp/selector-cycle-complete-$arm
  torchrun --standalone --nproc_per_node=2 logs/selector-cycle-train.py \
    --tok-dir data/tok_large --mix data/cuts/extend/mix.json --valid data/cuts/extend/valid.jsonl.gz \
    --num-workers 5 --quadratic-duration 30 --log-every 100 --strict-init \
    --max-duration 142 --speed-perturb --phone-prob 0.14 --gain-prob 0.22 \
    --init exp/bn-extend/full/soup.pt --lr-enc 3.5e-5 --lr-head 9e-5 --seed 73 \
    --exp-dir "$dir" --steps 16800 --warmup 420 --valid-every 2800 --save-every 2800 "${extra[@]}"
  python scripts/check_continuation.py --training "$dir" \
    --plan data/selector/cycle-sampling-16800.json --out "$dir/exposure.json"
  python scripts/select_top_checkpoints.py "$dir" "$dir/soup.pt" --top-k 3 --min-step 2800
  python scripts/mwer.py --data all --seconds 64 --batch 12 --init "$dir/soup.pt" \
    --reference-only --out "exp/selector-cycle-ref-$arm"
done
python scripts/average_checkpoints.py exp/mwer-ref/final.pt exp/selector-cycle-ref-control/final.pt \
  exp/selector-cycle-ref-spectral/final.pt --step 2716 --output exp/selector-cycle-blend/average.pt
```

Use [export_zapformer.py](../scripts/export_zapformer.py) with `--activation-cuts data/cuts/extend` on each `soup.pt`, each `final.pt` and the three-way `average.pt`. To repeat the separate context experiment, use `logs/selector-context.py` with `--context full` or `--context both` and the original `exp/bn-extend/full/soup.pt` as the initial weights. A new GPU training run can differ numerically even with identical sample order. The recorded hashes identify the actual files we evaluated.

## Which change went to the test sets?

We set a limit of one compact follow-up on the previously scored tests. None of the eight settings for speech training, context or calibration met the development requirements. The [interview scorer](interviews.md) did meet the separate criteria for an optional second pass on spontaneous speech. It uses the original speech weights.
