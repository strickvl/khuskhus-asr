# Reproducing the comparisons

Use the [evaluation plan](protocol.md) for all scores. The recognizers below see the same source clips. Their training corpora, parameter counts, audio front ends and compute budgets differ. Unless a row explicitly identifies a streaming session, report it as file recognition. None of the large comparison models are bundled with the compact recognizer.

## Reproduce KhusKhus on a CPU

Follow the [full CPU setup](../README.md#transcribe-a-recording) in the GitHub checkout. You can measure both file modes without downloading the training corpus or running a GPU. The following commands fetch only the pinned Nepali test split (about 441 MB), verify the source files and score all 726 clips. They leave the published results untouched.

```bash
source .venv/bin/activate
python scripts/download.py fleurs-test
python scripts/prepare.py fleurs-test
testset=data/manifests/test_fleurs.jsonl
python scripts/evaluate.py --name check-file --warmup "$testset"
python scripts/evaluate.py --name check-rescored --warmup --rescore models/khuskhus-ne-lm "$testset"
python scripts/score.py "$testset" check-rescored check-file --paired --out data/check.json
python -I -S tests/audit_scores.py data/check.json
```

Expect about 23.8% and 20.9% WER respectively. [Native builds can disagree on individual words](speed.md#across-machines). The independent audit checks the counts against the prediction files on your machine.

## Bilingual TinyASR v3

[TinyASR-ne-en-cs-v3](https://huggingface.co/siddarthan007/TinyASR-ne-en-cs-v3/tree/5f81e793ade853b5eb8598b9d46b9b7d6e12d7db) appeared after we froze the main comparison. We evaluated the 35.95 MiB export in both advertised Nepali modes. This separate [Mac comparison](../results/tiny-v3-mac.json) uses the same Apple M5 Pro, native Rust file decoder, four threads, beam width of four and all 726 Nepali FLEURS recordings. We used the author's recommended language setting for read Nepali (`ne-Deva`) and also checked the bilingual default (`ne`). Neither uses external rescoring.

| Model | Word errors | WER | CER |
|---|---:|---:|---:|
| KhusKhus, file | 3,182 | 23.77% | 7.89% |
| TinyASR v3, Nepali only | 4,168 | 31.14% | 12.07% |
| TinyASR v3, bilingual | 5,108 | 38.16% | 18.19% |

File-mode KhusKhus made 986 fewer word errors than v3 in Nepali-only mode. The estimated WER difference was −7.37 points (95% paired interval −8.36 to −6.38 across 343 prompts). This test does not compare the models on bilingual conversations. The [launcher](../scripts/ne-deva.sh) passes `ne-Deva` as the language argument to the same executable. We used our pinned Rust version for both models, without v3’s separate runtime fork, word lists or postprocessing.

After the CPU check above, run the following commands. The additional rescored result uses a wider search and separate text model.

```bash
python scripts/download.py tiny-v3
model=data/raw/tiny-v3/ne_en_cs_v3_qat_soup.tzf.gz
testset=data/manifests/test_fleurs.jsonl
python scripts/evaluate.py --name v3-deva --bin scripts/ne-deva.sh --model "$model" --warmup "$testset"
python scripts/evaluate.py --name v3-mixed --model "$model" --warmup "$testset"
python scripts/score.py "$testset" check-file v3-deva v3-mixed check-rescored --paired --out data/check-v3.json
python -I -S tests/audit_scores.py data/check-v3.json
```

## Historical checkpoint

The original comparison used `siddarthan007/TinyASR-ne` at revision `e66fdf9f4206b59f36da458312aa9e80824b235f`. On 1 January 2027 the Hub stopped serving that revision to us. The [download script](../scripts/download.py) retains the original SHA-256 digests. If you have the matching `ne.tzf.gz`, place it in `data/raw/tiny-ne/` and run the following from the project root after preparing FLEURS dev and test. The newer v3 has different weights. Neither is required to run KhusKhus.

```sh
source .venv/bin/activate
python scripts/download.py fleurs-dev fleurs-test
python scripts/prepare.py fleurs-dev fleurs-test
testset=data/manifests/test_fleurs.jsonl
python scripts/evaluate.py --name tiny-ne --model data/raw/tiny-ne/ne.tzf.gz \
  --beam 4 --threads 4 --warmup data/manifests/dev_fleurs.jsonl "$testset"
python scripts/evaluate.py --name tiny-ne-stream --model data/raw/tiny-ne/ne.tzf.gz \
  --beam 4 --threads 4 --warmup --mode stream "$testset"
```

## Other compact recognizers

For [Shrota Swara](shrota.md), the comparison uses the author's WebAssembly path with the neural second pass. After installing its dependencies, run `python scripts/shrota.py --web "$testset"`. Use its `shrota-web-beam` output. For Ratna (Ampixa Labs), use the published [streaming ONNX export](https://huggingface.co/ampixa/ratna-asr/tree/9169fffb607833dcc16db5121c9141f7f315e8c1). The adapter submits each clip to a streaming recognizer, appends half a second of silence, signals end of input and reads the final result.

[Shruti Nepali by Udgam Labs](https://huggingface.co/udgamlabs/shruti-nepali/tree/4866313819c08dc58cceacde4696649c9a12c8b8) is another small local model. Use the 29,659,439-byte phone export and Cactus Compute 4.4.3. Set Nepali explicitly, as with the other systems that accept a language. The script disables Cactus telemetry before import. The Linux x86-64 library used for this evaluation had SHA-256 `239f2e5d2b7b58c82a6b2a6b2d226847db05b526394b5abe2fa732f798f7f1c9`.

### Size of the local comparison models

These are sums of the model files used on Linux, in their downloaded formats. They include token tables and language models where present. They exclude code, external libraries, download metadata and voice detectors. The TinyASR runtimes also use a separate 2,204,103-byte Silero model. Compressed sizes do not measure memory in use.

| Recognizer | Files counted | Bytes | MiB |
|---|---|---:|---:|
| Shruti Nepali | Cactus weights and configuration | 29,659,796 | 28.29 |
| Ratna (Ampixa Labs) | Encoder, decoder, joiner and tokens | 35,097,904 | 33.47 |
| TinyASR-ne | Compressed TZF file | 35,831,097 | 34.17 |
| Shrota Swara, offline | Both ONNX files, compressed trigram, feature statistics, tokenizer and metadata | 66,239,168 | 63.17 |

## Other recognizers

`scripts/baselines.py` contains the exact revisions and decoding parameters. Dependencies for Fairseq2 and the CPU ONNX comparisons live in separate environments. The GPU commands assume an available 24 GiB GPU. Run them sequentially. The first run may download several tens of gigabytes of weights.

The original Fairseq2 measurement ran on Python 3.12.8 with NetworkX 3.7. That Python patch release is above the package's declared upper bound of 3.12. The clean install recipe uses Python 3.11 and NetworkX 3.6.1. The clean environment passes dependency checks, inference imports and the batching tests. We have not repeated the full Fairseq2 evaluation on Python 3.11. The separate Transformers comparison uses the main environment.

```sh
bash scripts/setup.sh baselines
.venv-shruti/bin/python scripts/baselines.py --model shruti --device cpu "$testset"
python scripts/download.py ratna canary-int8 omni-hf
for m in ratna indic-int8 canary-int8; do
  .venv-onnx/bin/python scripts/baselines.py --model "$m" --device cpu "$testset"
done
python scripts/baselines.py --model kriti-v2 "$testset" data/manifests/test_neptel.jsonl
python scripts/baselines.py --model ngo-v3 --batch-size 6 "$testset"
python scripts/baselines.py --model himalaya --batch-size 6 "$testset"
python scripts/baselines.py --model seamless-v2 --batch-size 3 "$testset"
.venv-omni/bin/python scripts/baselines.py --model omni-7b-v2 --batch-size 3 "$testset"
python scripts/omni.py --name omni-hf-base --batch 8 "$testset"
python scripts/score.py "$testset" tiny-ne tiny-ne-stream shrota-web-beam ratna shruti \
  indic-int8 canary-int8 ngo-v3 himalaya kriti-v2 seamless-v2 omni-7b-v2 omni-hf-base \
  --out results/primary-controls.json
```

- The [IndicConformer INT8 export](https://huggingface.co/OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-ne-onnx) runs via ONNX Runtime. The [Nepali Indic Canary INT8 conversion](https://huggingface.co/Sporer/sherpa-onnx-indic-canary-ne-int8) remaps Nepali to the English language slot. The adapter verifies its token before decoding. Built with Indic-Transcribe from Bodhan AI / AI4Bharat.
- The Kriti Telephony v2 comparison uses the authors' released [FLEURS predictions](https://github.com/Naamche-Labs/kriti-telephony/blob/7de2cdb55296390d2b6974c966e516eede108994/benchmark/outputs/kriti-telephony-v2.fleurs-ne-test.json) and [beam-four NepTel v0.2 predictions](https://github.com/Naamche-Labs/kriti-telephony/blob/7de2cdb55296390d2b6974c966e516eede108994/benchmark/outputs/kriti-telephony-v2.beam4.neptel-0.2.json). The script checks each file digest and matches all 726 recording names or all 78 telephone segment names. No Kriti inference or hosted API calls are involved. The project scorer applies the same normalization to all recognizers, so a phone score can differ slightly from the published NepTel number.
- [Nepal Get Online v3](https://huggingface.co/nepalgetonline/ngo-nepali-asr-v3) and [Himalaya](https://huggingface.co/himalaya-ai/whisper-large-v3-turbo) use greedy decoding with the Nepali transcription prompt. The baseline runner splits audio above 30 seconds for Whisper without overlap, transcribes every piece and joins them in order. Other models in that runner use a 40-second ceiling.
- [Meta SeamlessM4T v2 large](https://huggingface.co/facebook/seamless-m4t-v2-large) runs with a four-beam decoder and Nepali target code `npi`. It is a noncommercial evaluation reference.
- [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) runs in its original pipeline with `nep_Deva`. The [Transformers conversion](https://huggingface.co/hf-audio/omniasr-llm-7b-v2/tree/fb443900ac5b6eb2596459d3499657eb28690801) uses `ne`, BF16 and the entire clip. Keep their scores separate. Model revision, batching and floating point differences can change predictions.

See also the separate [LTDI subset method](ltdi.md). A difference from a model card's score can reflect clip selection, punctuation, digit handling or decoding as well as model quality.

## Coverage limits

The authenticated account lacked download access to the official [Indic-Transcribe Core](https://huggingface.co/bodhan-ai/indic-transcribe-core), [Flex](https://huggingface.co/bodhan-ai/indic-transcribe-flex), [IndicConformer 600M multilingual](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) and [Sagarmatha v6](https://huggingface.co/tonibirat/sagarmatha-v6-nepali-asr) checkpoints. The results for the smaller third-party INT8 conversions apply only to those specific exports. The table cannot establish a ranking over all open or commercial systems.

[Ampixa's Rani evaluation](https://ampixa.com/blog/nepaliconformer-is-now-rani/) reports 22.53 WER for Seamless M4T v2 and 23.19 for AI4Bharat IndicConformer on 726 Nepali FLEURS recordings with its own normalization rules. The same article describes 100 PVSpeech recordings from four speakers. The [public PVSpeech revision used here](https://huggingface.co/datasets/ampixa/pvspeech/tree/83dd31d7af18914d4e05554d124740474aba3d94) contains 50 recordings from two speakers. Keep those published scores separate from the matched comparisons.

## Supplementary reference runs

The [frozen protocol](protocol.md#frozen-runs-and-reports) checks prediction files for all domains. Generate these before freezing. Use a fresh results directory for a new run. Even unchanged transcripts can give different file hashes when timings differ. The commands below assume the [Shrota WebAssembly dependencies](shrota.md) and [code-switch track](protocol.md#code-switching-stress-test) are in place. Kriti's telephone outputs are already imported by the primary commands.

```sh
first=(data/manifests/test_{neptel,pvspeech,slr43}.jsonl)
later=(data/manifests/test_{slr54,iv,nepbench}.jsonl)
other=("${first[@]}" "${later[@]}")
phone=(data/manifests/test_{neptel,pvspeech}.jsonl)
ivdev=data/manifests/dev_iv.jsonl
python scripts/evaluate.py --name tiny-ne --model data/raw/tiny-ne/ne.tzf.gz \
  --beam 4 --threads 3 --warmup "${first[@]}"
python scripts/evaluate.py --name tiny-ne --model data/raw/tiny-ne/ne.tzf.gz \
  --beam 4 --threads 4 --warmup "${later[@]}" "$ivdev"
python scripts/shrota.py --web "${other[@]}" "$ivdev"
.venv-onnx/bin/python scripts/baselines.py --model canary-int8 --device cpu "${other[@]}"
python scripts/baselines.py --model ngo-v3 --batch-size 6 "${other[@]}"
python scripts/omni.py --name omni-hf-base --batch 8 "${other[@]}"
.venv-onnx/bin/python scripts/baselines.py --model ratna --device cpu "${phone[@]}"
.venv-onnx/bin/python scripts/baselines.py --model indic-int8 --device cpu "${phone[0]}"
python scripts/baselines.py --model himalaya --batch-size 6 "${phone[@]}"
python scripts/baselines.py --model seamless-v2 --batch-size 3 "${phone[@]}"
.venv-omni/bin/python scripts/baselines.py --model omni-7b-v2 --batch-size 3 "${phone[@]}"
```

## Independent Mac check

We [repeated the reference runs on macOS ARM64](../results/mac-reference.json) with freshly downloaded FLEURS archives and a separate build. The manifest digests matched the inputs recorded on Linux. For Shrota we used Node 26.15.0 and ONNX Runtime Web 1.22.0. All 305 development and 726 test predictions matched the Linux JSONL digests. The imported Kriti predictions likewise matched on all 726 FLEURS clips and 78 NepTel segments.

The TinyASR-ne executable used native CPU instructions on both hosts. Complete-file WER on FLEURS was 32.66% on Linux and 32.55% on macOS. The corresponding live final scores were 32.69% and 32.59%. Keep each host's scores with its own executable and configuration.
