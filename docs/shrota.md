# Shrota Swara offline comparison

Use the [Shrota Swara INT8 release by Nikit Hamal](https://huggingface.co/NikitHamal/shrota-swara/tree/6bdb077a5cf2586e59779b977f714cfacedc865a) with its [reference JavaScript decoder](https://github.com/NikitHamal/asr/tree/687da2b93ce1706a0e4f6e9c7de3f1b36a366ee1/js). We use the unmodified model and language model under CC BY 4.0. The script checks the SHA-256 of every downloaded and cached model file and reviewed source module. The MIT source license accompanies the modules in `data/raw/shrota/`.

Run from the repository root with Python 3.12 and Node.js 22.8 or newer. The default uses native CPU ONNX Runtime with one inference thread. The versions below match `requirements/onnx.txt`.

```sh
uv run --no-project --python 3.12 --with onnxruntime==1.32.0 --with numpy==2.6.0 --with soundfile==0.14.0 python scripts/shrota.py data/manifests/dev_fleurs.jsonl
```

For the browser implementation, run ONNX Runtime Web 1.22.0 under Node in single-threaded WebAssembly. This uses the upstream worker's offline segmentation, acoustic inference and neural rescoring functions. Install its dependency under the same directory as the assets.

```sh
mkdir -p data/raw/shrota
npm install --ignore-scripts --no-audit --no-fund --save-exact --prefix data/raw/shrota onnxruntime-web@1.22.0
uv run --no-project --python 3.12 --with numpy==2.6.0 --with soundfile==0.14.0 python scripts/shrota.py --web data/manifests/dev_fleurs.jsonl
```

Both modes read 16 kHz mono audio in manifest order. They use the full-context encoder, split recordings over 22 seconds at low-energy points, and preserve empty outputs. Each run writes one JSONL per decoder in `data/preds/<prefix>-<suffix>/<manifest-stem>.jsonl`. The native prefix is `shrota` and the WebAssembly prefix is `shrota-web`. Pass `--greedy-only` to skip both language-model outputs.

| Suffix | Decoding method |
|---|---|
| `greedy` | Raw CTC argmax with blank removal and repeat collapse |
| `greedy-post` | Browser greedy mode with the author's Nepali word-boundary rules |
| `lm` | Prefix beam search of width 16 with the supplied word trigram, α = 0.14 and β = 1.4 |
| `beam` | Top eight candidates from that search, reranked by adding 0.35 times the attention decoder score |

Use `shrota-web-greedy-post` and `shrota-web-beam` to compare with the browser paths. The raw output isolates the effect of word-boundary rules. INT8 kernels can yield different transcripts across runtimes and CPUs, so keep runtime names and versions with every score. Use the same manifests and project scorer for all systems. Published WERs may use a different normalizer. The combined timing includes decoding, file access and Node startup, so it cannot establish live streaming latency.
