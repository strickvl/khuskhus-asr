#!/usr/bin/env bash
# Use "runtime" for CPU recognition, "nbest" for rescoring or "train" for Linux GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-}"
tiny=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
ice=b7d623af542d6100cbe0e982bf69ca36dbc5fe83
telegram=0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239
export RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}"

venv() {
    if [[ ! -x "$1/bin/python" ]]; then
        uv venv --python "${2:-3.12}" "$1"
    fi
}

runtime() {
    mkdir -p third_party upstream/tinyasr/models models
    src=third_party/tinyasr
    if [[ ! -d "$src" ]]; then
        git clone --filter=blob:none --no-checkout https://github.com/dkaraush/tinyasr.git "$src"
        git -C "$src" sparse-checkout set --no-cone '/src/' '/Cargo.toml' '/README.md' '/LICENSE'
        git -C "$src" checkout --detach "$tiny"
    fi
    if [[ -d "$src/.git" ]]; then
        [[ "$(git -C "$src" rev-parse HEAD)" = "$tiny" ]] || { echo "Wrong Rust revision"; exit 1; }
    fi
    cargo build --locked --release --manifest-path tools/tinyasr-eval/Cargo.toml
    vad=upstream/tinyasr/models/silero_vad.onnx
    if [[ ! -s "$vad" ]]; then
        curl -fsSL --retry 4 "https://huggingface.co/TelegramMessenger/TinyASR/resolve/$telegram/models/silero_vad.onnx.gz" | gzip -dc > "$vad.tmp"
        mv "$vad.tmp" "$vad"
    fi
    .venv/bin/python - "$vad" <<'PY'
import hashlib, sys
from pathlib import Path
if hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest() != "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31":
    raise ValueError("Unexpected VAD model")
PY
}

case "$mode" in
    runtime|nbest)
        venv .venv
        requirements=runtime
        if [[ "$mode" == nbest ]]; then
            requirements=rescore
        fi
        uv pip install --python .venv/bin/python -r "requirements/$requirements.txt"
        runtime
        if [[ "$mode" == runtime ]]; then
            exit 0
        fi
        # A staged model directory can live inside a different Git checkout.
        # Otherwise git apply silently skips every file outside its prefix.
        GIT_CEILING_DIRECTORIES=$(cd .. && pwd -P)
        export GIT_CEILING_DIRECTORIES
        dest=tools/nbest/tinyasr
        # Older installers could leave an empty directory on a failed first run.
        rmdir "$dest" 2>/dev/null || true
        stage=$(mktemp -d tools/nbest/.tinyasr.XXXXXXXX)
        trap 'rm -rf -- "$stage"' EXIT
        cp -R "$src/src" "$src/Cargo.toml" "$src/README.md" "$src/LICENSE" "$stage/"
        for change in nbest fusion tdt; do
            git apply --directory="$stage" "patches/$change.patch"
        done
        if [[ ! -d "$dest" ]]; then
            mv "$stage" "$dest"
            trap - EXIT
        else
            # Later patches edit earlier hunks. Compare the final sources
            # instead of trying to reverse individual patches out of order.
            cmp "$stage/Cargo.toml" "$dest/Cargo.toml"
            diff -qr "$stage/src" "$dest/src"
        fi
        cargo build --locked --release --manifest-path tools/nbest/Cargo.toml
        ;;
    train)
        venv .venv
        uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
            --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements/train.txt
        runtime
        if [[ ! -d third_party/icefall ]]; then
            git clone --no-checkout --filter=blob:none https://github.com/k2-fsa/icefall.git third_party/icefall
            git -C third_party/icefall checkout --detach "$ice"
        fi
        if [[ -d third_party/icefall/.git ]]; then
            [[ "$(git -C third_party/icefall rev-parse HEAD)" = "$ice" ]] || { echo "Wrong icefall revision"; exit 1; }
        fi
        uv pip install --python .venv/bin/python --no-deps -e third_party/icefall
        uv pip check --python .venv/bin/python
        .venv/bin/python - "$telegram" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download("TelegramMessenger/TinyASR", revision=sys.argv[1], local_dir="upstream/tinyasr",
                  allow_patterns=["train/*"], max_workers=4)
PY
        mkdir -p exp data/manifests logs results
        ;;
    baselines)
        venv .venv-omni 3.11
        venv .venv-onnx
        venv .venv-shruti
        uv pip install --python .venv-omni/bin/python --index-strategy unsafe-best-match \
            --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements/omnilingual.txt
        uv pip install --python .venv-onnx/bin/python -r requirements/onnx.txt
        uv pip install --python .venv-shruti/bin/python -r requirements/shruti.txt
        ;;
    *) echo "Use setup.sh {runtime|train|nbest|baselines}" >&2; exit 2 ;;
esac
