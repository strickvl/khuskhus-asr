#!/usr/bin/env bash
# Build the original and accelerated CPU commands, including the standalone program.
set -euo pipefail
cd "$(dirname "$0")/.."

for tool in git curl gzip uv rustc cargo; do
    if ! command -v "$tool" >/dev/null; then
        echo "Missing $tool. See the prerequisites in the KhusKhus README and rerun bash scripts/setup_fast.sh." >&2
        exit 1
    fi
done

bash scripts/setup.sh nbest
python=.venv/bin/python
# Git checkouts download pinned models. The Hub package already includes them.
if [[ -f scripts/download.py ]]; then
    "$python" scripts/download.py khuskhus khuskhus-interview
fi
uv pip install --python "$python" -r requirements/fast.txt
"$python" scripts/prepare_fast.py
"$python" scripts/build_fast.py --mode all
echo "Ready. Try .venv/bin/python scripts/transcribe_fast.py recording.wav"
