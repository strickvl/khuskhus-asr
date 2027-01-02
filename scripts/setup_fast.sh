#!/usr/bin/env bash
# Build the original and accelerated CPU commands, including the standalone program.
set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/setup.sh nbest
python=.venv/bin/python
# Git checkouts download pinned models. The Hub package already includes them.
if [[ -f scripts/download.py ]]; then
    "$python" scripts/download.py khuskhus khuskhus-interview
fi
uv pip install --python "$python" -r requirements/fast.txt
"$python" scripts/prepare_fast.py
"$python" scripts/build_fast.py --mode all
