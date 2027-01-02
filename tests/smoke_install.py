"""Download one public FLEURS clip, then check the installed CLI under network denial."""

import argparse
import errno
import hashlib
import io
import json
import socket
import subprocess
import sys
import tarfile
import tempfile
import wave
from pathlib import Path

# Google FLEURS (CC BY 4.0), https://huggingface.co/datasets/google/fleurs
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
URL = f"https://huggingface.co/datasets/google/fleurs/resolve/{REVISION}/data/ne_np/audio/dev.tar.gz"
MEMBER = "dev/10049974925527451150.wav"
SHA256 = "5f6b1a7ba84a592b9e79f1c4b39dd7d46fb95acb89bdbf39f40cf05bde47b79f"


def fetch(path: Path) -> None:
    # Only read the archive prefix. Never extract paths from the tar into the checkout.
    prefix = subprocess.check_output([
        "curl", "-fsSL", "--retry", "4", "--range", "0-2097151", "--max-filesize", "2097152", URL,
    ], timeout=120)
    with tarfile.open(fileobj=io.BytesIO(prefix), mode="r|gz") as archive:
        member = next(m for m in archive if m.isfile())
        if member.name != MEMBER or member.size != 307258:
            raise SystemExit("Unexpected FLEURS archive contents.")
        data = archive.extractfile(member).read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("Unexpected FLEURS recording checksum.")
    with path.open("xb") as f:
        f.write(data)


def require_offline() -> None:
    # An ordinary closed local port would return ECONNREFUSED, which must fail.
    try:
        with socket.socket() as probe:
            code = probe.connect_ex(("127.0.0.1", 9))
    except OSError as exc:
        code = exc.errno
    if code not in (errno.EPERM, errno.EACCES, errno.ENETUNREACH, errno.EHOSTUNREACH):
        raise SystemExit(f"Run under network isolation (loopback probe returned {code}).")


def check(speech: Path, silence: Path) -> None:
    fast = [sys.executable, "scripts/transcribe_fast.py"]
    commands = {
        "file": fast,
        "reading": [*fast, "--rescore", "models/khuskhus-ne-lm"],
        "interview": [*fast, "--rescore", "models/khuskhus-ne-spoken"],
        "split": [*fast, "--split-on-pauses"],
        "standalone": ["tools/fast/native/khuskhus"],
        "live": [sys.executable, "scripts/transcribe_live.py"],
        "pieces": [sys.executable, "scripts/transcribe_pieces.py"],
    }
    for name, command in commands.items():
        # Keep each decoder open across all three files. Ignore provisional live drafts.
        raw = subprocess.check_output(
            [*command, "--json", speech, silence, speech], text=True, timeout=90,
        )
        rows = [json.loads(line) for line in raw.splitlines()]
        if name == "live":
            rows = [row for row in rows if row["event"] == "final"]
        if len(rows) != 3:
            raise SystemExit(f"{name} returned {len(rows)} final transcripts, expected three.")
        first, quiet, repeat = (row["text"] for row in rows)
        if sum("\u0900" <= c <= "\u097f" and c.isalpha() for c in first) < 3 or quiet != "" or first != repeat:
            raise SystemExit(f"{name} expected Nepali speech, empty silence and the same transcript again.")
        print(f"Offline {name} speech, silence and repeat passed.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download the test recording and exit")
    parser.add_argument("speech", type=Path)
    args = parser.parse_args()
    if args.fetch:
        fetch(args.speech)
        return
    require_offline()
    if hashlib.sha256(args.speech.read_bytes()).hexdigest() != SHA256:
        raise SystemExit("Use the pinned recording from --fetch.")
    with tempfile.TemporaryDirectory() as work:
        silence = Path(work) / "silence.wav"
        with wave.open(str(silence), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", ""))
            audio.writeframes(bytes(64000))
        check(args.speech, silence)


if __name__ == "__main__":
    main()
