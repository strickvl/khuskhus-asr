"""First-run checks shared by the CPU transcription commands."""
from __future__ import annotations

import gzip
import json
import zlib
from contextlib import contextmanager
from pathlib import Path

SETUP = "Run bash scripts/setup_fast.sh from the project root."


@contextmanager
def cli_errors(module: str):
    """Keep normal exceptions for library callers and diagnostics on stderr for CLI users."""
    if module != "__main__":
        yield
        return
    try:
        yield
    except ImportError as exc:
        raise SystemExit(f"{exc}. {SETUP} Run the command with .venv/bin/python.") from None
    except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
        raise SystemExit(f"Cannot unpack the speech model. Check the model download. {exc}") from None
    except (BrokenPipeError, RuntimeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Decoder or scorer failed. {exc}. {SETUP}") from None
    except OSError as exc:
        raise SystemExit(f"{exc}. {SETUP}") from None
    except ValueError as exc:
        raise SystemExit(str(exc)) from None


def check_runtime(model: Path, vad: Path, binary: Path, scorer: Path | None = None) -> None:
    files = [("speech model", model), ("voice detector", vad)]
    if scorer:
        files.extend(("scorer file", scorer / name) for name in ("config.json", "lm.onnx", "bpe.model"))
    files.append(("decoder", binary))
    for label, path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label} at {path}")


def read_recording(path: Path):
    from transcribe import load_audio

    try:
        return load_audio(path)
    except (OSError, RuntimeError, ValueError, IndexError) as exc:
        raise ValueError(f"Cannot read recording {path}. Choose a local file with a valid audio track.") from exc
