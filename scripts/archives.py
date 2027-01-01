"""Resumable downloads of official Nepali archives. Never upload local credentials."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import requests

MIB = 1024**2
IV = "https://iv-release.objectstore.e2enetworks.net/dmu_release"
SLR = "https://openslr.elda.org/resources/54"


def verify(path: Path, expected: str) -> str:
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"{path}: SHA256 {digest} differs from training input {expected}")
    return digest


def transfer(url: str, dest: Path, expected: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists():
        verify(dest, expected)
        return dest
    with requests.Session() as session:
        size = None
        offset = part.stat().st_size if part.exists() else 0
        start = time.monotonic()
        initial = offset
        attempt = 0
        etag = None
        while size is None or offset < size:
            block_start = offset
            try:
                if size is None:
                    with session.head(url, timeout=30, allow_redirects=True) as resp:
                        resp.raise_for_status()
                        size = int(resp.headers["Content-Length"])
                        etag = resp.headers.get("ETag")
                        print(f"{dest.name} starting at {offset:,} / {size:,}", flush=True)
                        if offset > size:
                            raise ValueError(f"Oversize file {part}")
                        if offset == size:
                            break
                end = min(size, offset + 16 * MIB) - 1
                headers = {"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"}
                if etag and not etag.startswith("W/"):
                    headers["If-Match"] = etag
                tick = time.monotonic()
                with session.get(url, headers=headers, stream=True, timeout=(15, 20)) as resp:
                    resp.raise_for_status()
                    if resp.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}":
                        raise ValueError(f"Bad range {resp.status_code} {resp.headers.get('Content-Range')}")
                    with part.open("ab") as f:
                        for chunk in resp.iter_content(64 * 1024):
                            f.write(chunk)
                            offset += len(chunk)
                            if dest.suffix == ".tgz" and offset < end + 1:
                                elapsed = time.monotonic() - tick
                                if elapsed > 10 and (offset - block_start) / elapsed < MIB / 2:
                                    raise requests.Timeout("Reconnecting after slow range")
                if offset != end + 1:
                    raise IOError(f"Short read for {dest}")
                attempt = 0
                if offset == size or (offset - initial) // (16 * MIB) % 8 == 1:
                    rate = (offset - initial) / MIB / (time.monotonic() - start)
                    print(f"{dest.name} {offset / size:.2%} {rate:.2f} MiB/s", flush=True)
            except requests.RequestException as exc:
                session.close()
                if part.exists() and part.stat().st_size != offset:
                    raise RuntimeError("Resume offset differs from bytes written") from exc
                attempt = attempt + 1 if not size or offset == block_start else 1
                if attempt > 8:
                    raise
                print(f"{dest.name} retry {attempt}: {exc}", flush=True)
                time.sleep(min(60, 2 ** attempt))
    if dest.suffix == ".zip":
        with ZipFile(part) as z:
            err = z.testzip()
            if err:
                raise ValueError(f"Bad member {err}")
    else:
        subprocess.run(["gzip", "-t", part], check=True)
    digest = verify(part, expected)
    part.rename(dest)
    print(f"{digest}  {dest}", flush=True)
    return dest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", choices=["iv", "slr54"])
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.corpus == "iv":
        names = [f"v{i}_Nepali_train.tgz" for i in [5, 4, 1, 2, 3]]
        url = IV
    else:
        names = [f"asr_nepali_{i}.zip" for i in "0123456789abcdef"]
        url = SLR
    pins = {}
    for line in Path("configs/speech.sha256").read_text().splitlines():
        checksum, path = line.split()
        pins[Path(path)] = checksum
    files = [Path("data/raw", args.corpus, n) for n in names]
    if not set(files).issubset(pins):
        raise ValueError("Incomplete speech archive checksums")
    with ThreadPoolExecutor(args.workers) as executor:
        fs = [executor.submit(transfer, f"{url}/{path.name}", path, pins[path]) for path in files]
        for fut in fs:
            fut.result()


if __name__ == "__main__":
    main()
