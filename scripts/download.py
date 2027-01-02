"""Download pinned KhusKhus models or inputs for the research recipes."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

ROOT = Path("data/raw")
HUB_REVISION = "ae6e25e6f164fbae3b597976ca3a5d6bee2d04e1"
HUB = f"https://huggingface.co/strickvl/khuskhus-asr/resolve/{HUB_REVISION}"
SPEECH = "models/khuskhus-ne.tzf.gz"
TEXT_FILES = ("config.json", "lm.onnx", "bpe.model")
READING = tuple(f"models/khuskhus-ne-lm/{name}" for name in (*TEXT_FILES, "trigram.bin"))
INTERVIEW = tuple(f"models/khuskhus-ne-spoken/{name}" for name in TEXT_FILES)
GPU_TEXT = tuple(f"models/khuskhus-accuracy/{name}" for name in (
    "settings.json", "best.pt", "bpe.model", "char/best.pt", "char/bpe.model",
))
STYLE = {f"data/selector/style-{kind}.pt": kind for kind in ("bpe", "char")}
MODEL_GROUPS = {
    "khuskhus-file": (SPEECH,),
    "khuskhus": (SPEECH, *READING),
    "khuskhus-interview": (SPEECH, *INTERVIEW),
    "khuskhus-gpu": GPU_TEXT,
    "khuskhus-selector": (*GPU_TEXT, *STYLE),
}
TINY_V3 = "https://huggingface.co/siddarthan007/TinyASR-ne-en-cs-v3/resolve/5f81e793ade853b5eb8598b9d46b9b7d6e12d7db"
GOOGLE = "https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FLEURS = f"{GOOGLE}/data/ne_np"
TINY = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
SLR = "https://openslr.elda.org/resources/54"
NE = "https://huggingface.co/siddarthan007/TinyASR-ne/resolve/e66fdf9f4206b59f36da458312aa9e80824b235f"
PARL = ("https://huggingface.co/datasets/kiranpantha/no-filter-raw-NepaliParliamentDSv2/"
        "resolve/78e292d5372e8d1b458d93b32cc3345545409fe6/data")
CORP = ("https://huggingface.co/datasets/ai4bharat/IndicCorpV2/"
        "resolve/2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f/data/ne.txt")
SLR_CHECKSUM = "2e4379f4799a280ef71150bce91dc629cc87e89ae344db1ec1575b00c76740fa"
BN_CHECKSUM = "0bc3b27c2f12d1b26f531ca44088178f670cf1c9633b68bd3c06b2628a11d454"
NEPBENCH = "https://huggingface.co/datasets/DontHash/nepasr-bench/resolve/8635d9838dc23be9da25c30c7cd0d6cf3785f9dd"
CS_REVISION = "079f83b086ee77312890be553de3c88a7670044b"
CS_AUDIO = f"https://huggingface.co/datasets/saileshbro/nepali-cs-asr/resolve/{CS_REVISION}"


def fetch(job: tuple[str, str, str | None], root: Path = ROOT) -> str:
    url, rel, expected = job
    out = root / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    if not out.exists():
        resume = ["--range", "0-1073741823"] if rel == "text/indic-ne.first-gib" else ["--continue-at", "-"]
        if rel == "text/ne.txt":
            resume += ["--limit-rate", "20M"]
        print(f"Downloading {rel}", flush=True)
        subprocess.run(["curl", "-fsSL", "--retry", "5", "--connect-timeout", "20",
                        "--speed-limit", "1024", "--speed-time", "120",
                        *resume, "-o", str(tmp), url], check=True)
    path = out if out.exists() else tmp
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if expected and digest != expected:
        raise ValueError(f"{rel}: SHA256 {digest} differs from {expected}")
    if out.suffix == ".zip":
        with ZipFile(path) as archive:
            corrupt = archive.testzip()
            if corrupt:
                raise ValueError(f"Bad CRC: {corrupt}")
    if path == tmp:
        tmp.rename(out)
    print(f"Verified {rel}  {out.stat().st_size:,} bytes  {digest}", flush=True)
    return f"{digest}  {out}"


SNAPSHOTS = {
    "canary-int8": ("model", "Sporer/sherpa-onnx-indic-canary-ne-int8",
                    "7b92a78ae3a3f01230bff3326c040d014844d92a",
                    ["*.onnx", "*.onnx.data", "tokens.txt", "LICENSE", "README.md"]),
    "neptel": ("dataset", "ampixa/neptel", "499a12dd6d3c2ef4e20f1c66c3a279828d4284b5",
               ["v0.2/references.json", "v0.2/audio/*.wav"]),
    "pvspeech": ("dataset", "ampixa/pvspeech", "83dd31d7af18914d4e05554d124740474aba3d94",
                 ["references.json", "audio/*.wav"]),
    "ratna": ("model", "ampixa/ratna-asr", "9169fffb607833dcc16db5121c9141f7f315e8c1",
              ["*.onnx", "tokens.txt", "LICENSE-MODEL.md"]),
    "omni-hf": ("model", "hf-audio/omniasr-llm-7b-v2", "fb443900ac5b6eb2596459d3499657eb28690801", None),
}


def downloads():
    jobs = {
        "tiny-v3": [(f"{TINY_V3}/ne_en_cs_v3_qat_soup.tzf.gz", "tiny-v3/ne_en_cs_v3_qat_soup.tzf.gz",
                    "0209fc0f6a21408ee5454a8f5385b851ec39d2b967e622c82b0e146de3e198bc")],
        "bn": [(f"{TINY}/checkpoints/float32/bn/model.safetensors", "bn/model.safetensors", BN_CHECKSUM)],
        "indic": [(f"{TINY}/checkpoints/float32/gu-bn-pa-si-or-as/model.safetensors", "indic/model.safetensors",
                   "0e2d6a68ca6d34952ba386274ded85308a6514c9a0b5f9b2a12678d54898fbc6")],
        "tiny-ne": [(f"{NE}/model_fp32.pt", "tiny-ne/model_fp32.pt",
                     "bbc0231f31ccb0c4e7076b6c239949658c7ca65db8dee82d3625b570c9dba2b2"),
                    (f"{NE}/ne.tzf.gz", "tiny-ne/ne.tzf.gz",
                     "fc395db25f492385739826d0a018418535eaf18aa17d8deab9b9c9da274b0f31"),
                    (f"{NE}/README.md", "tiny-ne/README.md",
                     "02956df958a55a1e1f529e5282503ac5865bb8564a9532461845f1661902eaad")],
        "slr54-index": [(f"{SLR}/utt_spk_text.tsv", "slr54/utt_spk_text.tsv", SLR_CHECKSUM),
                        (f"{SLR}/LICENSE", "slr54/LICENSE", None),
                        (f"{SLR}/about.html", "slr54/about.html", None)],
        "slr43": [("https://openslr.elda.org/resources/43/ne_np_female.zip", "slr43/ne_np_female.zip",
                   "3f355b543e1fad7af5e63116db871fac8e0a2d2f1a2c8f6ebc742270819da101")],
        "text-full": [(CORP, "text/ne.txt", "620c57b23214ab72a8c659579f6d78dde1fbd24ffef78bf98aa833e85b354452")],
        "text": [(CORP, "text/indic-ne.first-gib", "fb0dc9feda9437832d131afdacf415b77a80f8c59134dde53754d32dd111289f")],
        "parliament": [],
        "fleurs": [],
    }
    for i in range(6):
        name = f"train-{i:05d}-of-00006.parquet"
        jobs["parliament"].append((f"{PARL}/{name}", f"parliament/{name}", None))
    for split, tsv, audio in [
        ("train", "ed229dc2a8a52b0866f58ac7ee0c89bcda0e25920bce15d8eacf58b2671f968d",
         "c936febe64a9ee6a74e7306e682431b84a1511efa1d9f9843b854aa420f93246"),
        ("dev", "af9cbf48a74e91d313d25452fa4be46e612887503233e34b21d403f91991203b",
         "fc1e048e8a56c2c48e882dbdafc378019c1ef3f5f29b2d700608bf9f2e203908"),
        ("test", "49c316f56b01887cd581f701b913545a42dcf22ca00af8cb306b9e25066cebbf",
         "29b05fe545d9d8595f190f598573605cc1554a6351fad82cca02b7f8ad17bf15"),
    ]:
        pair = [(f"{FLEURS}/{split}.tsv", f"fleurs/{split}.tsv", tsv),
                (f"{FLEURS}/audio/{split}.tar.gz", f"fleurs/{split}.tar.gz", audio)]
        jobs["fleurs"].extend(pair)
        if split != "train":
            jobs[f"fleurs-{split}"] = pair
    return jobs


def model_files(name: str) -> dict[str, str]:
    """Return only the requested files, with digests from their own evaluation."""
    inventory = json.loads(Path("results/selection.json").read_text())["files"]
    digests = {path: inventory[path]["sha256"] for path in MODEL_GROUPS[name]
               if path not in INTERVIEW and path not in STYLE}
    if name == "khuskhus-interview":
        spoken = json.loads(Path("results/spoken-choice.json").read_text())["files"]
        digests.update({path: spoken[Path(path).name] for path in INTERVIEW})
    if name == "khuskhus-selector":
        adapted = json.loads(Path("results/selector-frozen.json").read_text())["models"]["style"]
        digests.update({path: adapted[kind] for path, kind in STYLE.items()})
    return digests


def fetch_model(name: str) -> None:
    """Skip correct local copies and reject mismatched ones, including partial downloads."""
    for path, digest in model_files(name).items():
        fetch((f"{HUB}/{path}", path, digest), root=Path("."))


def main() -> None:
    jobs = downloads()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("sources", nargs="+", choices=[*MODEL_GROUPS, *jobs, *SNAPSHOTS, "nepbench", "nepbench-fleurs"])
    args = p.parse_args()
    for source in dict.fromkeys(args.sources):
        if source in MODEL_GROUPS:
            fetch_model(source)
            continue
        if source in ("nepbench", "nepbench-fleurs"):
            jobs[source] = []
            for entry in Path(f"configs/{source}.sha256").read_text().splitlines():
                digest, name = entry.split()
                base = CS_AUDIO if name.startswith("data/validation") else NEPBENCH
                if name.startswith("parquet-data/"):
                    base = GOOGLE
                jobs[source].append((f"{base}/{name}", f"nepbench/{name}", digest))
        if source in SNAPSHOTS:
            from huggingface_hub import snapshot_download
            kind, repo, revision, patterns = SNAPSHOTS[source]
            snapshot_download(repo, repo_type=kind, revision=revision, local_dir=ROOT / source,
                              allow_patterns=patterns, max_workers=args.workers)
        else:
            with ThreadPoolExecutor(args.workers) as pool:
                hashes = list(pool.map(fetch, jobs[source]))
            (ROOT / f"{source}.sha256").write_text("\n".join(hashes) + "\n")


if __name__ == "__main__":
    main()
