"""Fetch only the raw Q and K slices from the pinned OpenTome checkpoints."""

from pathlib import Path
import json
import csv
import hashlib
import argparse
import struct
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

HERE = Path(__file__).resolve().parent
MODELS = json.loads((HERE / "models.json").read_text())
# Pin the filename-to-SHA256 mapping independently of any regenerated fit results.
REFERENCE_SHA256 = {
    "1b": "8a3d22a6887cafeda48881eafd5c50ebb15f0cdc35344f3fcf71b3d83e2b34bd",
    "340m": "c9b57585e6782bfd4ebe552b66c7ad0b24dc95a312a7305023e0b1843ca4ab96",
}


@lru_cache(None)
def pinned_digests(size):
    middle = "340m-" if size == "340m" else ""
    reference = {}
    with (HERE / f"layers_{size}.csv").open() as f:
        for row in csv.DictReader(f):
            name = f"{row['arch']}-{middle}{row['opt']}_{int(row['layer']):02}_{row['role'].lower()}.f32"
            if name in reference:
                raise ValueError(f"Duplicate reference for {name}")
            reference[name] = row["sha256"]
    digest = hashlib.sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest()
    if digest != REFERENCE_SHA256[size]:
        raise ValueError(f"Unexpected {size} digest reference. Restore the committed layer table.")
    return reference


def verify_slice(name, data, size):
    digest = hashlib.sha256(data).hexdigest()
    if pinned_digests(size)[name] != digest:
        raise ValueError(f"Unexpected Q/K slice digest for {name}. Check the cache and revision.")
    return digest


def fetch(url, start, size):
    """Bound each transfer and reject servers returning full shards."""
    args = [
        "curl",
        "-fsSL",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--connect-timeout",
        "20",
        "--max-time",
        "150",
        "--retry",
        "3",
        "--range",
        f"{start}-{start + size - 1}",
        "--max-filesize",
        str(size),
        "--write-out",
        "%{response_code} %header{content-range}",
        url,
    ]
    payload = subprocess.check_output(args)
    if not payload[size:].startswith(f"206 bytes {start}-{start + size - 1}/".encode()):
        raise ValueError(f"Expected a partial response of {size} bytes at {start}")
    return payload[:size]


def get_header(args):
    model, filename, folder = args
    info = MODELS[model]
    url = f"https://huggingface.co/{info['repo']}/resolve/{info['revision']}/{filename}"
    head = folder / (model + "_" + filename + ".header")
    if not head.exists():
        raw = fetch(url, 0, 65536)
        n = struct.unpack("<Q", raw[:8])[0]
        if n > len(raw) - 8:
            raise ValueError("Header too long for this checkpoint")
        head.write_bytes(raw[: 8 + n])
    raw = head.read_bytes()
    fields = json.loads(raw[8:])
    part = {}
    for name, desc in fields.items():
        match = re.fullmatch(r"model\.layers\.(\d+)\.attn\.([qk])_proj.weight", name)
        if match:
            layer, which = match.groups()
            first, end = desc["data_offsets"]
            width = 1024 if "-340m-" in model else 2048
            rows = width if model.startswith("transformer") else width // 2
            if (
                desc["dtype"] != "F32"
                or desc["shape"] != [rows, width]
                or end - first != rows * width * 4
            ):
                raise ValueError(f"Unexpected {model} shape for {name}")
            part[(int(layer), which)] = (url, first + len(raw), end - first)
    print(model, filename, len(part), flush=True)
    if not part:
        print(list(fields)[:10], flush=True)
    return model, part


def save_one(spec):
    folder, model, layer, which, (url, start, size) = spec
    path = folder / f"{model}_{layer:02}_{which}.f32"
    cached = path.exists()
    data = path.read_bytes() if cached else fetch(url, start, size)
    if len(data) != size:
        raise ValueError(f"Incorrect size for {path}")
    digest = verify_slice(path.name, data, "340m" if "-340m-" in model else "1b")
    if not cached:
        with path.open("xb") as f:
            f.write(data)
    return path.name, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--headers-only", action="store_true")
    p.add_argument("--size", choices=["1b", "340m"], default="1b")
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    models = sorted((m for m in MODELS if ("-340m-" in m) == (a.size == "340m")), reverse=True)
    pieces = {m: {} for m in models}
    shards = [(m, f"model-{i:05}-of-00002.safetensors", a.folder) for m in models for i in (1, 2)]
    if a.size == "340m":
        shards = [(m, "model.safetensors", a.folder) for m in models]
    with ThreadPoolExecutor(a.workers) as pool:
        for m, data in pool.map(get_header, shards):
            pieces[m].update(data)
        for m, d in pieces.items():
            if len(d) != 48:
                raise ValueError(f"{m} has {len(d)} Q/K tensors")
        if a.headers_only:
            return
        jobs = [
            (a.folder, m, i, which, pieces[m][i, which])
            for i in range(24)
            for m in models
            for which in ("q", "k")
        ]
        checks = {}
        for name, digest in pool.map(save_one, jobs):
            checks[name] = digest
            print(len(checks), name, digest[:10], flush=True)
    if len(set(checks.values())) != len(jobs):
        raise ValueError("Repeated weight slice")
    if pinned_digests(a.size) != checks:
        raise ValueError("Unexpected Q/K slice digest, check the cache and revisions")
    (a.folder / f"hashes_{a.size}.json").write_text(
        json.dumps(checks, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
