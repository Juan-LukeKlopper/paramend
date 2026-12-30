#!/usr/bin/env python3
"""Explicit acquisition of the original Mirage weights and compact archive.

Training itself never downloads anything. This script exists so the two third-party
assets a developer needs are fetched by name, from a pinned revision, and verified
before use. Nothing here is redistributed with Paramend.

  mirage.safetensors  the FP32 checkpoint (583 tensors) that training starts from
  mirage.cact         the original compact archive (806 records) that deployment runs

Both come from the same pinned upstream revision. Pass the kind as the first argument:

    python3 scripts/fetch_mirage.py safetensors /path/mirage.safetensors
    python3 scripts/fetch_mirage.py cact        /path/mirage.cact

The bare form `fetch_mirage.py /path/mirage.safetensors` still works and is what the
original quickstart documented; it means `safetensors`.
"""
import argparse
import hashlib
import pathlib
import urllib.request

REVISION = "3d03cee88c0acbe4e71b94b567ab14e6e55f40c9"
ASSETS = {
    # FP32 checkpoint: the training origin. Apache-2.0 per the model card.
    "safetensors": (
        "mirage.safetensors",
        "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd",
        "sha256",
    ),
    # Original compact archive: the deployment origin. Same upstream revision, and
    # 21,611,043 bytes. The hash is the project's canonical archive identity, so an
    # archive that does not match is refused before it can be used as an origin.
    "cact": (
        "mirage.cact",
        "4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237",
        "sha256",
    ),
}
BASE = "https://huggingface.co/Cactus-Compute/mirage/resolve/" + REVISION + "/"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("first", help="asset kind (safetensors|cact) or the output path")
    ap.add_argument("second", nargs="?", help="output path when the kind is given")
    a = ap.parse_args()

    if a.second is None:
        kind, out = "safetensors", pathlib.Path(a.first)
    else:
        kind, out = a.first, pathlib.Path(a.second)
        if kind not in ASSETS:
            raise SystemExit(f"unknown asset {kind!r}; choose from {sorted(ASSETS)}")

    name, sha, _ = ASSETS[kind]
    if out.exists():
        got = digest(out)
        if got != sha:
            raise SystemExit(f"{out}: expected {sha}, got {got}")
        print(f"verified {sha}  {out}")
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".download")
    if part.exists():
        raise SystemExit(f"{part} exists; inspect it before retrying")
    urllib.request.urlretrieve(BASE + name, part)
    got = digest(part)
    if got != sha:
        raise SystemExit(f"downloaded {name}: expected {sha}, got {got}")
    part.rename(out)
    print(f"verified {sha}  {out}")


if __name__ == "__main__":
    main()
