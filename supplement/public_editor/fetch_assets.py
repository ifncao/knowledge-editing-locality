"""Retrieve the pinned released model, tokenizer and author's moment for independent replay."""

import argparse
import hashlib
from pathlib import Path
import requests

HF = "https://huggingface.co/openai-community/gpt2-xl/resolve/15ea56dee5df4983c59b2538573817e1667135e2/"
CHECKPOINT = {
    "model.safetensors": "0f8b28eb05a8075f48b61b6f35332978c74fc7763fa9fb4051a1c30511736a6a",
    "config.json": "be48115d52314bc27327e160bf10197760db02ea689d10adb24db4102edf7a8a",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "vocab.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
    "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    "tokenizer_config.json": "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f",
}
MOM = (
    "stats/gpt2-xl/wikipedia_stats/transformer.h.17.mlp.c_proj_float32_mom2_100000.npz"
)


def retrieve(path, url, sha):
    if path.exists():
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == sha:
                return
        raise ValueError(f"Existing file failed checksum: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    h = hashlib.sha256()
    with (
        requests.get(url, stream=True, timeout=(30, 150)) as r,
        pending.open("wb") as out,
    ):
        r.raise_for_status()
        for chunk in r.iter_content(4 << 20):
            out.write(chunk)
            h.update(chunk)
    if h.hexdigest() != sha:
        raise ValueError(f"Download failed checksum: {path}")
    pending.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--rome", type=Path, required=True)
    a = p.parse_args()
    for file, sha in CHECKPOINT.items():
        retrieve(a.model / file, HF + file, sha)
    retrieve(
        a.rome / "data" / MOM,
        "https://rome.baulab.info/data/" + MOM,
        "376f29d29b05fed1f5c48daa47b40edb87a239ec817a51bfe4cf68659749bc78",
    )
    retrieve(
        a.rome / "data/dsets/counterfact.json",
        "https://rome.baulab.info/data/dsets/counterfact.json",
        "d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f",
    )
