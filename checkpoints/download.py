"""Download and verify biography checkpoints from the preprint release."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

REPOSITORY = "ifncao/knowledge-editing-locality"
RELEASE = "v1.0.0"


def valid(path, record):
    if not path.is_file() or path.stat().st_size != record["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == record["sha256"]


def main():
    manifest = json.loads(Path(__file__).with_name("CHECKPOINTS.json").read_text())
    worlds = sorted({name.split("/")[0].removeprefix("world") for name in manifest})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", choices=worlds, action="append", help="Omit to download all worlds.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, record in manifest.items():
        relative = Path(name)
        if args.world and relative.parts[0].removeprefix("world") not in args.world:
            continue
        destination = args.output / relative
        if valid(destination, record):
            print(f"Verified {relative}", flush=True)
            continue
        asset = "-".join(relative.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
            downloaded = Path(temporary) / asset
            subprocess.run(
                ["gh", "release", "download", RELEASE, "--repo", REPOSITORY,
                 "--pattern", asset, "--output", str(downloaded)], check=True,
            )
            if not valid(downloaded, record):
                raise ValueError(f"Release asset failed checksum verification: {asset}")
            downloaded.replace(destination)
        print(f"Verified {relative}", flush=True)


if __name__ == "__main__":
    main()
