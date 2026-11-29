"""Prepare public English aliases without looking at the edit results."""

import argparse
import concurrent.futures
import gzip
import json
from pathlib import Path
import sys
import requests

PRIMARY = Path(__file__).resolve().parent.parent / "public_editor"
sys.path.insert(0, str(PRIMARY))
from collect_aliases import fetch, HEADERS


def fallback(q):
    try:
        res = requests.get(
            f"https://www.wikidata.org/wiki/Special:EntityData/{q}.json",
            headers=HEADERS,
            timeout=18,
        )
        res.raise_for_status()
        item = next(iter(res.json()["entities"].values()))
        return sorted(
            {v["value"] for v in item.get("aliases", {}).get("en", [])}
            | {v["value"] for k, v in item.get("labels", {}).items() if k == "en"}
        )
    except (requests.RequestException, ValueError, KeyError, StopIteration):
        return []


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("frame", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with (
        gzip.open(a.frame, "rt") if a.frame.suffix == ".gz" else a.frame.open()
    ) as data:
        all_q = json.load(data)["spellings"]
    aliases = {
        q: v
        for q, v in json.loads((PRIMARY / "aliases.json").read_text()).items()
        if q in all_q
    }
    missing = sorted(set(all_q) - set(aliases))
    batches = [missing[i : i + 15] for i in range(0, len(missing), 15)]
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for part in pool.map(fetch, batches):
            aliases.update(part)
    problems = [q for q in all_q if not aliases.get(q)]
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for q, v in zip(problems, pool.map(fallback, problems)):
            aliases[q] = v
    assert set(aliases) == set(all_q)
    a.out.write_text(
        json.dumps(aliases, sort_keys=True, ensure_ascii=False, indent=1) + "\n"
    )
    print(
        "Aliases complete",
        len(aliases),
        sum(bool(v) for v in aliases.values()),
        flush=True,
    )
