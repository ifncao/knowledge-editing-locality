"""Snapshot English Wikidata labels and aliases for focal objects; retain exact strings."""

import argparse
import concurrent.futures
import json
import time
from pathlib import Path
import requests

URL = "https://www.wikidata.org/w/api.php"
HEADERS = {
    "User-Agent": "CounterFact semantic coverage research (academic model evaluation, Wikidata public entity labels)"
}


def fetch(batch):
    params = {
        "action": "wbgetentities",
        "ids": "|".join(batch),
        "format": "json",
        "languages": "en",
        "props": "labels|aliases",
    }
    for attempt in range(4):
        try:
            resp = requests.get(URL, params=params, headers=HEADERS, timeout=20)
            resp.raise_for_status()
            data = resp.json()["entities"]
            return {
                key: sorted(
                    set(
                        [v["value"] for v in item.get("aliases", {}).get("en", [])]
                        + [v["value"] for v in item.get("labels", {}).values()]
                    )
                )
                for key, item in data.items()
            }
        except (ValueError, KeyError, requests.RequestException):
            time.sleep(1 + attempt * 2)
    if len(batch) > 1:
        a = len(batch) // 2
        return {**fetch(batch[:a]), **fetch(batch[a:])}
    # The author-source QID spelling is always retained even if Wikidata is unavailable.
    try:
        resp = requests.get(
            f"https://www.wikidata.org/wiki/Special:EntityData/{batch[0]}.json",
            headers=HEADERS,
            timeout=30,
        )
        resp.raise_for_status()
        item = next(iter(resp.json()["entities"].values()))
        return {
            batch[0]: sorted(
                {v["value"] for v in item.get("aliases", {}).get("en", [])}
                | {v["value"] for k, v in item.get("labels", {}).items() if k == "en"}
            )
        }
    except (requests.RequestException, ValueError, KeyError, StopIteration):
        return {batch[0]: []}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    ids = sorted(json.loads(args.manifest.read_text())["spellings"])
    batches = [ids[i : i + 8] for i in range(0, len(ids), 8)]
    out = {}
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for value in pool.map(fetch, batches):
            out.update(value)
    args.output.write_text(
        json.dumps(out, sort_keys=True, ensure_ascii=False, indent=1) + "\n"
    )
    print(
        len(out), sum(bool(a) for a in out.values()), sum(len(a) for a in out.values())
    )
