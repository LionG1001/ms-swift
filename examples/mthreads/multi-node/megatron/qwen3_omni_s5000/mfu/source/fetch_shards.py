#!/usr/bin/env python3
"""Robust chunked downloader for the ModelScope snapshot on a slow, flaky egress.

Each host downloads a disjoint subset of the files (manifest index mod --slots
== --slot) into the shared NFS directory, so four nodes pull in parallel. Every
file is split into 256 MiB ranges fetched on separate connections; a stalled
range reconnects from the bytes it already has. A file is assembled and renamed
only after its sha256 matches modelscope_manifest.json, the listing
fetch_verified.py wrote from the ModelScope API.
"""

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote, urlencode

import requests

REPO = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
CHUNK = 256 << 20  # bytes per range request
STREAMS = 8  # concurrent connections per host
STALL = 25  # seconds without data before reconnecting
ALLOWED = {".json", ".safetensors", ".model", ".txt", ".tiktoken", ".jinja", ".py"}


def url_for(path):
    query = urlencode({"Revision": "master", "FilePath": path})
    return f"https://modelscope.cn/api/v1/models/{quote(REPO, safe='/')}/repo?{query}"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for data in iter(lambda: handle.read(8 << 20), b""):
            digest.update(data)
    return digest.hexdigest()


def fetch_range(path, start, end, part):
    """Make `part` hold exactly the bytes [start, end] of `path`, resuming on stalls."""
    want = end - start + 1
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have > want:
            raise RuntimeError(f"{part.name} larger than its range")
        if have == want:
            return
        headers = {"Range": f"bytes={start + have}-{end}"}
        try:
            with requests.get(url_for(path), headers=headers, stream=True, timeout=(15, STALL)) as response:
                if response.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {response.status_code}")
                if response.status_code == 206 and not response.headers.get("Content-Range", "").startswith(f"bytes {start + have}-"):
                    raise RuntimeError("unexpected Content-Range")
                with part.open("ab") as handle:
                    for data in response.iter_content(1 << 20):
                        if data:
                            handle.write(data)
                        if handle.tell() >= want:
                            break
        except (requests.RequestException, RuntimeError) as error:
            print(f"  retry {part.name} at {part.stat().st_size if part.exists() else 0}/{want}: {type(error).__name__}: {str(error)[:70]}", flush=True)
            time.sleep(2)


def fetch_file(item, dest):
    path, size, expected = item["Path"], item["Size"], item["Sha256"]
    target = dest / path
    if target.exists() and target.stat().st_size == size and sha256(target) == expected:
        print("VERIFIED_CACHED", path, size, flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    ranges = [(offset, min(offset + CHUNK, size) - 1) for offset in range(0, size, CHUNK)]
    parts = [target.with_name(f"{target.name}.c{index:03d}") for index in range(len(ranges))]
    started = time.time()
    with ThreadPoolExecutor(STREAMS) as pool:
        futures = [pool.submit(fetch_range, path, start, end, part) for (start, end), part in zip(ranges, parts)]
        for future in as_completed(futures):
            future.result()
    assembled = target.with_name(target.name + ".part")
    with assembled.open("wb") as out:
        for part in parts:
            with part.open("rb") as handle:
                for data in iter(lambda: handle.read(8 << 20), b""):
                    out.write(data)
    got = sha256(assembled)
    if got != expected:
        raise RuntimeError(f"sha256 mismatch for {path}: {got}")
    assembled.replace(target)
    for part in parts:
        part.unlink()
    seconds = time.time() - started
    print(f"VERIFIED {path} {size} {seconds:.0f}s {size / seconds / 1e6:.1f}MB/s", flush=True)


def load_manifest(dest):
    """Return [{Path, Size, Sha256}] for the snapshot, rebuilding the manifest
    from the REST listing when the HubApi copy lacks sha256 digests."""
    path = dest / "modelscope_manifest.json"
    entries = json.loads(path.read_text()) if path.exists() else []
    if not entries or not all(entry.get("Sha256") for entry in entries):
        listing = requests.get(
            f"https://modelscope.cn/api/v1/models/{quote(REPO, safe='/')}/repo/files",
            params={"Recursive": "true"}, timeout=(15, 30),
        ).json()
        entries = [
            {"Path": item["Path"], "Size": item["Size"], "Sha256": item["Sha256"]}
            for item in listing["Data"]["Files"] if item.get("Sha256")
        ]
        path.write_text(json.dumps(entries, indent=2))
    missing = [entry["Path"] for entry in entries if Path(entry["Path"]).suffix in ALLOWED and not entry.get("Sha256")]
    if missing:
        raise RuntimeError(f"listing has no sha256 for {missing}")
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--slot", type=int, required=True)
    parser.add_argument("--slots", type=int, required=True)
    args = parser.parse_args()
    entries = load_manifest(args.dest)
    items = [entry for entry in entries if Path(entry["Path"]).suffix in ALLOWED]
    items.sort(key=lambda entry: (entry["Path"].endswith(".safetensors"), entry["Path"]))
    mine = [entry for index, entry in enumerate(items) if index % args.slots == args.slot]
    print(f"slot {args.slot}/{args.slots}: {len(mine)} files, {sum(e['Size'] for e in mine) / 1e9:.1f} GB", flush=True)
    failed = 0
    for entry in mine:
        for attempt in range(1, 7):
            try:
                fetch_file(entry, args.dest)
                break
            except Exception as error:
                print(f"FILE_ERROR {entry['Path']} attempt {attempt}: {error}", flush=True)
        else:
            print("FILE_FAILED", entry["Path"], flush=True)
            failed += 1
    print("SLOT_DONE", args.slot, "failed", failed, flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
