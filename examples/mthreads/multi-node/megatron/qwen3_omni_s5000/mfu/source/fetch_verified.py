"""Download the public model snapshot with resumable, independently verified shards."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import quote, urlencode
import uuid

import requests
from modelscope.hub.api import HubApi


def valid(path, item):
    if not path.is_file() or path.stat().st_size != item["Size"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for data in iter(lambda: handle.read(8 << 20), b""):
            digest.update(data)
    return digest.hexdigest() == item["Sha256"]


def transfer(target, item, url):
    part = target.with_name(target.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    if offset < item["Size"]:
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with requests.get(url, headers=headers, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            append = offset > 0 and response.status_code == 206
            if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise RuntimeError(f"unexpected byte range for {target.name}")
            with part.open("ab" if append else "wb") as handle:
                for data in response.iter_content(chunk_size=2 << 20):
                    if data:
                        handle.write(data)
                    if handle.tell() > item["Size"]:
                        raise RuntimeError(f"download larger than expected for {target.name}")
    if not valid(part, item):
        if part.exists() and part.stat().st_size >= item["Size"]:
            part.replace(part.with_name(part.name + ".invalid." + uuid.uuid4().hex[:8]))
        raise RuntimeError(f"sha256 or size mismatch for {target.name}")
    part.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--revision", default="master")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    entries = HubApi().get_model_files(args.repo, revision=args.revision, recursive=True)
    allowed = {".json", ".safetensors", ".model", ".txt", ".tiktoken", ".jinja", ".py"}
    entries = [
        item for item in entries
        if Path(item["Path"]).suffix in allowed and item["Path"] not in args.exclude
    ]
    if not any(item["Path"].endswith(".safetensors") for item in entries):
        raise RuntimeError("Model manifest contains no weight shards")
    (args.destination / "modelscope_manifest.json").write_text(json.dumps(entries, indent=2))

    def fetch(item):
        path = args.destination / item["Path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if valid(path, item):
            print("VERIFIED_CACHED", item["Path"], item["Size"], flush=True)
            return
        query = urlencode({"Revision": args.revision, "FilePath": item["Path"]})
        url = f"https://modelscope.cn/api/v1/models/{quote(args.repo, safe='/')}/repo?{query}"
        for attempt in range(3):
            try:
                transfer(path, item, url)
                print("VERIFIED", item["Path"], item["Size"], flush=True)
                return
            except (requests.RequestException, OSError, RuntimeError) as error:
                print("TRANSFER_ERROR", item["Path"], attempt + 1, str(error).split("?", 1)[0], flush=True)
                if attempt == 2:
                    raise
                time.sleep(2**attempt)

    entries.sort(key=lambda item: (item["Path"].endswith(".safetensors"), item["Path"]))
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for _ in executor.map(fetch, entries):
            pass
    print("SNAPSHOT_VERIFIED", len(entries), sum(item["Size"] for item in entries), flush=True)


if __name__ == "__main__":
    main()
