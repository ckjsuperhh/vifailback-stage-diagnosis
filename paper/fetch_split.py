"""Download a pinned ViFailBack evaluation split from its manifest."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from urllib.request import urlopen


def download(root, base, local, remote):
    destination = root / local
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(3):
        try:
            with urlopen(base + remote, timeout=45) as response:
                size = response.headers.get("Content-Length")
                if size is not None and destination.is_file() and destination.stat().st_size == int(size):
                    return
                with partial.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
                if size is not None and partial.stat().st_size != int(size):
                    raise OSError(f"Incomplete download: {remote}")
            partial.replace(destination)
            return
        except OSError:
            if attempt == 2:
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--episode", action="append", type=int, help="Download only these episodes.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    episodes = manifest["episodes"]
    if args.episode:
        selected = set(args.episode)
        episodes = [row for row in episodes if row["episode_index"] in selected]
        if {row["episode_index"] for row in episodes} != selected:
            parser.error("At least one requested episode is absent from the split.")
    base = f"https://huggingface.co/datasets/{manifest['source']}/resolve/{manifest['revision']}/"
    args.destination.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(download, args.destination, base, row[field], row[field + "_source"])
            for row in episodes for field in ("video", "state")
        ]
        for future in futures:
            future.result()
    local_manifest = args.destination / "manifest.json"
    local_manifest.write_text(
        json.dumps({**manifest, "episodes": episodes}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"{len(episodes)} episodes ready in {args.destination}")


if __name__ == "__main__":
    main()
