"""Restore the archived compact logs for the history ablation."""

from pathlib import Path
from shutil import copyfile


ROOT = Path(__file__).resolve().parent.parent


def main():
    for source in sorted((ROOT / "paper/artifacts/development_history").glob("*.jsonl")):
        destination = ROOT / "output" / source.stem / "results.jsonl"
        if destination.exists():
            print(f"Existing log kept at {destination}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, destination)
        print(destination)


if __name__ == "__main__":
    main()
