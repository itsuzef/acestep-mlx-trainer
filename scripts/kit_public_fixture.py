"""Verify that a fixture dataset contains only the frozen public sources."""
import hashlib
import json
from pathlib import Path
import sys


def verify(manifest: Path, root: Path):
    expected = {row["file"]: row["sha256"] for row in json.loads(manifest.read_text())}
    samples = json.loads((root / "dataset.json").read_text())["samples"]
    actual = [row["audio_path"] for row in samples]
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise ValueError("Dataset does not match frozen public sources")
    for path, sha in expected.items():
        with (root / path).open("rb") as audio:
            if hashlib.file_digest(audio, "sha256").hexdigest() != sha:
                raise ValueError(f"Public source hash mismatch: {path}")
    print(f"Verified {len(expected)} public source files")


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
