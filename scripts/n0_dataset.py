"""Prepare the CC BY 4.0 public fixture audio manifest and upstream dataset JSON."""
import hashlib
import json
import os
import subprocess
from pathlib import Path
from urllib.parse import quote

try:
    ROOT = Path(os.environ["ACESTEP_WORK_ROOT"]).resolve()
except KeyError:
    raise SystemExit("Set ACESTEP_WORK_ROOT to the work directory (see README, Install)") from None
CATALOG = "https://incompetech.com/music/royalty-free/pieces.json"
PAGE = "https://incompetech.com/music/royalty-free/music.html"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
ISRC = (
    "USUAN2600004", "USUAN2500003", "USUAN2500002", "USUAN2500001",
    "USUAN2400001", "USUAN2300012", "USUAN2300011", "USUAN2300010",
    "USUAN2300007", "USUAN2300006",
)


def fetch(url, path):
    if not path.exists():
        part = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--retry", "2", "-o", part, url], check=True)
        part.rename(path)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    sources = ROOT / "sources"
    dataset = ROOT / "data" / "n0"
    audio = dataset / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    sources.mkdir(exist_ok=True)
    catalog = sources / "incompetech-pieces.json"
    page = sources / "incompetech.html"
    fetch(CATALOG, catalog)
    fetch(PAGE, page)
    html = page.read_text()
    for evidence in ("Attribution Code", "Kevin MacLeod (incompetech.com)",
                     "creativecommons.org/licenses/by/4.0/", "mp3-royaltyfree"):
        if evidence not in html:
            raise RuntimeError(f"Missing licensing evidence: {evidence}")
    by_isrc = {p["isrc"]: p for p in json.loads(catalog.read_text())}
    manifest, samples = [], []
    for isrc in ISRC:
        track = by_isrc[isrc]
        url = PAGE.rsplit("/", 1)[0] + "/mp3-royaltyfree/" + quote(track["filename"])
        original = audio / f"{isrc}.mp3"
        fetch(url, original)
        print(track["title"], flush=True)
        manifest.append({
            "file": str(original.relative_to(dataset)), "isrc": isrc,
            "title": track["title"], "creator": "Kevin MacLeod", "source": url,
            "metadata": CATALOG, "license_evidence": PAGE,
            "license": LICENSE, "sha256": sha256(original),
            "changes": "Training preprocess uses the first 60 seconds; source file unchanged.",
        })
        samples.append({
            "audio_path": str(original.relative_to(dataset)), "filename": original.name,
            "caption": track["instruments"] + "; " + track["feel"],
            "bpm": int(track["bpm"]) if track["bpm"] else None, "is_instrumental": True,
        })
    (dataset / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (dataset / "dataset.json").write_text(json.dumps({"samples": samples}, indent=2) + "\n")


if __name__ == "__main__":
    main()
