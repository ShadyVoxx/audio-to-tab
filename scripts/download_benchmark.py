"""Download the benchmark recordings from Zenodo (about 1.9 GB, CC BY 4.0),
plus a few non-guitar sounds from ESC-50 (CC BY-NC) and LibriSpeech (CC BY 4.0).

    uv run python scripts/download_benchmark.py [name ...]
"""

import hashlib
import json
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(__file__).parent.parent / "data"
SOURCES = {
    "guitar-techs": (14963133, ["P1_singlenotes.zip", "P2_singlenotes.zip", "P3_music.zip",
                                "P1_techniques.zip", "P1_scales.zip",
                                "P2_techniques.zip", "P2_scales.zip"]),
    "egset12": (11406378, None),  # None = every wav and jams file
    "guitarset": (3371780, ["annotation.zip", "audio_mono-mic.zip"]),
}
GUITARSET_FOLDERS = {"annotation.zip": "annotation", "audio_mono-mic.zip": "audio"}


def fetch(folder: Path, entry: dict) -> str:
    name = Path(entry["key"]).name
    target = folder / name
    unpacked = folder / GUITARSET_FOLDERS.get(name, target.stem)
    if target.exists() or (name.endswith(".zip") and unpacked.exists()):
        return f"have {name}"
    partial = folder / (name + ".part")
    digest = hashlib.md5()
    with urllib.request.urlopen(entry["links"]["self"], timeout=60) as response, open(partial, "wb") as out:
        while block := response.read(1 << 20):
            digest.update(block)
            out.write(block)
    if "md5:" + digest.hexdigest() != entry["checksum"]:
        partial.unlink()
        raise RuntimeError(f"{name}: checksum mismatch, try again")
    if name.endswith(".zip"):
        temporary = folder / (name + ".unpacking")
        with zipfile.ZipFile(partial) as archive:
            archive.extractall(temporary)
        temporary.rename(unpacked)
        partial.unlink()
    else:
        partial.rename(target)
    return f"got {name}"


def fetch_other_sounds() -> None:
    """Speech, typing, coughing...: things a mic hears that must not become notes."""
    folder = DATA / "not-guitar"
    folder.mkdir(parents=True, exist_ok=True)
    base = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/"
    with urllib.request.urlopen(base + "meta/esc50.csv", timeout=60) as response:
        rows = [line.split(",") for line in response.read().decode().splitlines()[1:]]
    wanted = {"keyboard_typing", "mouse_click", "coughing", "footsteps", "clapping", "vacuum_cleaner", "laughing"}
    urls = {}
    for kind in sorted(wanted):
        for row in [r for r in rows if r[3] == kind][:4]:
            urls[f"{kind}-{row[0]}"] = base + "audio/" + row[0]
    for name in ("5703-47212-0000", "3436-172162-0000"):
        urls[f"speech-{name}.ogg"] = f"https://librosa.org/data/audio/{name}.ogg"
    for name, url in urls.items():
        if not (folder / name).exists():
            with urllib.request.urlopen(url, timeout=60) as response:
                (folder / name).write_bytes(response.read())
    print(f"got {len(urls)} non-guitar sounds")


def main(names: list[str]) -> None:
    if not names or "not-guitar" in names:
        fetch_other_sounds()
    names = [n for n in names if n != "not-guitar"] if names else ["guitar-techs", "egset12"]
    jobs = []
    for source in names:
        record, wanted = SOURCES[source]
        folder = DATA / source
        folder.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"https://zenodo.org/api/records/{record}", timeout=60) as response:
            files = json.load(response)["files"]
        jobs += [(folder, f) for f in files
                 if (f["key"] in wanted if wanted else f["key"].endswith((".wav", ".jams")))]
    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(lambda job: fetch(*job), sorted(jobs, key=lambda job: job[1]["size"])):
            print(line, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
