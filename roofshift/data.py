"""Select patches from the catalog before looking at any labels."""

import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from subprocess import run

from PIL import Image

ROOT = Path(".cache/roofshift/inria")
REV = "91319835ea7fcbdad25105cbe90af58258259250"
URL = f"https://huggingface.co/datasets/PingL/PolyTopoBench/resolve/{REV}/inria"
HASHES = {
    "splits.csv": "4236e9660525ce3f2f2b82d4660238f5a83fb357f60c0911822a9d81f0fa4ed5",
    "building/train.json": "7087deda9050121f1d13413b354ba0e5235e237d836f7385508dd32a2cc410da",
    "building/val.json": "1ed4a6d69d87feb86c5b7f1a1b36cee8228318feb33234fa554609ea4ed8440c",
}
# city, catalog split -> experiment role, sample count per original image
PLAN = {
    ("austin", "train"): ("source", 2),
    ("vienna", "train"): ("pool", 3),
    ("vienna", "val"): ("test", 6),
}


@dataclass(frozen=True)
class Patch:
    role: str
    split: str
    tile: str
    image_id: int
    name: str

    @property
    def path(self):
        return f"images/{self.split}/{self.name}"


def sample(rows):
    by_tile = defaultdict(list)
    for row in rows:
        key = row["city"], row["split"]
        # The last row/column shifted to the image boundary can overlap a neighbor.
        if key in PLAN and int(row["x0"]) % 512 == int(row["y0"]) % 512 == 0:
            by_tile[key, row["source_tile"]].append(row)

    patches = []
    for (key, tile), candidates in sorted(by_tile.items()):
        role, count = PLAN[key]
        candidates.sort(key=lambda row: sha256(row["file_name"].encode()).digest())
        for row in candidates[:count]:
            patches.append(Patch(role, key[1], tile, int(row["image_id"]), row["file_name"]))

    train = {p.tile for p in patches if p.role != "test"}
    test = {p.tile for p in patches if p.role == "test"}
    if train & test:
        raise ValueError(f"Source tile leakage: {train & test}")
    return patches


def catalog():
    with (ROOT / "splits.csv").open(newline="") as stream:
        return sample(csv.DictReader(stream))


def validate(path, digest):
    if digest:
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {path}")
    else:
        with Image.open(path) as image:
            if image.size != (512, 512) or image.mode != "RGB":
                raise ValueError(f"Unexpected image: {path}")
            image.load()


def fetch(name):
    dest = ROOT / name
    if dest.exists():
        validate(dest, HASHES.get(name))
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    run(["curl", "-fsSL", "--retry", "4", "--max-time", "300",
         "-o", str(part), f"{URL}/{name}"], check=True)
    validate(part, HASHES.get(name))
    part.replace(dest)


if __name__ == "__main__":
    for metadata in HASHES:
        fetch(metadata)
    patches = catalog()
    print(f"Downloading or verifying {len(patches)} patches", flush=True)
    with ThreadPoolExecutor(max_workers=4) as workers:
        for i, _ in enumerate(workers.map(fetch, [p.path for p in patches]), start=1):
            if i % 20 == 0 or i == len(patches):
                print(f"{i}/{len(patches)}", flush=True)
