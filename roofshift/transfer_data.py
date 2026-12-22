"""Fetch non-overlapping samples for transfer from Austin to four regions."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from .data import HASHES, catalog, fetch

TARGETS = ("chicago", "kitsap", "tyrol-w", "vienna")


def split(target):
    patches = catalog(target_city=target)
    for role, city, tiles, per_tile in [
        ("source", "austin", 29, 2), ("pool", target, 29, 3), ("test", target, 7, 6)
    ]:
        group = [p for p in patches if p.role == role]
        counts = Counter(p.tile for p in group)
        if len(counts) != tiles or set(counts.values()) != {per_tile}:
            raise ValueError(f"{target}: incomplete {role} sample")
        if not all(p.name.startswith(city + "/") for p in group):
            raise ValueError(f"{target}: unexpected city in {role}")
    if len(set(p.name for p in patches)) != len(patches):
        raise ValueError(f"{target}: duplicate images")
    return patches


def main():
    for name in HASHES:
        fetch(name)
    with ThreadPoolExecutor(max_workers=4) as workers:
        for target in TARGETS:
            print(f"Downloading or verifying {target}", flush=True)
            list(workers.map(fetch, [p.path for p in split(target)]))
            print(f"Ready: {target}", flush=True)


if __name__ == "__main__":
    main()
