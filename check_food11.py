"""Check Food-11 counts, labels, image decoding, and nested duplicate files."""
import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default="data/food11")
    args = parser.parse_args()
    root = Path(args.root)
    expected = {"training": 9866, "validation": 3430, "evaluation": 3347}
    errors = []
    hashes = {}
    for split, count in expected.items():
        folder = root / split
        files = sorted(folder.glob("*.jpg"))
        labels, modes = Counter(), Counter()
        sizes = []
        bad_names, broken = [], []
        for path in files:
            match = re.fullmatch(r"(\d+)_(\d+)\.jpg", path.name)
            if not match or not 0 <= int(match[1]) <= 10:
                bad_names.append(path.name)
            else:
                labels[int(match[1])] += 1
            try:
                hashes[(split, path.name)] = hashlib.sha256(path.read_bytes()).digest()
                with Image.open(path) as img:
                    img.load()  # Fully decode pixels; merely opening is insufficient.
                    modes[img.mode] += 1
                    sizes.append(img.size)
            except Exception as exc:
                broken.append((path.name, str(exc)))
        print(f"{split}: {len(files)} / {count} images", flush=True)
        print(f"  labels: {dict(sorted(labels.items()))}")
        print(f"  modes: {dict(modes)}")
        if sizes:
            print(f"  width: {min(w for w,h in sizes)}..{max(w for w,h in sizes)}, "
                  f"height: {min(h for w,h in sizes)}..{max(h for w,h in sizes)}")
        print(f"  invalid names: {len(bad_names)}, unreadable images: {len(broken)}", flush=True)
        if len(files) != count or set(labels) != set(range(11)) or bad_names or broken:
            errors.append(split)
            print(f"  name examples: {bad_names[:10]}; decoding errors: {broken[:10]}")

    nested = root / "food-11"
    if nested.is_dir():
        nested_files = {
            (split, p.name): p
            for split in expected
            for p in (nested / split).glob("*.jpg")
        }
        identical = nested_files.keys() == hashes.keys()
        if identical:
            identical = all(
                hashlib.sha256(path.read_bytes()).digest() == hashes[key]
                for key, path in nested_files.items()
            )
        print(f"Nested food-11 copy: {len(nested_files)} images; "
              f"byte-identical to outer splits: {identical}")
    print("PASS" if not errors else f"FAIL: {errors}")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
