"""Extract the OzFish crops zip into a flat folder with the original file names.

The Pawsey portal download stores each crop as
    assets/projects/FDFML/crops/<name>.png-<n>-1.png
This script writes it as <name>.png so the names match crop_metadata.csv.
Re-running it skips files that are already extracted.

Usage:
    python fish_classifier/scripts/extract_crops.py fish_classifier/data/crops-zip.zip fish_classifier/data/crops
"""
import re
import shutil
import sys
import zipfile
from pathlib import Path

zip_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
suffix = re.compile(r"(\.png)-\d+-\d+\.png$")
n = 0
with zipfile.ZipFile(zip_path) as z:
    for info in z.infolist():
        if info.is_dir() or not info.filename.endswith(".png"):
            continue
        name = suffix.sub(r"\1", info.filename.rsplit("/", 1)[1])
        target = out_dir / name
        n += 1
        if target.exists() and target.stat().st_size == info.file_size:
            continue
        with z.open(info) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
        if n % 10000 == 0:
            print(n, flush=True)
print("extracted", n, "crops to", out_dir)
