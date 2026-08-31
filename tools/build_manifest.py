import csv
import hashlib
from pathlib import Path

root = Path("data/raw/resisc45")
rows = []

for class_dir in sorted(root.iterdir()):
    if not class_dir.is_dir():
        continue
    for img in sorted(class_dir.iterdir()):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        data = img.read_bytes()
        h = hashlib.blake3(data).hexdigest()
        rows.append({
            "class": class_dir.name,
            "path": str(img),
            "hash": h,
        })

out = Path("data/manifest.csv")
with out.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["class", "path", "hash"])
    for r in rows:
        w.writerow([r["class"], r["path"], r["hash"]])

print(f"written {len(rows)} rows to {out}")
