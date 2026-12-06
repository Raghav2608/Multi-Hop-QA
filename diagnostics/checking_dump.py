import bz2, json, os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
root = Path(os.getenv("PP_WIKIDUMP_PATH", r"D:\Datasets\hotpotQA\enwiki-20171001-pages-meta-current-withlinks-processed"))

print("root:", root, "| exists:", root.exists())
if root.exists():
    print("top-level contents:", [p.name for p in list(root.iterdir())[:10]])

files = sorted(root.rglob("*.bz2"))
print("bz2 files found:", len(files))
if not files:
    raise SystemExit("No .bz2 files under root. Check the path / extraction (see notes).")
print("first file:", files[0])

with bz2.open(files[0], "rt", encoding="utf-8") as fh:
    line = next(l for l in fh if l.strip())

rec = json.loads(line)
print("keys:", list(rec.keys()))
print("'<a ' in raw line   :", "<a " in line)
print("'href=' in raw line :", "href=" in line)
for k, v in rec.items():
    s = json.dumps(v)
    print(f"{k:24s} len={len(s):>6}  has_href={'href=' in s}")
print(json.dumps(rec, indent=1)[:1500])