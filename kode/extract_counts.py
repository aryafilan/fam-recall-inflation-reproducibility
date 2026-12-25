"""Extract surah-level counts from the CC BY 4.0 tajweed annotation file."""
import argparse, csv, hashlib, json, urllib.request
from collections import Counter, defaultdict
from pathlib import Path

COMMIT = "496f71cd191da00fa2a37ded79dbbddb033bb0ad"
BLOB = "ee487e24694ac986f5ad7b0f9855350aae6328bb"
URL = f"https://raw.githubusercontent.com/cpfair/quran-tajweed/{COMMIT}/output/tajweed.hafs.uthmani-pause-sajdah.json"

def extract(raw):
    assert hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() == BLOB
    records = json.loads(raw)
    verses = Counter()
    counts = defaultdict(Counter)
    seen = set()
    for r in records:
        key = (r["surah"], r["ayah"])
        assert key not in seen
        seen.add(key)
        verses[r["surah"]] += 1
        for ann in r["annotations"]:
            counts[r["surah"]][ann["rule"]] += 1
    assert len(records) == 6236 and sorted(verses) == list(range(1, 115))
    rules = sorted({rule for c in counts.values() for rule in c})
    assert len(rules) == 18
    return rules, verses, counts

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, help="Existing downloaded JSON")
    p.add_argument("--out", type=Path, default=Path("data/tajweed-counts.csv"))
    args = p.parse_args()
    if args.raw:
        raw = args.raw.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=90) as r:
            raw = r.read()
    rules, verses, counts = extract(raw)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="ascii", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["surah", "ayah_count", *rules])
        for s in sorted(verses):
            w.writerow([s, verses[s], *(counts[s][r] for r in rules)])
    print(f"{len(verses)} surahs, {sum(verses.values())} verses, {len(rules)} annotation types; blob {BLOB}")

if __name__ == "__main__":
    main()
