"""Merge the per-worker log files into one sorted, de-duplicated TSV (raw/logs_all.tsv.gz).
Each worker file may end in a truncated gzip member (worker was stopped); everything flushed before
that point is read. Duplicates (same block, log index) from overlapping restarts are dropped."""
import glob, gzip, os, subprocess, sys, collections
raw = sys.argv[1]
rows = {}
for f in sorted(glob.glob(os.path.join(raw, "logs*.tsv.gz"))):
    if f.endswith("logs_all.tsv.gz"):
        continue
    out = subprocess.run(["zcat", f], capture_output=True, text=True).stdout
    n = 0
    for line in out.splitlines():
        p = line.split("\t")
        if len(p) != 8 or not p[0].isdigit():
            continue  # partial last line of a truncated member
        rows[(int(p[0]), int(p[1]))] = line
        n += 1
    print(f, n, file=sys.stderr)
keys = sorted(rows)
with gzip.open(os.path.join(raw, "logs_all.tsv.gz"), "wt") as fh:
    for k in keys:
        fh.write(rows[k] + "\n")
c = collections.Counter(rows[k].split("\t")[3] for k in keys)
print("total", len(keys), dict(c), "blocks", keys[0][0], keys[-1][0])
# largest gaps between consecutive event blocks, to spot missing ranges
blocks = sorted({k[0] for k in keys})
gaps = sorted(((b2 - b1, b1, b2) for b1, b2 in zip(blocks, blocks[1:])), reverse=True)[:8]
print("largest block gaps:", gaps)
