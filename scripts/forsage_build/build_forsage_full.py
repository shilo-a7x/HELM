"""The whole Forsage referral tree as one graph (same G and T definitions as build_forsage.py),
for a zero-shot scalability run. Vertex labels permuted at random (seed 0)."""
import collections, gzip, os, random, sys
logs, out = sys.argv[1], sys.argv[2]
MAXB = 10_305_442
parent, E = {}, set()
with gzip.open(logs, "rt") as fh:
    for line in fh:
        blk, li, tx, ev, a1, a2, a3, ints = line.rstrip("\n").split("\t")
        if int(blk) > MAXB: continue
        if ev == "Registration": parent[a1] = a2; continue
        if ev in ("NewUserPlace", "Upgrade", "Reinvest", "SentExtraEthDividends"): e = (a2, a1)
        elif ev == "MissedEthReceive": e = (a1, a2)
        else: continue
        if e[0] and e[1] and e[0] != e[1]: E.add(e)
nodes = sorted(set(parent) | set(parent.values()))
S = set(nodes); roots = [v for v in nodes if v not in parent]
assert len(roots) == 1, roots
E = sorted((u, v) for u, v in E if u in S and v in S)
T = [(parent[v], v) for v in nodes if v in parent]
Es = set(E); assert all(t in Es for t in T), "T not in G"
rng = random.Random(0); perm = list(range(len(nodes))); rng.shuffle(perm)
idx = {v: perm[k] for k, v in enumerate(nodes)}
d = os.path.join(out, "data", "forsage_full", "FULL"); os.makedirs(d, exist_ok=True)
vl = "# vertices " + " ".join(map(str, range(len(nodes))))
for name, es in (("G", E), ("T", T)):
    with open(os.path.join(d, f"{name}.edgelist"), "w") as f:
        f.write("# directed\n" + vl + "\n" + "".join(f"{idx[u]} {idx[v]}\n" for u, v in es))
print("V", len(nodes), "E", len(E), "T", len(T), "root", roots[0], "->", idx[roots[0]])
