# All maximal subtrees except the 10 test subtrees of build_forsage.py (same seed), for the training-size experiment.
"""Build the Forsage family as described in Appendix E of the HELM paper.

T: Registration(user, referrer) -> edge referrer -> user.
G: a directed edge for every pair of distinct wallets that appear together in any other event,
   oriented from the upline to the downline wallet:
     NewUserPlace(user, referrer, ...)          referrer -> user
     Upgrade(user, referrer, ...)               referrer -> user
     Reinvest(user, currentReferrer, caller)    currentReferrer -> user (caller pairs not used, see below)
     MissedEthReceive(receiver, from, ...)      receiver -> from
     SentExtraEthDividends(from, receiver, ...) receiver -> from
   Registration events and timestamps are not used for G.
Graphs: maximal subtrees of the referral forest with 300-2000 wallets (the parent's subtree has
more than 2000); G is induced on the subtree's wallets. 10 train + 10 test drawn at random;
vertex labels permuted at random.

Usage: build_forsage.py LOGS_TSV_GZ OUT_DIR [--seed 0]
"""
import argparse, collections, gzip, json, os, random, sys

ap = argparse.ArgumentParser()
ap.add_argument("logs"); ap.add_argument("out")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-block", type=int, default=10_305_442, help="last block (paper: 302,941 registrations, ~3.0M events)")
ap.add_argument("--min", type=int, default=300); ap.add_argument("--max", type=int, default=2000)
ap.add_argument("--n-train", type=int, default=10); ap.add_argument("--n-test", type=int, default=10)
args = ap.parse_args()

parent = {}
pair_edges = collections.Counter()
counts = collections.Counter()
with gzip.open(args.logs, "rt") as fh:
    for line in fh:
        blk, li, tx, ev, a1, a2, a3, ints = line.rstrip("\n").split("\t")
        if int(blk) > args.max_block:
            continue
        counts[ev] += 1
        if ev == "Registration":
            if a1 in parent and parent[a1] != a2:
                print("WARN: user registered twice", a1, file=sys.stderr)
            parent[a1] = a2
            continue
        if ev in ("NewUserPlace", "Upgrade"):
            es = [(a2, a1)]
        elif ev == "Reinvest":
            # only (currentReferrer -> user): with the caller pairs the average degree is 5.9,
            # without them 5.3, which matches Table 1 of the paper (5.2 +- 0.5)
            es = [(a2, a1)]
        elif ev == "MissedEthReceive":
            es = [(a1, a2)]
        elif ev == "SentExtraEthDividends":
            es = [(a2, a1)]
        else:
            continue
        for u, v in es:
            if u and v and u != v:
                pair_edges[(u, v)] += 1

print("events:", dict(counts), file=sys.stderr)
print("registrations:", len(parent), file=sys.stderr)

children = collections.defaultdict(list)
for c, p in parent.items():
    children[p].append(c)
roots = [p for p in children if p not in parent]
print("roots of referral forest:", len(roots), roots[:5], file=sys.stderr)

# subtree sizes (iterative post-order)
size = {}
for r in roots:
    stack = [(r, False)]
    while stack:
        v, done = stack.pop()
        if done:
            size[v] = 1 + sum(size[c] for c in children.get(v, []))
        else:
            stack.append((v, True))
            stack.extend((c, False) for c in children.get(v, []))

cands = [v for v in size if args.min <= size[v] <= args.max and v in parent and size[parent[v]] > args.max]
cands.sort()
print("candidate subtrees:", len(cands), file=sys.stderr)

def subtree(r):
    out, stack = [], [r]
    while stack:
        v = stack.pop(); out.append(v); stack.extend(children.get(v, []))
    return out

# adjacency for induced subgraphs
out_adj = collections.defaultdict(set)
for (u, v) in pair_edges:
    out_adj[u].add(v)

rng = random.Random(args.seed)
pick = rng.sample(cands, args.n_train + args.n_test)
test_roots = set(pick[args.n_train:])
pick = [r for r in cands if r not in test_roots]  # every candidate not in the test set
args.n_train = len(pick)
os.makedirs(args.out, exist_ok=True)
data_dir = os.path.join(args.out, "data", "forsage_all")
man = {"train": [], "test": []}
stats, all_stats = [], []

def build(r):
    nodes = subtree(r)
    S = set(nodes)
    E = [(u, v) for u in nodes for v in out_adj.get(u, ()) if v in S]
    T = [(parent[v], v) for v in nodes if v != r]
    Es = set(E)
    t_in_g = sum((p, c) in Es for p, c in T) / max(1, len(T))
    return nodes, E, T, t_in_g

for r in cands:  # stats over all candidates (cheap enough)
    nodes, E, T, tg = build(r)
    all_stats.append((len(nodes), len(E), tg))

for i, r in enumerate(pick):
    nodes, E, T, tg = build(r)
    perm = list(range(len(nodes))); rng.shuffle(perm)
    idx = {v: perm[k] for k, v in enumerate(nodes)}
    gid = f"A{i:03d}"
    d = os.path.join(data_dir, gid); os.makedirs(d, exist_ok=True)
    vl = "# vertices " + " ".join(map(str, range(len(nodes))))
    with open(os.path.join(d, "G.edgelist"), "w") as f:
        f.write("# directed\n" + vl + "\n" + "".join(f"{idx[u]} {idx[v]}\n" for u, v in E))
    with open(os.path.join(d, "T.edgelist"), "w") as f:
        f.write("# directed\n" + vl + "\n" + "".join(f"{idx[u]} {idx[v]}\n" for u, v in T))
    split = "train" if i < args.n_train else "test"
    man[split].append({"graph_id": gid, "collection": "forsage_all",
                       "G_path": f"data/forsage_all/{gid}/G.edgelist", "T_path": f"data/forsage_all/{gid}/T.edgelist"})
    stats.append({"graph_id": gid, "split": split, "root_wallet": r, "V": len(nodes), "E": len(E),
                  "avg_deg": 2 * len(E) / len(nodes), "T_in_G": tg})

os.makedirs(os.path.join(args.out, "manifests"), exist_ok=True)
for s in ("train",):
    json.dump(man[s], open(os.path.join(args.out, "manifests", f"forsage_all_{s}.json"), "w"), indent=2)
json.dump({"test_roots": sorted(test_roots), "seed": args.seed, "n_candidates": len(cands), "events": dict(counts),
           "registrations": len(parent), "graphs": stats, "candidate_roots": cands},
          open(os.path.join(args.out, "build_info_all.json"), "w"), indent=1)

import statistics as st
def ms(x): return f"{st.mean(x):.1f} ± {st.stdev(x):.1f}"
print("picked 20:  V", ms([s['V'] for s in stats]), " E", ms([s['E'] for s in stats]),
      " deg", ms([s['avg_deg'] for s in stats]), " T-in-G min", min(s['T_in_G'] for s in stats))
print("all cands:  V", ms([a[0] for a in all_stats]), " E", ms([a[1] for a in all_stats]),
      " T-in-G min", min(a[2] for a in all_stats), " mean", st.mean(a[2] for a in all_stats))
