"""Continue the Forsage log download through the Blockscout API (no key), same TSV format."""
import json, subprocess, time, sys, os, gzip
sys.path.insert(0, os.path.dirname(__file__))
A = "0x5acc84a3e955bdd76467d3348077d003f00ffb97"
from download_logs_ev import EV
KEY = os.environ.get("ETHERSCAN_API_KEY")
API = ("https://api.etherscan.io/v2/api?chainid=1&module=logs&action=getLogs&address=%s&fromBlock=%d&toBlock=%d&page=1&offset=1000&apikey=" + KEY) if KEY \
      else "https://eth.blockscout.com/api?module=logs&action=getLogs&address=%s&fromBlock=%d&toBlock=%d"
END = 26_620_373
out_dir = sys.argv[1]
tag = sys.argv[4] if len(sys.argv) > 4 else ""
state = os.path.join(out_dir, f"state{tag}.json")
if len(sys.argv) > 3:
    END = int(sys.argv[3])
    if not os.path.exists(state): json.dump({"next": int(sys.argv[2]), "end": END}, open(state, "w"))
b = json.load(open(state))["next"]
fh = gzip.open(os.path.join(out_dir, f"logs{tag}.tsv.gz"), "at")
import fcntl
LOCK = os.path.join(out_dir, ".ratelimit")
def throttle(gap=0.36):
    with open(LOCK, "a+") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        lf.seek(0); txt = lf.read().strip()
        last = float(txt) if txt else 0.0
        wait = last + gap - time.time()
        if wait > 0: time.sleep(wait)
        lf.seek(0); lf.truncate(); lf.write(repr(time.time())); lf.flush()
        fcntl.flock(lf, fcntl.LOCK_UN)
def get(lo, hi):
    for t in range(60):
        throttle()
        out = subprocess.run(["curl", "-s", "--max-time", "180", API % (A, lo, hi)], capture_output=True, text=True).stdout
        try:
            d = json.loads(out)
            if d.get("message") in ("OK", "No logs found") or d.get("result") == []:
                return d.get("result") or []
            print("ERRMSG", lo, str(d)[:200], flush=True)
            if "rate limit" in str(d.get("result", "")).lower():
                time.sleep(1); continue
        except Exception:
            print("BAD", lo, out[:200], flush=True)
        time.sleep(min(120, 5 * (t + 1)))
    raise RuntimeError("blockscout failed")
def hx(x): return (int(x[2:] or "0", 16) if isinstance(x, str) and x.startswith("0x") else int(x or 0))
while b <= END:
    res = get(b, END)
    if not res:
        break
    res = [l for l in res if hx(l["blockNumber"]) <= END]
    res.sort(key=lambda l: (hx(l["blockNumber"]), hx(l["logIndex"])))
    last = hx(res[-1]["blockNumber"])
    first = hx(res[0]["blockNumber"])
    if len(res) >= 1000 and last > first:
        keep = [l for l in res if hx(l["blockNumber"]) < last]; nxt = last
    else:
        if len(res) >= 1000: print("WARN block with >=1000 logs", last, flush=True)
        keep = res; nxt = last + 1
    for lg in keep:
        tp = [t for t in lg["topics"] if t]
        name = EV.get(tp[0], tp[0])
        addrs = ["0x" + t[-40:] for t in tp[1:]]
        d = lg["data"][2:]
        ints = [str(int(d[i:i + 64], 16)) for i in range(0, len(d), 64)]
        fh.write("\t".join([str(hx(lg["blockNumber"])), str(hx(lg["logIndex"])), lg["transactionHash"], name,
                            *(addrs + ["", "", ""])[:3], ",".join(ints)]) + "\n")
    fh.flush()
    b = nxt
    json.dump({"next": b, "end": END}, open(state, "w"))
    print(b, len(keep), flush=True)
fh.close()
print("DONE")
