"""Download all event logs of the Forsage contract (Appendix E) via a public RPC, decoded to TSV.
Columns: block, log_index, tx_hash, event, addr1, addr2, addr3, ints (comma-separated)."""
import json, subprocess, time, sys, os, gzip
URL = "https://gateway.tenderly.co/public/mainnet"
A = "0x5acc84a3e955bdd76467d3348077d003f00ffb97"
EV = {
 "0x309bb360e8b69c23937ccc5fb01f9aeeead1c95a99604e175113ff82f2b1723a": "Registration",
 "0xa00c953eff38ec1b71e7fe060b2ab8df0bbe5354319fbdde4fbdafd6324386a6": "Reinvest",
 "0x18a92df19fd94d6cfff209966673a5ca05a1c8e2bb68e097fce2bdc2ed811119": "Upgrade",
 "0x68062c5925c4317adf3a7095478d28b33fd8b41458bc7620b61bc46bf1b24d82": "NewUserPlace",
 "0xfc0cb63f8dbd6b20ceb84a3c5358a41576a1479e6ecd040b4b985525dc09a709": "MissedEthReceive",
 "0xf0ddc65c0d411f042f723dcfa1b7d13e85a35b7b70761d447c6500411cacf328": "SentExtraEthDividends",
}
def call(m, p):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": m, "params": p})
    for t in range(10):
        out = subprocess.run(["curl", "-s", "--max-time", "180", "-X", "POST", "-H", "Content-Type: application/json",
                              "--data", body, URL], capture_output=True, text=True).stdout
        try:
            return json.loads(out)
        except Exception:
            time.sleep(3 * (t + 1))
    raise RuntimeError("rpc failed")
out_dir = sys.argv[1]
start = int(sys.argv[2]) if len(sys.argv) > 2 else 9_300_000
end = int(call("eth_blockNumber", [])["result"], 16)
state = os.path.join(out_dir, "state.json")
if os.path.exists(state):
    start = json.load(open(state))["next"]
span = 4000
fh = gzip.open(os.path.join(out_dir, "logs.tsv.gz"), "at")
unknown = 0
rl = 0
span = 2000
b = start
while b <= end:
    e = min(b + span - 1, end)
    r = call("eth_getLogs", [{"address": A, "fromBlock": hex(b), "toBlock": hex(e)}])
    if "error" in r:
        msg = str(r["error"])
        if "rate limit" in msg.lower() or "429" in msg or "too many" in msg.lower():
            rl += 1; print("RATE", b, rl, flush=True); time.sleep(min(120, 10 * rl)); continue
        if span > 1 and ("more than" in msg or "range" in msg or "limit" in msg.lower() or "too" in msg.lower()):
            span = max(1, span // 2); time.sleep(1); continue
        print("ERR", b, e, msg, flush=True); time.sleep(10); continue
    for lg in r["result"]:
        name = EV.get(lg["topics"][0])
        if name is None:
            unknown += 1; name = lg["topics"][0]
        addrs = ["0x" + t[-40:] for t in lg["topics"][1:]]
        d = lg["data"][2:]
        ints = [str(int(d[i:i + 64], 16)) for i in range(0, len(d), 64)]
        if name == "Registration":   # (user, referrer, userId) indexed; referrerId in data
            pass
        fh.write("\t".join([str(int(lg["blockNumber"], 16)), str(int(lg["logIndex"], 16)), lg["transactionHash"], name,
                            *(addrs + ["", "", ""])[:3], ",".join(ints)]) + "\n")
    fh.flush()
    json.dump({"next": e + 1, "end": end, "unknown": unknown}, open(state, "w"))
    rl = 0
    time.sleep(0.5)
    if len(r["result"]) < 8000 and span < 64000: span *= 2
    b = e + 1
    print(b, end, span, len(r["result"]), flush=True)
fh.close()
print("DONE unknown", unknown)
