import gzip, collections, json, statistics as st, sys
MAXB=10_305_442
parent={}; E=collections.defaultdict(set)
def add(tag,u,v):
    if u and v and u!=v: E[tag].add((u,v))
with gzip.open('raw/logs_all.tsv.gz','rt') as fh:
    for line in fh:
        blk,li,tx,ev,a1,a2,a3,ints=line.rstrip('\n').split('\t')
        if int(blk)>MAXB: continue
        if ev=='Registration': parent[a1]=a2; continue
        if ev in('NewUserPlace','Upgrade'): add(ev,a2,a1)
        elif ev=='Reinvest': add('Reinvest_ref',a2,a1); add('Reinvest_caller',a1,a3); add('Reinvest_refcaller',a2,a3)
        elif ev=='MissedEthReceive': add(ev,a1,a2)
        elif ev=='SentExtraEthDividends': add(ev,a2,a1)
ch=collections.defaultdict(list)
for c,p in parent.items(): ch[p].append(c)
size={}
def sz(r):
    st_=[(r,0)]
    while st_:
        v,d=st_.pop()
        if d: size[v]=1+sum(size[c] for c in ch.get(v,[]))
        else: st_.append((v,1)); st_.extend((c,0) for c in ch.get(v,[]))
sz([p for p in ch if p not in parent][0])
c=sorted(v for v in size if 300<=size[v]<=2000 and v in parent and size[parent[v]]>2000)
def sub(r):
    o,s=[],[r]
    while s: v=s.pop(); o.append(v); s.extend(ch.get(v,[]))
    return o
subs={r:set(sub(r)) for r in c}
def stats(tags, undirected=False):
    es=set().union(*[E[t] for t in tags])
    if undirected: es={tuple(sorted(e)) for e in es}
    adj=collections.defaultdict(list)
    for u,v in es: adj[u].append(v)
    res=[]
    for r in c:
        S=subs[r]; m=sum(1 for u in S for v in adj.get(u,()) if v in S); res.append((len(S),m))
    return res
all_tags=['NewUserPlace','Upgrade','Reinvest_ref','Reinvest_caller','Reinvest_refcaller','MissedEthReceive','SentExtraEthDividends']
V=[len(subs[r]) for r in c]
print('all cands V',st.mean(V),st.stdev(V))
variants={'all':all_tags,'no_caller':['NewUserPlace','Upgrade','Reinvest_ref','MissedEthReceive','SentExtraEthDividends'],
 'nup_only':['NewUserPlace'],'nup_upg':['NewUserPlace','Upgrade'],'no_missed_extra':['NewUserPlace','Upgrade','Reinvest_ref','Reinvest_caller','Reinvest_refcaller']}
out={}
for k,t in variants.items():
    for und in (False,True):
        s=stats(t,und); d=[2*m/n for n,m in s]
        out[f'{k}{"_und" if und else ""}']=s
        print(f'{k:16s} und={und}  E/V ratio {st.mean(m for n,m in s)/st.mean(V):.3f}  avgdeg {st.mean(d):.2f}±{st.stdev(d):.2f}')
json.dump({'cands':c,'V':V,'variants':out},open('build_seed0/variants.json','w'))
