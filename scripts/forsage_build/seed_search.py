import json, random, gzip, statistics as st, numpy as np, itertools
d=json.load(open('build_seed0/variants.json')); c=d['cands']; Vd=dict(zip(c,d['V']))
uid={}
with gzip.open('raw/logs_all.tsv.gz','rt') as fh:
    for l in fh:
        p=l.split('\t')
        if p[3]=='Registration' and int(p[0])<=10_305_442: uid[p[4]]=int(p[6],16)
orders={'addr':sorted(c),'uid':sorted(c,key=lambda x:uid[x]),'size':sorted(c,key=lambda x:(Vd[x],x))}
def ok(vs):
    m=np.mean(vs); s1=np.std(vs,ddof=1); s0=np.std(vs)
    return round(m)==1155 and (round(s1)==691 or round(s0)==691)
hits=[]
for oname,o in orders.items():
    n=len(o)
    for seed in range(0,5000):
        picks={}
        picks['py_sample']=random.Random(seed).sample(o,20)
        r=random.Random(seed); oo=o[:]; r.shuffle(oo); picks['py_shuffle']=oo[:20]
        picks['np_rng_choice']=[o[i] for i in np.random.default_rng(seed).choice(n,20,replace=False)]
        picks['np_rng_perm']=[o[i] for i in np.random.default_rng(seed).permutation(n)[:20]]
        picks['np_rs_choice']=[o[i] for i in np.random.RandomState(seed).choice(n,20,replace=False)]
        picks['np_rs_perm']=[o[i] for i in np.random.RandomState(seed).permutation(n)[:20]]
        # split 131/132 first then 10 each
        pr=np.random.default_rng(seed).permutation(n); tr=[o[i] for i in pr[:131]]; te=[o[i] for i in pr[131:]]
        r2=random.Random(seed); picks['split_then_sample']=r2.sample(tr,10)+r2.sample(te,10)
        for k,p in picks.items():
            if ok([Vd[x] for x in p]): hits.append((oname,k,seed,p))
print(len(hits))
for h in hits[:20]: print(h[0],h[1],h[2], np.mean([Vd[x] for x in h[3]]))
json.dump(hits,open('build_seed0/seed_hits.json','w'))
