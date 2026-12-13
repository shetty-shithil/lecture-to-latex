import csv, json, numpy as np
from scipy import stats
N=10000;SEED=0
def load(n):
    return {r['image_id']:(float(r['exact']),float(r['ned'])) for r in csv.DictReader(open(f'results/predictions/test_{n}_scored.csv'))}
def run(a,b):
    A,B=load(a),load(b); ids=sorted(A); assert set(ids)==set(B)
    ar=np.array([A[i][0]==1 for i in ids]);br=np.array([B[i][0]==1 for i in ids])
    oa=int((ar&~br).sum());ob=int((~ar&br).sum());n=oa+ob
    p=min(1.0,2*float(stats.binom.cdf(min(oa,ob),n,.5)))
    d=np.array([A[i][1]-B[i][1] for i in ids]);rng=np.random.default_rng(SEED)
    m=d[rng.integers(0,len(d),size=(N,len(d)))].mean(1);lo,hi=np.percentile(m,[2.5,97.5])
    return dict(a=a,b=b,only_a=oa,only_b=ob,p=p,mean=float(d.mean()),lo=float(lo),hi=float(hi),wil=float(stats.wilcoxon(d,zero_method='wilcox').pvalue))
res=[run('finetune_50k_tilt_20ep','cnn_baseline'),run('qwen_original','cnn_baseline'),run('finetune_20ep','cnn_baseline')]
def holm(ps):
    o=sorted(range(len(ps)),key=lambda i:ps[i]);adj=[0]*len(ps);r=0
    for k,i in enumerate(o): r=max(r,min(1,(len(ps)-k)*ps[i]));adj[i]=r
    return adj
he=holm([r['p'] for r in res]);hn=holm([r['wil'] for r in res])
for r,x,y in zip(res,he,hn): r['p_holm']=x;r['wil_holm']=y;print(r)
json.dump(res,open('cnn_sig.json','w'),indent=1)
