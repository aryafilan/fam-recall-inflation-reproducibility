"""FAM-INC-005: post-insertion recall error conditioned on exact stability."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
from experiment_fam import SEED, SIZES, EPS, encode, recall, formula, normalise, write_csv
from revision_experiment import REPS

DATA=Path('data/tajweed-counts.csv')
OUT=Path('results')

def main():
    raw=np.genfromtxt(DATA,delimiter=',',names=True)
    counts=np.column_stack([raw[n] for n in raw.dtype.names[2:]])
    rng=np.random.default_rng(SEED)
    orders=[rng.permutation(len(counts)) for _ in range(REPS)]
    old=list(csv.DictReader((OUT/'summary.csv').open()))
    rows=[]; summaries=[]; checks=0; threshold_checks=0
    for scheme in ('peak','balanced'):
        X=normalise(counts,scheme)
        for K in SIZES:
            recent=[]
            for rep,o in enumerate(orders):
                a,p=X[o[:K]],X[o[K:]]
                W=encode(a); y=recall(W,a)
                after,g=formula(p,a,y)
                stable=(after-y[None,:,:]).max(axis=(1,2))<=EPS
                q=np.min(np.where(p[:,None,:]>y[None,:,:]+EPS,y[None,:,:],1.),axis=-1)
                assert np.array_equal(stable,(g<=q+EPS).all(axis=1))
                threshold_checks+=len(p)
                candidate_recall=np.maximum(recall(W,p),p)
                err=np.abs(candidate_recall-p).mean(axis=1)
                for mask in (stable,~stable):
                    if mask.any():
                        j=int(np.flatnonzero(mask)[rep%mask.sum()]); Wp=encode(np.vstack([a,p[j]]))
                        assert np.allclose(candidate_recall[j],recall(Wp,p[j:j+1])[0],atol=EPS,rtol=0)
                        assert bool(stable[j])==bool((recall(Wp,a)-y).max()<=EPS)
                        checks+=1
                r=dict(scheme=scheme,K=K,rep=rep,candidates=len(p),accepted=int(stable.sum()),rejected=int((~stable).sum()),sum_mae_all=float(err.sum()),sum_mae_accepted=float(err[stable].sum()),sum_mae_rejected=float(err[~stable].sum()))
                recent.append(r); rows.append(r)
            n=sum(r['candidates'] for r in recent); acc=sum(r['accepted'] for r in recent); rej=n-acc
            mae=sum(r['sum_mae_all'] for r in recent)/n
            prev=next(r for r in old if r['scheme']==scheme and int(r['K'])==K)
            assert abs(acc/n-float(prev['stable_0.00']))<=EPS
            assert abs(mae-float(prev['new_mae']))<=EPS
            ma=sum(r['sum_mae_accepted'] for r in recent); mr=sum(r['sum_mae_rejected'] for r in recent)
            assert abs(ma+mr-mae*n)<=EPS*n
            summaries.append(dict(scheme=scheme,K=K,reps=REPS,candidate_updates=n,accepted=acc,rejected=rej,reps_with_acceptance=sum(r['accepted']>0 for r in recent),mae_all=mae,mae_accepted=ma/acc if acc else '',mae_rejected=mr/rej if rej else ''))
    write_csv(OUT/'accepted_candidate_summary.csv',summaries)
    write_csv(OUT/'accepted_candidate_replicates.csv',rows)
    (OUT/'accepted_candidate_metadata.json').write_text(json.dumps(dict(id='FAM-INC-005',seed=SEED,eps=EPS,reps=REPS,data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),candidate_checks=threshold_checks,direct_recomputations=checks,aggregation='pooled per-candidate conditional mean; no accepted candidates contribute zero counts, not zero errors',verification='PASS: exact threshold, direct updated memory recall, prior aggregate consistency, conditional decomposition'),indent=2),encoding='utf-8')
    for r in summaries: print(r)

if __name__=='__main__': main()
