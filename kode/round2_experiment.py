"""FAM-INC-003: replication and headroom analysis.

Run from repository root: python kode/round2_experiment.py
No previous experiment outputs are overwritten. Descriptive, not independent data.
"""
from pathlib import Path
from fractions import Fraction
import csv, gzip, hashlib, io, json, platform, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiment_fam import SEED, SIZES, EPS, encode, recall, overlap, formula, normalise, write_csv
from revision_experiment import ifam, summary, REPS, MASK_SEED

DATA=Path("data/tajweed-counts.csv")
OUT=Path("results")

def close(a,b):
    return np.allclose(a,b,atol=EPS,rtol=0)

def exact_pairs(counts,scheme):
    """Independently certify the pair predicate with exact rational normalization."""
    C=[[int(v) for v in row] for row in counts]
    if scheme=="peak":
        A=[[Fraction(v,max(row)) for v in row] for row in C]
    else:
        P=[[Fraction(v,sum(row)) for v in row] for row in C]
        maxima=[max(col) for col in zip(*P)]
        Z=[[p/m for p,m in zip(row,maxima)] for row in P]
        A=[[z/max(row) for z in row] for row in Z]
    hits=0
    for r,a in enumerate(A):
        for b in A[r+1:]:
            minima=[min(x,y) for x,y in zip(a,b)]
            g=max(minima)
            hits+=all(x==y or m==g for x,y,m in zip(a,b,minima))
    return hits

def corpus_pairs(X,counts,scheme):
    n,d=X.shape
    left,right=np.triu_indices(n,1)
    a,b=X[left],X[right]
    g=np.minimum(a,b).max(axis=1)
    diff=np.abs(a-b)>EPS
    equal=np.abs(np.minimum(a,b)-g[:,None])<=EPS
    criterion=(~diff | equal).all(axis=1)
    direct=[]
    for A,B in zip(a,b):
        pair=np.stack([A,B])
        direct.append(close(recall(encode(pair),pair),pair))
    exact_count=exact_pairs(counts,scheme)
    assert np.array_equal(criterion,direct) and exact_count==int(criterion.sum())
    u=X.max(axis=0)
    return dict(total_pairs=len(left),compatible_pairs=int(criterion.sum()),
                direct_compatible_pairs=int(sum(direct)),rational_compatible_pairs=exact_count,
                duplicate_pairs=int((~diff.any(axis=1)).sum()),
                zero_coordinate_profiles=int((X.min(axis=1)<=EPS).sum()),
                overlap_one_fraction=float((g>=1-EPS).mean()),
                corpus_envelope=u.tolist(),corpus_envelope_min=float(u.min()),
                mean_corpus_radius=float((u-X).max(axis=1).mean()),
                min_corpus_radius=float((u-X).max(axis=1).min()))

def remaining(x,y,c,u):
    """Finite-candidate and envelope-restricted worst-case sup drift per input."""
    yy,g=formula(c,x,y)
    candidate_ceiling=np.minimum(c[:,None,:],g[:,:,None]).max(axis=0)
    finite=np.maximum(candidate_ceiling-y,0.).max(axis=1)
    assert close(finite,(yy-y).max(axis=(0,2)))
    gu=overlap(u[None,:],x)[0]
    restricted=np.maximum(np.minimum(u[None,:],gu[:,None])-y,0.).max(axis=1)
    assert close(restricted,(formula(u[None,:],x,y)[0][0]-y).max(axis=1))
    assert np.all(finite<=restricted+EPS)
    assert np.all(restricted<=1-y.min(axis=1)+EPS)
    # u dominates every stored input, hence overlap = 1 for normal patterns.
    assert close(gu,1.) and close(restricted,(u-y).max(axis=1))
    assert np.all(restricted+(y-x).max(axis=1)+EPS>=(u-x).max(axis=1))
    return finite,restricted

def nearest(a,masked,observed):
    # Equal credit over tied nearest stored profiles. Return expected full-profile MAE.
    dist=np.abs(masked[:,None,:]-a[None,:,:])
    truth=np.abs(a[:,None,:]-a[None,:,:]).mean(axis=2)
    results=[]
    for distances in [dist.mean(axis=2),(dist*observed[:,None,:]).sum(axis=2)/observed.sum(axis=1)[:,None]]:
        ties=distances <= distances.min(axis=1,keepdims=True)+EPS
        results.extend([float(((ties*truth).sum(axis=1)/ties.sum(axis=1)).mean()),
                        float((np.diag(ties)/ties.sum(axis=1)).mean())])
    return results

def metrics(a,c,u,mask):
    y=recall(encode(a),a)
    M=a.max(axis=0)
    out,_=formula(c,a,y)
    delta=out-y[None,:,:]
    exact=delta.max(axis=(1,2))<=EPS
    finite,restricted=remaining(a,y,c,u)
    dom=(c<=M+EPS).all(axis=1)
    masked=np.where(mask,a,0.)
    ym=recall(encode(a),masked)
    yim=recall(ifam(a),masked)
    n0,r0,n1,r1=nearest(a,masked,mask)
    return {k:float(v) for k,v in dict(
        exact=exact.mean(),mae=(y-a).mean(),
        mean_recall=y.mean(),mean_unit_headroom=(1-y).mean(),
        envelope_hit=(y>=M-EPS).mean(),envelope_gap=(M-y).mean(),
        envelope_rule_agreement=(dom==exact).mean(),
        envelope_false_stable=(dom & ~exact).mean(),envelope_false_unstable=(~dom & exact).mean(),
        complete_envelope_recall=(y>=M-EPS).all(axis=1).mean(),
        exact_recall_profile_rate=(np.abs(y-a)<=EPS).all(axis=1).mean(),
        worst_finite_input_mean=finite.mean(),worst_corpus_envelope_input_mean=restricted.mean(),
        worst_unit_input_mean=(1-y.min(axis=1)).mean(),
        worst_finite_set=finite.max(),worst_corpus_envelope_set=restricted.max(),
        masked_fam_mae=np.abs(ym-a).mean(),masked_ifam_mae=np.abs(yim-a).mean(),
        masked_input_mae=np.abs(masked-a).mean(),nn_zero_mae=n0,nn_zero_recognition=r0,
        nn_observed_mae=n1,nn_observed_recognition=r1).items()}

def write_gzip(path,rows):
    buf=io.StringIO(newline="")
    w=csv.DictWriter(buf,fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
    path.write_bytes(gzip.compress(buf.getvalue().encode("utf8"),mtime=0))

def main():
    raw=np.genfromtxt(DATA,delimiter=",",names=True)
    counts=np.column_stack([raw[n] for n in raw.dtype.names[2:]])
    Xs={name:normalise(counts,name) for name in ("peak","balanced")}
    N,D=counts.shape
    info={name:corpus_pairs(X,counts,name) for name,X in Xs.items()}
    (OUT/"round2_pairwise.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    # Hand cases: a nonorthogonal compatible pair, and a visibly incompatible pair.
    assert close(recall(encode(np.array([[1.,.2],[.2,1.]])),np.array([[1.,.2],[.2,1.]])),
                 [[1.,.2],[.2,1.]])
    assert not close(recall(encode(np.array([[1.,.2],[1.,.8]])),np.array([[1.,.2],[1.,.8]])),
                     [[1.,.2],[1.,.8]])
    rng=np.random.default_rng(SEED)
    orders=[rng.permutation(N) for _ in range(REPS)]
    mask_rng=np.random.default_rng(MASK_SEED)
    rows=[]; fixed=[]
    for rep,order in enumerate(orders):
        # Reproduce the identical RNG draws from FAM-INC-002 for its two original variants.
        # The four other arms used d=16,18,16,18 (in that order), with K old profiles.
        for name,dim in [("peak",D),("balanced",D),("drop",D-2),("long",D),
                         ("long_drop",D-2),("shuffle",D)]:
            for K in SIZES:
                mask=np.ones((K,dim),dtype=bool)
                for i in range(K):
                    mask[i,mask_rng.choice(dim,dim//4,replace=False)]=False
                if name not in Xs: continue
                X=Xs[name]; a=X[order[:K]]; c=X[order[K:]]; u=X.max(axis=0)
                rows.append(dict(scheme=name,rep=rep,K=K,**metrics(a,c,u,mask)))
        for name,X in Xs.items():
            x=X[order[:1]]; c=X[order[80:]]; u=X.max(axis=0)
            prev=None
            for K in SIZES:
                a=X[order[:K]]; y=recall(encode(a),x)
                f,h=remaining(x,y,c,u)
                yy,_=formula(c,x,y); stable=((yy-y).max(axis=(1,2))<=EPS)
                vals=np.array([f[0],h[0],(1-y).mean(),1-y.min()])
                if prev is not None:
                    assert np.all(vals<=prev+EPS)
                prev=vals
                fixed.append(dict(scheme=name,rep=rep,K=K,exact=float(stable.mean()),
                    baseline_mae=float((y-x).mean()),mean_recall=float(y.mean()),
                    worst_finite=float(f[0]),worst_corpus_envelope=float(h[0]),
                    mean_unit_headroom=float((1-y).mean()),worst_unit=float(1-y.min())))
    s=summary(rows,["scheme","K"])
    f=summary(fixed,["scheme","K"])
    # Reproduce earlier diagnostic quantities numerically, including exactly the same masks.
    prior=list(csv.DictReader((OUT/"revision_summary.csv").open()))
    checks=0
    for r in s:
        old=next(q for q in prior if q["variant"]=="original_"+r["scheme"] and int(q["K"])==r["K"])
        for new,oldkey in [("exact","exact"),("mae","fam_mae"),("envelope_hit","envelope_cell_rate"),
                            ("envelope_gap","envelope_gap"),("envelope_rule_agreement","envelope_rule_agreement"),
                            ("masked_fam_mae","masked_fam_mae"),("masked_ifam_mae","masked_ifam_mae"),
                            ("masked_input_mae","masked_input_mae")]:
            assert close(r[new],float(old[oldkey])),(new,r["scheme"],r["K"],r[new],old[oldkey])
            checks+=1
    write_csv(OUT/"round2_summary.csv",s)
    write_csv(OUT/"round2_fixed_headroom.csv",f)
    for name in Xs:
        write_gzip(OUT/f"round2_{name}_replicates.csv.gz",[r for r in rows if r["scheme"]==name])
        write_gzip(OUT/f"round2_fixed_{name}_replicates.csv.gz",[r for r in fixed if r["scheme"]==name])
    meta=dict(id="FAM-INC-003",status="EXPLORATORY",seed=SEED,mask_seed=MASK_SEED,reps=REPS,
              sizes=SIZES,eps=EPS,data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
              pair_checks=2*N*(N-1)//2,prior_aggregate_checks=checks,
              growing_candidate_evaluations=2*REPS*sum(N-k for k in SIZES),
              fixed_candidate_evaluations=2*REPS*len(SIZES)*(N-80),
              python=sys.version,numpy=np.__version__,matplotlib=matplotlib.__version__,platform=platform.platform(),
              verification="PASS: pairwise criterion vs direct recall and exact rational arithmetic, finite-family and restricted worst-case, nested headroom, prior aggregate and masked-cue replication")
    (OUT/"round2_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    fig,axs=plt.subplots(2,2,figsize=(7.2,5.45),layout="constrained")
    colors={"peak":"#14689E","balanced":"#C55A11"}
    for scheme,color in colors.items():
        sr=[r for r in s if r["scheme"]==scheme]; fr=[r for r in f if r["scheme"]==scheme]
        lab="Peak" if scheme=="peak" else "Balanced"
        axs[0,0].plot(SIZES,[100*r["envelope_hit"] for r in sr],"-o",label=lab,color=color,ms=3)
        axs[0,0].plot(SIZES,[100*r["exact"] for r in sr],"--s",color=color,ms=3)
        axs[0,1].plot(SIZES,[r["envelope_gap"] for r in sr],"-o",label=lab,color=color,ms=3)
        axs[1,0].plot(SIZES,[r["mean_unit_headroom"] for r in fr],"-o",label=lab,color=color,ms=3)
        axs[1,1].plot(SIZES,[r["worst_finite"] for r in fr],"-o",label=lab,color=color,ms=3)
        axs[1,1].plot(SIZES,[r["worst_corpus_envelope"] for r in fr],"--s",color=color,ms=3)
    titles=["(a) Solid: envelope hits; dashed: stability","(b) Mean gap to moving envelope",
            "(c) Fixed input: mean unit headroom","(d) Fixed input: worst possible drift"]
    for ax,title,ylab in zip(axs.ravel(),titles,["Percentage","Mean gap","Mean 1 − recall","Maximum drift"]):
        ax.set_title(title,fontsize=9)
        ax.set_ylabel(ylab); ax.set_xscale("log"); ax.set_xticks(SIZES,labels=list(map(str,SIZES)))
        ax.set_xlabel("Memory size"); ax.grid(alpha=.2); ax.spines[["right","top"]].set_visible(False)
    axs[0,0].legend(fontsize=7,frameon=False)
    axs[0,1].legend(fontsize=7,frameon=False)
    axs[1,0].legend(fontsize=7,frameon=False)
    axs[1,1].legend(fontsize=7,frameon=False,title="Solid: finite; dashed: corpus bound",title_fontsize=7)
    fig.savefig(OUT/"round2_headroom.pdf"); plt.close(fig)
    print(json.dumps(meta,indent=2))
    print(json.dumps(info,indent=2))
    for r in s:
        print(r["scheme"],r["K"],*[f"{key}={r[key]:.6f}" for key in
              ["exact","envelope_hit","envelope_gap","envelope_rule_agreement","nn_zero_mae","nn_observed_mae",
               "nn_zero_recognition","nn_observed_recognition","worst_corpus_envelope_input_mean"]])
    for r in f:
        print("fixed",r["scheme"],r["K"],*[f"{key}={r[key]:.6f}" for key in
              ["exact","mean_unit_headroom","worst_finite","worst_corpus_envelope","worst_unit"]])

if __name__=="__main__":
    main()
