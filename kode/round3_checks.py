"""FAM-INC-004: headroom identity and shuffled compatibility checks; no earlier result files overwritten."""
from pathlib import Path
import csv, gzip, hashlib, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiment_fam import EPS, SIZES, normalise, write_csv
from revision_experiment import NULL_SEED, REPS

DATA=Path("data/tajweed-counts.csv")
OUT=Path("results")

def pair_count(X):
    a,b=np.triu_indices(len(X),1)
    p,q=X[a],X[b]
    m=np.minimum(p,q)
    g=m.max(axis=1,keepdims=True)
    unequal=np.abs(p-q)>EPS
    compatible=(~unequal | (g-m<=EPS)).all(axis=1)
    gap=np.where(unequal,g-m,0.).max(axis=1)
    return int(compatible.sum()),float(gap.min()),int((~unequal.any(axis=1)).sum())

def main():
    raw=np.genfromtxt(DATA,delimiter=",",names=True)
    c=np.column_stack([raw[n] for n in raw.dtype.names[2:]])
    shares=c/c.sum(axis=1,keepdims=True)
    rng=np.random.default_rng(NULL_SEED)
    rows=[]
    for rep in range(REPS):
        shuffled=np.column_stack([rng.permutation(shares[:,i]) for i in range(shares.shape[1])])
        assert np.array_equal(np.sort(shuffled,axis=0),np.sort(shares,axis=0))
        for scheme in ("peak","balanced"):
            # Peak repeats FAM-INC-002 shuffles. Balanced applies its usual row/column
            # normalization to the same non-closed shuffled rows.
            X=normalise(shuffled,scheme)
            count,margin,duplicate=pair_count(X)
            rows.append(dict(rep=rep,scheme=scheme,pairs=len(X)*(len(X)-1)//2,
                             compatible=count,min_violation_margin=margin,duplicates=duplicate))
    write_csv(OUT/"round3_shuffled_pairs.csv",rows)
    fixed={}
    for scheme in ("peak","balanced"):
        rows0=list(csv.DictReader(gzip.open(OUT/f"round2_fixed_{scheme}_replicates.csv.gz","rt")))
        groups={}
        for row in rows0:
            groups.setdefault(int(row["rep"]),[]).append(row)
        residuals=[]; totals=[]
        for rr in groups.values():
            K1=next(r for r in rr if int(r["K"])==1)
            target=float(K1["mean_unit_headroom"])
            totals.append(target)
            for r in rr:
                residuals.append(abs(float(r["baseline_mae"])+float(r["mean_unit_headroom"])-target))
        assert max(residuals)<=EPS
        fixed[scheme]={"replicates":len(groups),"size_checks":len(residuals),
                       "mean_constant":float(np.mean(totals)),"max_identity_residual":max(residuals)}
    report={"id":"FAM-INC-004","status":"EXPLORATORY","null_seed":NULL_SEED,
            "data_sha256":hashlib.sha256(DATA.read_bytes()).hexdigest(),"headroom_identity":fixed,
            "shuffle":{}}
    for scheme in ("peak","balanced"):
        rr=[r for r in rows if r["scheme"]==scheme]
        report["shuffle"][scheme]={"shuffles":len(rr),"pairs_per_shuffle":rr[0]["pairs"],
            "pair_checks":sum(r["pairs"] for r in rr),"total_compatible":sum(r["compatible"] for r in rr),
            "max_compatible_per_shuffle":max(r["compatible"] for r in rr),
            "min_violation_margin":min(r["min_violation_margin"] for r in rr),
            "duplicate_pairs":sum(r["duplicates"] for r in rr)}
    (OUT/"round3_metadata.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    # Single panel from fixed-headroom data, no repeated panels or overlaid legend.
    fr=list(csv.DictReader((OUT/"round2_fixed_headroom.csv").open()))
    fig,ax=plt.subplots(figsize=(6.6,3.1),layout="constrained")
    for scheme,color in [("peak","#14689E"),("balanced","#C55A11")]:
        data=sorted((r for r in fr if r["scheme"]==scheme),key=lambda r:int(r["K"]))
        label="Peak" if scheme=="peak" else "Balanced"
        ax.plot(SIZES,[float(r["worst_finite"]) for r in data],"-o",color=color,ms=4,label=label+": fixed candidates")
        ax.plot(SIZES,[float(r["worst_corpus_envelope"]) for r in data],"--s",color=color,ms=4,label=label+": corpus bound")
    ax.set_xscale("log"); ax.set_xticks(SIZES,labels=list(map(str,SIZES)))
    ax.set_xlabel("Memory size"); ax.set_ylabel("Mean worst-case drift")
    ax.grid(alpha=.2); ax.spines[["right","top"]].set_visible(False)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.25),ncol=2,frameon=False,fontsize=9)
    fig.savefig(OUT/"round3_headroom.pdf"); plt.close(fig)
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
