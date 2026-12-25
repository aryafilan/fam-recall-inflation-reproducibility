"""FAM-INC-002: diagnostic/controlled experiments after provisional review.

Run from repository root: python kode/revision_experiment.py
The original experiment is left intact. All comparisons are descriptive.
"""
from pathlib import Path
import hashlib, json, sys, platform, gzip, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiment_fam import SEED, SIZES, EPS, encode, recall, overlap, formula, normalise, write_csv

REPS = 100
NULL_SEED = 20261226
MASK_SEED = 20261227
OUT = Path("results")
DATA = Path("data/tajweed-counts.csv")

def ifam(a):
    # Gödel residual: I(u,v)=1 if u<=v, otherwise v.
    v = a[:, :, None]
    u = a[:, None, :]
    return np.where(u <= v, 1., v).min(axis=0)

def nearest_scores(y, a):
    distances = np.abs(y[:, None, :] - a[None, :, :]).mean(axis=-1)
    nearest = distances <= distances.min(axis=1, keepdims=True) + EPS
    own = np.diag(nearest)
    ties = nearest.sum(axis=1)
    return float((own / ties).mean()), float((own & (ties == 1)).mean())

def assess(a, p, *, baselines=False, mask_rng=None):
    W = encode(a)
    y = recall(W, a)
    out, g = formula(p, a, y)
    drift = out - y[None, :, :]
    stable = drift.max(axis=(1,2)) <= EPS
    M = a.max(axis=0)
    # This is a diagnostic approximation, not a general equivalence.
    dominated = (p <= M + EPS).all(axis=1)
    # Exact envelope characterization; check at each old input/component.
    g_old = overlap(a, a)
    witness = ((a[:,None,:] >= M[None,None,:]-EPS)
               & (g_old[:,:,None] >= M[None,None,:]-EPS)).any(axis=0)
    assert np.array_equal(witness, y >= M-EPS)
    assert np.all(y <= M + EPS)
    # Pairwise characterization of perfect clean recall for normal autoassociations.
    different = np.abs(a[:,None,:] - a[None,:,:]) > EPS
    pair_threshold = np.where(different, np.minimum(a[:,None,:],a[None,:,:]),1.).min(axis=-1)
    assert bool(np.all(g_old <= pair_threshold+EPS)) == bool(np.allclose(y,a,rtol=0,atol=EPS))
    # The envelope gives a lower bound for maximal drift, with an explicit error bound.
    G = g.max(axis=1)
    proxy = np.maximum(np.minimum(p,G[:,None])-M,0.).max(axis=1)
    actual = drift.max(axis=(1,2))
    eta = (M-y).max()
    assert np.all(proxy <= actual+EPS) and np.all(actual <= proxy+eta+EPS)
    extreme,_ = formula(np.ones((1,a.shape[1])),a,y)
    assert np.allclose(extreme-y,1-y,atol=EPS,rtol=0)
    unit_g = g >= 1-EPS
    # Pairwise stability for g=1 is equivalent to candidate <= old recall.
    pair_stable = drift.max(axis=-1) <= EPS
    pair_dom = (p[:,None,:] <= y[None,:,:]+EPS).all(axis=-1)
    assert np.array_equal(pair_stable[unit_g], pair_dom[unit_g])
    saturated = (y >= M - EPS).all(axis=1)
    if saturated.all():
        G = g.max(axis=1)
        threshold = (np.minimum(p, G[:,None]) <= M+EPS).all(axis=1)
        assert np.array_equal(stable, threshold)
    row = dict(exact=stable.mean(), tolerance05=(drift.max(axis=(1,2))<=.05+EPS).mean(),
               fam_mae=np.abs(y-a).mean(), drift=drift.mean(),
               envelope_mae=np.abs(M-a).mean(), envelope_gap=(M-y).mean(),
               envelope_sup_gap=eta, envelope_proxy_agreement=((proxy<=EPS)==stable).mean(),
               envelope_recall_rate=saturated.mean(), envelope_cell_rate=witness.mean(),
               candidate_dom_rate=dominated.mean(), envelope_rule_agreement=(dominated==stable).mean(),
               envelope_false_stable=(dominated & ~stable).mean(),
               envelope_false_unstable=(~dominated & stable).mean())
    if baselines:
        centroid = np.broadcast_to(a.mean(axis=0), a.shape)
        median = np.broadcast_to(np.median(a,axis=0), a.shape)
        I = ifam(a); yi = recall(I,a)
        assert np.allclose(yi,a,atol=EPS,rtol=0)
        # Mask exactly floor(d/4) features for each query. Models see the same query.
        masked = a.copy()
        for i in range(len(a)):
            masked[i,mask_rng.choice(a.shape[1], a.shape[1]//4, replace=False)] = 0.
        ym = recall(W,masked)
        yim = recall(I,masked)
        assert np.all(yim >= masked-EPS) and np.all(yim <= a+EPS)
        f, s = nearest_scores(y,a)
        fi, si = nearest_scores(yi,a)
        row.update(centroid_mae=np.abs(centroid-a).mean(), median_mae=np.abs(median-a).mean(),
                   ifam_mae=np.abs(yi-a).mean(), fam_nearest_credit=f, fam_unique_nearest=s,
                   ifam_nearest_credit=fi, ifam_unique_nearest=si, chance=1/len(a),
                   masked_fam_mae=np.abs(ym-a).mean(), masked_ifam_mae=np.abs(yim-a).mean(),
                   masked_input_mae=np.abs(masked-a).mean())
    return {k:float(v) for k,v in row.items()}

def fixed_design(X, orders):
    rows=[]
    for rep, order in enumerate(orders):
        p = X[order[80:]]     # same 34 candidates at every K
        prev = None
        for k in SIZES:
            a=X[order[:k]]
            ya=recall(encode(a),a)
            for label, protected, y in [("fixed_one",a[:1],ya[:1]),("growing",a,ya)]:
                yy,_=formula(p,protected,y)
                drift=yy-y[None,:,:]
                isstable=drift.max(axis=(1,2)) <= EPS
                if label=="fixed_one":
                    if prev is not None:
                        assert np.all(isstable >= prev)
                    prev=isstable.copy()
                rows.append(dict(rep=rep,K=k,protected=label,candidates=len(p),
                                 exact=float(isstable.mean()),drift=float(drift.mean()),
                                 mae=float(np.abs(y-protected).mean())))
    return rows

def summary(rows, groups):
    result=[]
    keys=sorted(set(tuple(r[g] for g in groups) for r in rows))
    for v in keys:
        rr=[r for r in rows if tuple(r[g] for g in groups)==v]
        row=dict(zip(groups,v)); row["reps"]=len(rr)
        for k in rr[0]:
            if k in groups or k=="rep": continue
            z=np.array([r[k] for r in rr])
            row[k]=float(z.mean()); row[k+"_sd"]=float(z.std(ddof=1))
        result.append(row)
    return result

def main():
    raw=np.genfromtxt(DATA,delimiter=",",names=True)
    names=list(raw.dtype.names[2:])
    c=np.column_stack([raw[n] for n in names])
    N=len(c)
    rng=np.random.default_rng(SEED)
    orders=[rng.permutation(N) for _ in range(REPS)]
    drop=[i for i,n in enumerate(names) if n not in ("hamzat_wasl","silent")]
    long=raw["ayah_count"]>=10 # explicit sensitivity cutoff
    X=normalise(c,"peak")
    anchors=(X>=1-EPS)
    pair_g=overlap(X,X)
    tri=np.triu_indices(N,1)
    profile_info={"surahs":N,"categories":names,
                  "peak_counts":dict(zip(names,anchors.sum(axis=0).astype(int).tolist())),
                  "unit_overlap_pair_fraction":float((pair_g[tri]>=1-EPS).mean()),
                  "surahs_at_least_10_verses":int(long.sum()),
                  "annotation_counts":dict(zip(names,c.sum(axis=0).astype(int).tolist())),
                  "an_nasr_madd_2":int(c[109,names.index("madd_2")]),
                  "al_kawthar_annotations":int(c[107].sum())}
    # Hand examples: common peak collapse and orthogonal perfect recall.
    aa=np.array([[1.,.2],[1.,.8]])
    assert np.allclose(recall(encode(aa),aa),[[1.,.8],[1.,.8]])
    assert np.allclose(recall(ifam(aa),aa),aa)
    assert np.array_equal(recall(encode(np.eye(2)),np.eye(2)),np.eye(2))
    # 100 random finite-grid configurations: envelope criterion and shared peak.
    rrng=np.random.default_rng(991)
    for _ in range(100):
        a=rrng.integers(0,11,(4,6))/10; a[:,0]=1.
        p=rrng.integers(0,11,(3,6))/10; p[:,0]=1.
        yy=recall(encode(a),a); M=a.max(axis=0)
        assert np.allclose(yy,M)
        assert np.array_equal((formula(p,a,yy)[0]-yy).max(axis=(1,2))<=EPS,(p<=M).all(axis=1))
        assert np.allclose(formula(np.ones((1,6)),a,yy)[0][0],1)
    # Separate arms so every row has the same fields: baselines for all arms.
    rows=[]; null_rng=np.random.default_rng(NULL_SEED); mask_rng=np.random.default_rng(MASK_SEED)
    variants={"original_peak":X,"original_balanced":normalise(c,"balanced"),
              "no_markers_peak":normalise(c[:,drop],"peak"),
              "long_peak":X,"long_no_markers_peak":normalise(c[:,drop],"peak")}
    shares=c/c.sum(axis=1,keepdims=True)
    for rep,order in enumerate(orders):
        # Independently permute each relative-frequency column; preserve its empirical multiset.
        # Row sums need not remain one; peak normalization restores normal fuzzy vectors.
        shuffled=np.column_stack([null_rng.permutation(shares[:,i]) for i in range(c.shape[1])])
        assert np.all(shuffled.max(axis=1)>0)
        assert np.array_equal(np.sort(shuffled,axis=0),np.sort(shares,axis=0))
        v=dict(variants,shuffled_peak=normalise(shuffled,"peak"))
        for name,Z in v.items():
            ids=order[long[order]] if name.startswith("long_") else order
            for K in SIZES:
                a,p=Z[ids[:K]],Z[ids[K:]]
                m=assess(a,p,baselines=True,mask_rng=mask_rng)
                rows.append(dict(variant=name,rep=rep,K=K,N=len(ids),candidates=len(p),**m))
    fixed=fixed_design(X,orders)
    s=summary(rows,["variant","K"]); fs=summary(fixed,["protected","K"])
    write_csv(OUT/"revision_summary.csv",s)
    write_csv(OUT/"fixed_summary.csv",fs)
    # Compressed, deterministic replication records.
    replicate_files=[("revision_"+key+".csv.gz",[r for r in rows if r["variant"]==key])
                     for key in list(variants)+["shuffled_peak"]]
    replicate_files.append(("fixed_replicates.csv.gz",fixed))
    for file,records in replicate_files:
        import io
        buf=io.StringIO(newline="")
        w=csv.DictWriter(buf,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
        (OUT/file).write_bytes(gzip.compress(buf.getvalue().encode("utf8"),mtime=0))
    (OUT/"profile_diagnostics.json").write_text(json.dumps(profile_info,indent=2),encoding="utf8")
    meta={"id":"FAM-INC-002","status":"EXPLORATORY","reps":REPS,"seed":SEED,
          "null_seed":NULL_SEED,"mask_seed":MASK_SEED,"K":SIZES,"short_filter":"ayah_count >= 10",
          "variants":list(variants)+["shuffled_peak"],"data_sha256":hashlib.sha256(DATA.read_bytes()).hexdigest(),
          "python":sys.version,"numpy":np.__version__,"matplotlib":matplotlib.__version__,
          "platform":platform.platform(),"candidate_updates":sum(r["candidates"] for r in rows),
          "fixed_design_evaluations":sum(r["candidates"] for r in fixed),
          "verification":"PASS; envelope witnesses, pairwise compatibility, drift bounds, unit-overlap cases, worst-case candidate, saturation criterion, IFAM perfect recall, nested stability"}
    (OUT/"revision_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    # One figure with a different panel for each diagnostic.
    fig,axs=plt.subplots(2,2,figsize=(7.2,5.5),layout="constrained")
    op=[r for r in s if r["variant"]=="original_peak"]
    for metric,lab,sty in [("fam_mae","Max-min FAM","-o"),("centroid_mae","Mean profile","--s"),
                           ("median_mae","Median profile",":^"),("ifam_mae","Gödel IFAM","-.")]:
        axs[0,0].plot(SIZES,[r[metric] for r in op],sty,label=lab,ms=3)
    axs[0,0].set_title("(a) Clean recall error"); axs[0,0].legend(fontsize=7,frameon=False)
    for metric,lab in [("fam_nearest_credit","FAM"),("chance","Uniform chance"),("ifam_nearest_credit","IFAM")]:
        axs[0,1].plot(SIZES,[100*r[metric] for r in op],"-o",label=lab,ms=3)
    axs[0,1].set_title("(b) Nearest-profile recognition"); axs[0,1].legend(fontsize=7,frameon=False)
    for key,lab in [("fixed_one","Fixed protected input"),("growing","Growing protected set")]:
        v=[r for r in fs if r["protected"]==key]
        axs[1,0].plot(SIZES,[100*r["exact"] for r in v],"-o",label=lab,ms=3)
    axs[1,0].set_title("(c) Same 34 candidates"); axs[1,0].legend(fontsize=7,frameon=False)
    for key,lab in [("original_peak","Original"),("shuffled_peak","Shuffled"),("no_markers_peak","No markers"),
                    ("long_no_markers_peak","Long, no markers")]:
        v=[r for r in s if r["variant"]==key]
        axs[1,1].plot(SIZES,[100*r["exact"] for r in v],"-o",label=lab,ms=3)
    axs[1,1].set_title("(d) Exact stability sensitivity"); axs[1,1].legend(fontsize=7,frameon=False)
    for ax,ylab in zip(axs.ravel(),["MAE","Recognition (%)","Stable updates (%)","Stable updates (%)"]):
        ax.set_xscale("log"); ax.set_xticks(SIZES,labels=list(map(str,SIZES))); ax.set_xlabel("Memory size")
        ax.set_ylabel(ylab); ax.grid(alpha=.2); ax.spines[["right","top"]].set_visible(False)
    fig.savefig(OUT/"revision_diagnostics.pdf"); plt.close(fig)
    print(json.dumps(meta,indent=2))
    print(json.dumps(profile_info,indent=2))
    for r in s:
        if r["K"] in (3,80):
            print(r["variant"],int(r["K"]),*[f"{m}={r[m]:.5f}" for m in
                ["exact","fam_mae","centroid_mae","fam_nearest_credit","fam_unique_nearest","ifam_mae",
                 "masked_fam_mae","masked_ifam_mae","envelope_recall_rate","envelope_rule_agreement",
                 "envelope_gap","median_mae"]])
    for r in fs:
        print(r["protected"],int(r["K"]),round(r["exact"],5),round(r["mae"],5))

if __name__=="__main__":
    main()
