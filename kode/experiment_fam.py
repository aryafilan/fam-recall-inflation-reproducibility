"""Incremental stability of correlation-min/max-min autoassociative memories.

Every candidate is tested independently against the same initial memory.
Run from repository root: python kode/experiment_fam.py
"""
from pathlib import Path
import argparse, csv, hashlib, json, platform, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261225
SIZES = [1, 3, 5, 10, 20, 40, 80]
EPS = 1e-12
TOLS = [0, .01, .05, .10]

def encode(x):
    return np.minimum(x[:,:,None], x[:,None,:]).max(axis=0)

def recall(W, x):
    return np.minimum(W[None,:,:], x[:,None,:]).max(axis=-1)

def normalise(c, scheme):
    if scheme == "peak":
        z = c.astype(float)
    elif scheme == "balanced":
        z = c / c.sum(axis=1, keepdims=True)
        z = z / z.max(axis=0, keepdims=True)
    else:
        raise ValueError(scheme)
    return z / z.max(axis=1, keepdims=True)

def overlap(p, x):
    return np.minimum(p[:,None,:], x[None,:,:]).max(axis=-1)

def formula(p, x, y):
    g = overlap(p,x)
    update = np.minimum(p[:,None,:], g[:,:,None])
    return np.maximum(y[None,:,:], update), g

def tests():
    x = np.array([[1., .2]])
    p = np.array([[0.,1.]])
    y = recall(encode(x),x)
    out,g = formula(p,x,y)
    assert np.allclose(out, [[[1.,.2]]]) # contribution is capped at overlap .2
    x = np.array([[1.,0.]])
    y = recall(encode(x),x)
    assert np.array_equal(formula(p,x,y)[0][0],y) # orthogonal update
    x = np.array([[1.,.2],[.1,1.]])
    W = encode(x)
    y = recall(W,x)
    assert np.all(y>=x-EPS)
    assert np.allclose(formula(x[:1],x,y)[0][0],y) # already stored
    # A genuinely new association can change W without changing old recall.
    x = np.array([[1.,0.,0.]])
    p = np.array([[0.,1.,1.]])
    W = encode(x)
    assert np.any(encode(np.vstack([x,p]))>W)
    assert np.array_equal(recall(W,x),recall(encode(np.vstack([x,p])),x))
    rng = np.random.default_rng(331)
    for _ in range(100):
        x = rng.integers(0,11,size=(4,6))/10
        p = rng.integers(0,11,size=(3,6))/10
        W = encode(x); y = recall(W,x)
        out,g = formula(p,x,y)
        for i in range(len(p)):
            Wp = encode(np.vstack([x,p[i]]))
            assert np.allclose(out[i],recall(Wp,x))
        for eps in TOLS:
            q = np.min(np.where(p[:,None,:]>y[None,:,:]+eps+EPS,
                                np.minimum(1.,y[None,:,:]+eps),1.),axis=-1)
            assert np.array_equal((out-y[None,:,:]).max(-1)<=eps+EPS,g<=q+EPS)

def run(X, orders, scheme, examples):
    N,D=X.shape
    rows=[]
    for K in SIZES:
        for rep, order in enumerate(orders):
            ix=order[:K]; jx=order[K:]
            a,p=X[ix],X[jx]
            W=encode(a); y=recall(W,a)
            out,g=formula(p,a,y)
            drift=out-y[None,:,:]
            assert np.all(drift>=-EPS)
            assert np.all(y>=a-EPS)
            assert np.allclose((out-a[None,:,:]).mean(axis=(1,2)),
                               (y-a).mean()+drift.mean(axis=(1,2)))
            sup=drift.max(axis=(1,2))
            frac=(drift.max(axis=-1)>EPS).mean(axis=-1)
            wchanges=(np.minimum(p[:,:,None],p[:,None,:])>W[None,:,:]+EPS).sum(axis=(1,2))
            before_new=recall(W,p)
            after_new=np.maximum(before_new,p)
            new_error=(after_new-p).mean(axis=1)
            # Comparator: reconstruct full W' and perform ordinary recall.
            check=rep%len(jx)
            Wp=encode(np.vstack([a,p[check]]))
            assert np.allclose(out[check],recall(Wp,a))
            assert np.allclose(after_new[check],recall(Wp,p[check:check+1])[0])
            q=np.min(np.where(p[:,None,:]>y[None,:,:]+EPS,y[None,:,:],1.),axis=-1)
            assert np.array_equal(drift.max(axis=-1)<=EPS,g<=q+EPS)
            for tol in TOLS:
                qt=np.min(np.where(p[:,None,:]>y[None,:,:]+tol+EPS,
                                    np.minimum(1.,y[None,:,:]+tol),1.),axis=-1)
                assert np.array_equal(sup<=tol+EPS,(g<=qt+EPS).all(axis=1))
            # retain illustrative genuine observations, not hand-picked estimates
            for label, mask in [("stable_changed_matrix",(sup<=EPS)&(wchanges>0)),
                                ("stable_inaccurate",(sup<=EPS)&((y-a).mean()>.1)),
                                ("unstable",sup>.20)]:
                key=f"{scheme}_{label}"
                if key not in examples and np.any(mask):
                    j=int(np.flatnonzero(mask)[0])
                    examples[key]={"K":K,"rep":rep,"old_surahs":(ix+1).tolist(),
                                   "candidate_surah":int(jx[j]+1),"matrix_entries_increased":int(wchanges[j]),
                                   "old_baseline_mae":float((y-a).mean()),
                                   "max_drift":float(sup[j]),"mean_drift":float(drift[j].mean()),
                                   "new_mae":float(new_error[j])}
            rows.append(dict(scheme=scheme,K=K,rep=rep,candidates=len(jx),
                baseline_mae=float((y-a).mean()),
                mean_drift=float(drift.mean()),
                mean_max_drift=float(sup.mean()),
                old_pattern_changed_rate=float(frac.mean()),
                matrix_entries_changed=float(wchanges.mean()),
                stable_changed_matrix_rate=float(((sup<=EPS)&(wchanges>0)).mean()),
                new_mae=float(new_error.mean()),
                **{f"stable_{t:.2f}":float((sup<=t+EPS).mean()) for t in TOLS}))
    return rows

def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",type=Path,default=Path("data/tajweed-counts.csv"))
    p.add_argument("--out",type=Path,default=Path("results")); p.add_argument("--reps",type=int,default=100)
    args=p.parse_args(); tests()
    raw=np.genfromtxt(args.data,delimiter=",",names=True)
    names=raw.dtype.names; counts=np.column_stack([raw[n] for n in names[2:]])
    assert len(raw)==114 and np.array_equal(raw["surah"],np.arange(1,115)) and raw["ayah_count"].sum()==6236
    assert counts.shape==(114,18) and np.all(counts.sum(axis=1)>0) and np.all(counts.max(axis=0)>0)
    rng=np.random.default_rng(SEED); orders=[rng.permutation(len(raw)) for _ in range(args.reps)]
    args.out.mkdir(parents=True,exist_ok=True); examples={}; allrows=[]
    for scheme in ["peak","balanced"]:
        X=normalise(counts,scheme)
        assert np.allclose(X.max(axis=1),1)
        allrows.extend(run(X,orders,scheme,examples))
    write_csv(args.out/"replicates.csv",allrows)
    summ=[]
    for scheme in ["peak","balanced"]:
        for K in SIZES:
            rows=[r for r in allrows if r["scheme"]==scheme and r["K"]==K]
            s=dict(scheme=scheme,K=K,reps=len(rows),candidate_updates=sum(r["candidates"] for r in rows))
            for key in rows[0]:
                if key in ["scheme","K","rep","candidates"]: continue
                vals=np.array([r[key] for r in rows])
                s[key]=float(vals.mean())
                if key in ["stable_0.00","baseline_mae","mean_drift"]:
                    s[key+"_sd"]=float(vals.std(ddof=1)) if len(vals)>1 else 0.
            summ.append(s)
    write_csv(args.out/"summary.csv",summ)
    (args.out/"examples.json").write_text(json.dumps(examples,indent=2),encoding="utf8")
    meta={"seed":SEED,"repetitions":args.reps,"sizes":SIZES,"tolerances":TOLS,"eps":EPS,
          "input_sha256":hashlib.sha256(args.data.read_bytes()).hexdigest(),"python":sys.version,
          "numpy":np.__version__,"matplotlib":matplotlib.__version__,"platform":platform.platform(),
          "annotations":int(counts.sum()),"records":int(raw["ayah_count"].sum()),
          "candidate_updates":sum(x["candidate_updates"] for x in summ),
          "direct_recomputations":len(allrows),"verification":"PASS"}
    (args.out/"metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    fig,axs=plt.subplots(1,2,figsize=(7.0,2.65),layout="constrained")
    colors={"peak":"#14689E","balanced":"#C55A11"}
    for sch in colors:
        ss=[r for r in summ if r["scheme"]==sch]
        k=[r["K"] for r in ss]; lab="Peak-normalized" if sch=="peak" else "Rule-balanced"
        axs[0].plot(k,[100*r["stable_0.00"] for r in ss],"-o",label=lab,color=colors[sch],ms=3)
        axs[0].plot(k,[100*r["stable_0.05"] for r in ss],"--s",color=colors[sch],ms=3,alpha=.8)
        axs[1].plot(k,[r["baseline_mae"] for r in ss],"-o",label=lab,color=colors[sch],ms=3)
        axs[1].plot(k,[r["mean_drift"] for r in ss],"--s",color=colors[sch],ms=3,alpha=.8)
    for ax in axs:
        ax.set_xscale("log"); ax.set_xticks(SIZES,labels=[str(k) for k in SIZES]); ax.set_xlabel("Initial memory size")
        ax.grid(alpha=.22); ax.spines[["top","right"]].set_visible(False)
    axs[0].set_ylabel("Accepted updates (%)"); axs[0].set_ylim(-2,102); axs[0].set_title("(a) Solid: exact; dashed: tolerance 0.05",fontsize=8)
    axs[1].set_ylabel("Mean absolute deviation"); axs[1].set_title("(b) Solid: baseline MAE; dashed: drift",fontsize=8)
    axs[0].legend(fontsize=7,loc="lower right",frameon=False)
    fig.savefig(args.out/"stability.pdf"); plt.close(fig)
    print(json.dumps(meta,indent=2))
    for s in summ:
        print(s["scheme"],s["K"],"stable",round(s["stable_0.00"],4),
              "tol05",round(s["stable_0.05"],4),"baseline",round(s["baseline_mae"],4),
              "drift",round(s["mean_drift"],4),"new",round(s["new_mae"],4))

if __name__=="__main__": main()
