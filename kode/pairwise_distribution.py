"""FAM-INC-007: descriptive distribution of original-pair overlap and violations."""
import csv, hashlib, json, platform
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiment_fam import normalise, encode, recall

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "tajweed-counts.csv"
OUT = ROOT / "results"
EPS = 1e-12

def main():
    a = np.genfromtxt(DATA, delimiter=",", names=True)
    c = np.column_stack([a[n] for n in a.dtype.names[2:]])
    ids = a["surah"].astype(int)
    assert (len(c), c.shape[1], int(a["ayah_count"].sum()), int(c.sum())) == (114, 18, 6236, 60057)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), layout="constrained", sharey=True)
    rows = []
    for scheme, color in (("peak", "#14689E"), ("balanced", "#C55A11")):
        X = normalise(c, scheme)
        assert np.allclose(X, normalise(c / a["ayah_count"][:,None], scheme), atol=EPS, rtol=0)
        overlaps, gaps, pairs = [], [], []
        for r in range(len(X)):
            for s in range(r+1, len(X)):
                x,z = X[r],X[s]
                g = float(np.max(np.minimum(x,z)))
                unequal = np.abs(x-z) > EPS
                gap = float(max(0., np.max((g-np.minimum(x,z))[unequal], initial=0.)))
                direct = recall(encode(X[[r,s]]), X[[r,s]])
                assert bool(np.allclose(direct, X[[r,s]], atol=EPS, rtol=0)) == (gap <= EPS)
                overlaps.append(g); gaps.append(gap); pairs.append((ids[r],ids[s]))
        i = int(np.argmin(gaps))
        row = dict(scheme=scheme, pairs=len(pairs), compatible=sum(g<=EPS for g in gaps), overlap_one=sum(abs(g-1)<=EPS for g in overlaps),
                   min_gap=gaps[i], closest_surah_1=pairs[i][0], closest_surah_2=pairs[i][1], closest_overlap=overlaps[i])
        for name, values in (("overlap", overlaps), ("gap",gaps)):
            for q in (0,25,50,75,100):
                row[f"{name}_p{q}"] = float(np.percentile(values,q))
        rows.append(row)
        for ax, values in zip(axes,(overlaps,gaps)):
            ax.hist(values, bins=np.linspace(0,1,21), weights=np.ones(len(values))*100/len(values),
                    histtype="step", linewidth=1.5, label=scheme.capitalize(), color=color)
    for ax,label in zip(axes,("Max-min overlap", "Compatibility violation margin")):
        ax.set_xlabel(label); ax.set_xlim(0,1); ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Pairs (%)")
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "pairwise_distribution.pdf")
    plt.close(fig)
    with (OUT / "pairwise_distribution_summary.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    meta=dict(id="FAM-INC-007",status="EXPLORATORY",data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
              python=platform.python_version(),numpy=np.__version__,matplotlib=matplotlib.__version__,
              verification="PASS: direct two-pattern recall agrees with inequality for every pair; per-verse scaling invariance tested")
    (OUT / "pairwise_distribution_metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")
    print(rows)
if __name__ == "__main__":
    main()
