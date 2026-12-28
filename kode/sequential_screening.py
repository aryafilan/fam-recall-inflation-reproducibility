"""FAM-INC-006: sequential screening and the source of accepted-candidate error.

Run from article root: python kode/sequential_screening.py
Uses the data, permutations, and update formula of FAM-INC-001. Earlier results are not
overwritten. The analysis is descriptive.
"""
from pathlib import Path
import csv, hashlib, json, platform
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiment_fam import SEED, SIZES, EPS, encode, recall, formula, normalise, write_csv

DATA = Path("data/tajweed-counts.csv")
OUT = Path("results")
REPS = 100
TOLS = [0., .01, .05, .10]


def sequential(X, order, tol):
    """Offer every remaining profile once; keep it only if each stored recall moves <= tol.

    The tolerance is applied per step to the current recall, not to the original pattern.
    """
    stored = [order[0]]
    y = X[order[:1]].copy()          # cached recalls of the stored inputs
    W = encode(X[order[:1]])
    for j in order[1:]:
        c = X[j]
        g = np.minimum(X[stored], c).max(axis=1)
        z = np.maximum(y, np.minimum(c[None, :], g[:, None]))
        if (z - y).max() <= tol + EPS:
            W = np.maximum(W, np.minimum.outer(c, c))
            stored.append(j)
            y = np.vstack([z, recall(W, c[None, :])])
    a = X[stored]
    # The cache must equal a full recomputation from the stored profiles.
    assert np.allclose(W, encode(a), atol=EPS, rtol=0)
    assert np.allclose(y, recall(encode(a), a), atol=EPS, rtol=0)
    err = y - a
    assert np.all(err >= -EPS)
    exact = err.max(axis=1) <= EPS
    if tol == 0:
        assert exact[0]              # the first profile stays exact
        assert exact.sum() == 1      # no compatible pair exists in this corpus
    return dict(stored=len(stored), accepted=len(stored) - 1, exact=int(exact.sum()),
                first_mae=float(err[0].mean()),
                sum_mae_accepted=float(err[1:].mean(axis=1).sum()))


def mechanism(X, orders, scheme):
    """Split post-insertion error into mean recall minus mean profile value."""
    rows = []
    for K in SIZES:
        pool = {True: [], False: []}
        for o in orders:
            a, p = X[o[:K]], X[o[K:]]
            W = encode(a)
            y = recall(W, a)
            out, _ = formula(p, a, y)
            stable = (out - y[None]).max(axis=(1, 2)) <= EPS
            new = np.maximum(recall(W, p), p)
            for s in (True, False):
                pool[s].append(np.column_stack([p[stable == s].mean(axis=1),
                                                new[stable == s].mean(axis=1)]))
        r = dict(scheme=scheme, K=K)
        for s, name in ((True, "accepted"), (False, "rejected")):
            v = np.vstack(pool[s])
            r["n_" + name] = len(v)
            r["profile_mean_" + name], r["recall_mean_" + name] = map(float, v.mean(axis=0))
            r["mae_" + name] = r["recall_mean_" + name] - r["profile_mean_" + name]
        rows.append(r)
    return rows


def figure():
    """Single-column version of the fixed-input worst-case drift figure (FAM-INC-003 data)."""
    data = list(csv.DictReader((OUT / "round2_fixed_headroom.csv").open()))
    fig, ax = plt.subplots(figsize=(3.46, 2.75), layout="constrained")
    for scheme, color, label in (("peak", "#14689E", "Peak"), ("balanced", "#C55A11", "Balanced")):
        d = sorted((r for r in data if r["scheme"] == scheme), key=lambda r: int(r["K"]))
        ax.plot(SIZES, [float(r["worst_finite"]) for r in d], "-o", color=color, ms=3.5, lw=1.3,
                label=label + ", 34 candidates")
        ax.plot(SIZES, [float(r["worst_corpus_envelope"]) for r in d], "--s", color=color, ms=3.5,
                lw=1.3, label=label + ", corpus bound")
    ax.set_xscale("log")
    ax.set_xticks(SIZES, labels=[str(k) for k in SIZES])
    ax.minorticks_off()
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Memory size $K$", fontsize=8)
    ax.set_ylabel("Mean worst-case drift", fontsize=8)
    ax.tick_params(labelsize=7.5)
    ax.grid(alpha=.2)
    ax.spines[["right", "top"]].set_visible(False)
    fig.legend(loc="outside lower center", ncol=2, frameon=False, fontsize=7)
    fig.savefig(OUT / "headroom_single_column.pdf")
    plt.close(fig)


def main():
    raw = np.genfromtxt(DATA, delimiter=",", names=True)
    counts = np.column_stack([raw[n] for n in raw.dtype.names[2:]])
    rng = np.random.default_rng(SEED)
    orders = [rng.permutation(len(counts)) for _ in range(REPS)]
    rows, mech = [], []
    for scheme in ("peak", "balanced"):
        X = normalise(counts, scheme)
        # The identity matrix recalls every profile exactly under max-min composition.
        assert np.array_equal(recall(np.eye(X.shape[1]), X), X)
        for tol in TOLS:
            for rep, o in enumerate(orders):
                rows.append(dict(scheme=scheme, tolerance=tol, rep=rep, **sequential(X, o, tol)))
        mech += mechanism(X, orders, scheme)
    # The decomposition must reproduce the conditional errors of FAM-INC-005.
    prior = list(csv.DictReader((OUT / "accepted_candidate_summary.csv").open()))
    for r in mech:
        q = next(q for q in prior if q["scheme"] == r["scheme"] and int(q["K"]) == r["K"])
        for name in ("accepted", "rejected"):
            assert r["n_" + name] == int(q[name])
            assert abs(r["mae_" + name] - float(q["mae_" + name])) <= 1e-10
    summary = []
    for scheme in ("peak", "balanced"):
        for tol in TOLS:
            rr = [r for r in rows if r["scheme"] == scheme and r["tolerance"] == tol]
            acc = np.array([r["accepted"] for r in rr])
            summary.append(dict(
                scheme=scheme, tolerance=tol, reps=len(rr), offered_per_run=len(counts) - 1,
                accepted_mean=float(acc.mean()), accepted_sd=float(acc.std(ddof=1)),
                accepted_median=float(np.median(acc)), accepted_max=int(acc.max()),
                runs_accepting_none=int((acc == 0).sum()),
                exact_profiles_max=max(r["exact"] for r in rr),
                first_mae=float(np.mean([r["first_mae"] for r in rr])),
                accepted_total=int(acc.sum()),
                mae_accepted_pooled=sum(r["sum_mae_accepted"] for r in rr) / acc.sum()))
    write_csv(OUT / "sequential_screening_replicates.csv", rows)
    write_csv(OUT / "sequential_screening_summary.csv", summary)
    write_csv(OUT / "accepted_candidate_mechanism.csv", mech)
    meta = dict(id="FAM-INC-006", status="EXPLORATORY", seed=SEED, reps=REPS, eps=EPS, tolerances=TOLS,
                data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(), numpy=np.__version__,
                matplotlib=matplotlib.__version__, python=platform.python_version(),
                verification="PASS: cache equals full recomputation, first profile exact at zero tolerance, "
                             "one exact profile per zero-tolerance run, FAM-INC-005 errors reproduced, "
                             "identity matrix recalls all profiles")
    (OUT / "sequential_screening_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    figure()
    for r in summary + mech:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    main()
