"""FAM-INC-008: analyses requested in the journal review round.

Run from article root after FAM-INC-002, 005 and 006: python kode/reviewer_checks.py
Same data and permutations as before; earlier results are not overwritten. Descriptive.
  1. why pairs fail Corollary 1 (mismatched zero patterns versus other violations);
  2. original versus recalled profile of single surahs in the memory of all 114 profiles;
  3. spread for conditional errors and sequential screening;
  4. diagnostic figure including recall error of the shuffled control.
"""
from pathlib import Path
import csv, gzip, hashlib, io, json, platform
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiment_fam import SEED, SIZES, EPS, encode, recall, formula, normalise, write_csv
from sequential_screening import sequential

DATA, OUT, REPS = Path("data/tajweed-counts.csv"), Path("results"), 100
TOLS = [0., .01, .05, .10]
EXAMPLE = 1   # Al-Fatihah, fixed in advance as the most widely known surah


def pairs(X, names, scheme):
    n = len(X)
    support = X > 0
    rows = []
    for r in range(n):
        for s in range(r + 1, n):
            m = np.minimum(X[r], X[s]); g = m.max()
            diff = np.abs(X[r] - X[s]) > EPS
            j = int(np.argmax(np.where(diff, g - m, -1)))
            rows.append((r + 1, s + 1, g, g - m[j], names[j], bool((support[r] != support[s]).any())))
    assert min(q[2] for q in rows) > 0 and min(q[3] for q in rows) > EPS
    mism = [q for q in rows if q[5]]
    same = [q for q in rows if not q[5]]
    best = min(rows, key=lambda q: q[3])
    return dict(scheme=scheme, pairs=len(rows), min_overlap=float(min(q[2] for q in rows)),
                profiles_with_zero=int((~support).any(axis=1).sum()),
                fail_by_zero_mismatch=len(mism), same_zero_pattern=len(same),
                same_zero_pattern_min_margin=float(min(q[3] for q in same)) if same else None,
                same_zero_pattern_pairs=[[q[0], q[1], float(q[3])] for q in same][:40],
                closest=[best[0], best[1], float(best[2]), float(best[3]), best[4]])


def pair_example(X, C, names, r, s):
    a = X[[r - 1, s - 1]]; y = recall(encode(a), a)
    return dict(surahs=[r, s], categories=list(names), counts=C[[r-1, s-1]].astype(int).tolist(),
                original=a.tolist(), recalled=y.tolist(), overlap=float(np.minimum(a[0], a[1]).max()))


def full_memory(X, C, names, scheme):
    Y = recall(encode(X), X)
    absent = X <= 0
    order = lambda v: [names[i] for i in np.argsort(-v, kind="stable")[:5]]
    dist = np.abs(Y[:, None] - X[None]).mean(-1)
    near = dist <= dist.min(1, keepdims=True) + EPS
    e = EXAMPLE - 1
    err = (Y - X).mean(1)
    info = dict(scheme=scheme, mae=float(err.mean()), mae_sd_over_surahs=float(err.std(ddof=1)),
                absent_entries=int(absent.sum()), absent_recalled_positive=int((Y[absent] > EPS).sum()),
                absent_recalled_min=float(Y[absent].min()), absent_recalled_mean=float(Y[absent].mean()),
                absent_recalled_at_least_half=int((Y[absent] >= .5).sum()),
                distinct_recalled_vectors=len(np.unique(np.round(Y, 12), axis=0)),
                nearest_correct_credit=float((np.diag(near) / near.sum(1)).sum()),
                example=EXAMPLE, example_mae=float(err[e]), example_rank_of_error=int((err > err[e]).sum() + 1),
                example_nearest=(np.flatnonzero(near[e]) + 1).tolist(),
                top5_original=order(X[e]), top5_recalled=order(Y[e]))
    rows = [dict(scheme=scheme, surah=EXAMPLE, category=nm, count=int(C[e, i]),
                 original=float(X[e, i]), recalled=float(Y[e, i]), excess=float(Y[e, i] - X[e, i]))
            for i, nm in enumerate(names)]
    return info, rows


def spread(X, orders, scheme):
    cond, seq = [], []
    for K in SIZES:
        pool = {True: [], False: []}
        for o in orders:
            a, p = X[o[:K]], X[o[K:]]
            W = encode(a); y = recall(W, a)
            st = (formula(p, a, y)[0] - y[None]).max(axis=(1, 2)) <= EPS
            e = (np.maximum(recall(W, p), p) - p).mean(1)
            for b in pool:
                pool[b].append(e[st == b])
        r = dict(scheme=scheme, K=K)
        for b, nm in ((True, "accepted"), (False, "rejected")):
            v = np.concatenate(pool[b])
            r.update({"n_" + nm: len(v), "mae_" + nm: float(v.mean()), "sd_" + nm: float(v.std(ddof=1))})
        cond.append(r)
    for tol in TOLS:
        first, later, acc = [], [], []
        for o in orders:
            ref = sequential(X, o, tol)
            stored = [o[0]]; y = X[o[:1]].copy()
            for j in o[1:]:
                g = np.minimum(X[stored], X[j]).max(1)
                z = np.maximum(y, np.minimum(X[j][None], g[:, None]))
                if (z - y).max() <= tol + EPS:
                    stored.append(j); y = np.vstack([z, recall(encode(X[stored]), X[[j]])])
            e = (y - X[stored]).mean(1)
            assert len(stored) == ref["stored"] and abs(e[1:].sum() - ref["sum_mae_accepted"]) < 1e-10
            first.append(e[0]); later.extend(e[1:]); acc.append(len(stored) - 1)
        seq.append(dict(scheme=scheme, tolerance=tol, accepted_mean=float(np.mean(acc)),
                        accepted_sd=float(np.std(acc, ddof=1)), none=int(np.sum(np.array(acc) == 0)),
                        first_mae=float(np.mean(first)), first_sd=float(np.std(first, ddof=1)),
                        later_mae=float(np.mean(later)), later_sd=float(np.std(later, ddof=1))))
    return cond, seq


def figure():
    s = list(csv.DictReader((OUT / "revision_summary.csv").open()))
    f = list(csv.DictReader((OUT / "fixed_summary.csv").open()))
    get = lambda rows, col, val, key: [float(next(r for r in rows if r[col] == val and int(r["K"]) == k)[key]) for k in SIZES]
    B, O, G, P = "#14689E", "#C55A11", "#4B8B3B", "#7A4FA3"
    fig, ax = plt.subplots(3, 2, figsize=(7.2, 7.4), layout="constrained")
    for key, lab, sty, c in (("fam_mae", "Max-min FAM", "-o", B), ("centroid_mae", "Mean profile", "--s", O),
                             ("median_mae", "Median profile", ":^", G), ("ifam_mae", "Gödel IFAM, identity", "-.", P)):
        ax[0, 0].plot(SIZES, get(s, "variant", "original_peak", key), sty, color=c, ms=3.5, label=lab)
    for key, lab, sty, c in (("fam_nearest_credit", "Max-min FAM", "-o", B), ("chance", "Uniform chance", "--s", O),
                             ("ifam_nearest_credit", "Gödel IFAM, identity", "-.", P)):
        ax[0, 1].plot(SIZES, [100 * v for v in get(s, "variant", "original_peak", key)], sty, color=c, ms=3.5, label=lab)
    for key, lab, sty, c in (("fixed_one", "One protected input", "-o", B), ("growing", "Growing protected set", "--s", O)):
        ax[1, 0].plot(SIZES, [100 * v for v in get(f, "protected", key, "exact")], sty, color=c, ms=3.5, label=lab)
    for key, lab, sty, c in (("original_peak", "Original", "-o", B), ("no_markers_peak", "No markers", ":^", G),
                             ("long_no_markers_peak", "Both restrictions", "-.d", P)):
        ax[1, 1].plot(SIZES, [100 * v for v in get(s, "variant", key, "exact")], sty, color=c, ms=3.5, label=lab)
    for a, key, m in ((ax[2, 0], "exact", 100), (ax[2, 1], "fam_mae", 1)):
        for j, (var, lab, sty, c) in enumerate((("original_peak", "Original", "-o", B), ("shuffled_peak", "Shuffled", "--s", O))):
            a.errorbar([k * (1.04 if j else .96) for k in SIZES], [m * v for v in get(s, "variant", var, key)],
                       yerr=[m * v for v in get(s, "variant", var, key + "_sd")], fmt=sty, color=c, ms=3.5,
                       capsize=2, elinewidth=.8, label=lab)
    T = ["(a) Clean recall error", "(b) Nearest-profile recognition", "(c) Same 34 candidates",
         "(d) Exact stability after exclusions", "(e) Exact stability: original and shuffled",
         "(f) Recall error: original and shuffled"]
    Y = ["MAE", "Recognition (%)", "Stable updates (%)", "Stable updates (%)", "Stable updates (%)", "MAE"]
    for a, t, yl in zip(ax.ravel(), T, Y):
        a.set_title(t, fontsize=9); a.set_ylabel(yl, fontsize=8.5); a.set_xlabel("Memory size $K$", fontsize=8.5)
        a.set_xscale("log"); a.set_xticks(SIZES, labels=list(map(str, SIZES))); a.minorticks_off()
        a.tick_params(labelsize=8); a.grid(alpha=.2); a.spines[["top", "right"]].set_visible(False)
        a.legend(fontsize=7.5, frameon=False)
    fig.savefig(OUT / "reviewer_diagnostics.pdf"); plt.close(fig)


def shuffled_trend():
    rows = list(csv.DictReader(io.StringIO(gzip.decompress((OUT / "revision_shuffled_peak.csv.gz").read_bytes()).decode())))
    both = strict = 0
    for rep in range(REPS):
        q = sorted((r for r in rows if int(r["rep"]) == rep), key=lambda r: int(r["K"]))
        e, m = [np.array([float(r[k]) for r in q]) for k in ("exact", "fam_mae")]
        both += bool(e[-1] > e[0] and m[-1] > m[0]); strict += bool((np.diff(m) > 0).all())
    return dict(shuffles=REPS, stability_and_error_higher_at_80_than_1=both, error_increases_at_every_step=strict)


def main():
    raw = np.genfromtxt(DATA, delimiter=",", names=True)
    names = raw.dtype.names[2:]
    C = np.column_stack([raw[n] for n in names])
    rng = np.random.default_rng(SEED)
    orders = [rng.permutation(len(C)) for _ in range(REPS)]
    info, rows, cond, seq = {}, [], [], []
    for scheme in ("peak", "balanced"):
        X = normalise(C, scheme)
        pi = pairs(X, names, scheme); fi, fr = full_memory(X, C, names, scheme)
        info[scheme] = dict(pairs=pi, closest_pair=pair_example(X, C, names, *pi["closest"][:2]), full_memory=fi)
        if scheme == "peak":
            info[scheme]["well_known_pair"] = pair_example(X, C, names, 1, 112)
        rows += fr; a, b = spread(X, orders, scheme); cond += a; seq += b
    for new, old, keys in ((cond, "accepted_candidate_summary.csv", ("mae_accepted", "mae_rejected")),):
        prior = list(csv.DictReader((OUT / old).open()))
        for r in new:
            q = next(q for q in prior if q["scheme"] == r["scheme"] and int(q["K"]) == r["K"])
            assert all(abs(r[k] - float(q[k])) < 1e-10 for k in keys)
    prior = list(csv.DictReader((OUT / "sequential_screening_summary.csv").open()))
    for r in seq:
        q = next(q for q in prior if q["scheme"] == r["scheme"] and float(q["tolerance"]) == r["tolerance"])
        assert abs(r["accepted_mean"] - float(q["accepted_mean"])) < 1e-10 and abs(r["later_mae"] - float(q["mae_accepted_pooled"])) < 1e-10
    info["shuffled_trend"] = shuffled_trend()
    write_csv(OUT / "reviewer_example_profile.csv", rows)
    write_csv(OUT / "reviewer_conditional_spread.csv", cond)
    write_csv(OUT / "reviewer_sequential_spread.csv", seq)
    info["metadata"] = dict(id="FAM-INC-008", status="EXPLORATORY", seed=SEED, reps=REPS,
        data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(), python=platform.python_version(),
        numpy=np.__version__, matplotlib=matplotlib.__version__,
        verification="PASS: FAM-INC-005 and FAM-INC-006 means reproduced; every pair incompatible")
    (OUT / "reviewer_checks.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    figure()
    print(json.dumps(info, indent=1)); [print(r) for r in rows + cond + seq]


if __name__ == "__main__":
    main()
