"""The replication sets: does a set for a record's block loadings contain the loading an independent cohort's
refit of the same model gives that record?

A cohort is a disjoint draw of n single-record patients; each cohort fits its own model (family, K, L). The reporting
cohort i gives record x its loadings s_i(x). The target is the loading of the same record under the model of another
cohort j, brought into cohort i's frame by an alignment gamma_{j->i}, and, for a repeat pair (x, x'), the loading of
the next visit x' under model j. Distances are in cohort i's units (each block divided by the rms of its training
scores). Records: EV (evaluation), AN (anchor records shared by every cohort), CA (calibration records outside every
cohort, no labels used), all single-record patients outside every cohort, and the repeat pairs.

Alignments gamma_{j->i}:
  index      none
  template   blocks matched on the model templates (ll1: weight cosine with sign; core: subspace similarity, then the
             Procrustes rotation of the bases)
  anchor     blocks matched and rotated on the loadings of the AN records (ll1: absolute correlation, sign; core: per
             block pair an alternating orthogonal Procrustes of the cores, Q^T G P, from the template rotation and its
             reflection, the block assignment by the least residual)

Several sites (each with its own model): the set for record x is a ball around s_i(x) with radius the
quantile at level (1-ALPHA)(1+1/N_CAL)(1+1/N_CA) (level()) of the pooled residuals d(gamma_{j->i} s_j(c), s_i(c))
over the N_CAL calibration cohorts j and the N_CA CA records c; it is tested on the other cohorts. Each reporting
cohort i draws its own N_CAL calibration cohorts and its test cohorts by a permutation of the other cohorts on its own
random stream, seed [2, i], so the reporting cohorts are separate calibration draws and every other quantity stays as
in the shared draw. The environment variable CTF_COHORT_DRAW=shared instead gives every reporting cohort the first
N_CAL of the other cohorts in index order (the shared draw), and the result file name then ends in _shared.
"scaled" divides every residual by the record's refit spread sigma_i(x), the median over B bootstrap refits of cohort
i of its distance to s_i(x), a function of cohort i alone.

One cohort: the set is built from cohort i alone and tested on the other cohorts' loadings.
  bootstrap   per record, the 1-ALPHA quantile of the distance of B aligned bootstrap refits to s_i(x)
  bootstrap500 the same with B_BASE bootstrap refits (the first B and B_BASE - B more, each on its own random stream so
              that no other set changes) and the ceil((1-ALPHA)(B_BASE+1))-th smallest distance, the finite-B order
              statistic
  halves      the pooled quantile of d(gamma s_A(c), gamma s_B(c)) over H random half/half splits (A, B) of the cohort,
              both mapped into cohort i's frame
  halves_rate the halves quantile times q_half / q_quarter, the ratio of the halves quantile to the same quantile
              from quarter-size splits, which extrapolates the discrepancy from size n/2 to size n
Each of these also in the scaled form.

Reported per procedure and alignment: coverage of the other cohorts' loadings (same record) and, where computed,
of the next visit, the radius over the rms score norm of the EV records, the per-block coverage and radius, and the
share of EV records whose block set excludes zero (the loading is separated from zero), mean over blocks; each as
the mean and sd over the reporting cohorts, and each reporting cohort's own value in per_cohort.

With CTF_RECORDS=1 the run also keeps, for the first reporting cohort, the per-record data of the scaled several-site
set under each alignment (key records: the EV block norms, the block radii, the reporting model's EV block loadings
and the blockwise distances of each test cohort's aligned loading), and the file name ends in _records.
"""

import os
import sys
from multiprocessing import get_context

import numpy as np
from scipy.optimize import linear_sum_assignment

from core.coreblocks import procrustes
from core.gauge import identity, match_cosine, match_subspace
from core.models import block_scores, fit, heldout_error

ALPHA = 0.1
N_EV, N_AN, N_CA = 600, 400, 300
B = 20
B_BASE = 500
H = 50
ALIGNMENTS = ("index", "template", "anchor")
DRAW = os.environ.get("CTF_COHORT_DRAW", "own")
if DRAW not in ("own", "shared"):
    sys.exit(f"CTF_COHORT_DRAW must be own or shared, not {DRAW}")
RECORDS = os.environ.get("CTF_RECORDS", "") == "1"


def level(alpha, rows, cols):
    """Quantile level of a set calibrated on a rows x cols array of residuals (rows: models, cols: records) for a
    test entry in a new row and a new column. When the array with the test row and column added is separately
    exchangeable (rows exchangeable, columns exchangeable), the test entry is at most the ceil(level * rows * cols)-th
    smallest calibration residual with probability at least 1 - alpha: removing a row and a column only raises an order
    statistic, so at most (rows + 1)(cols + 1) - ceil(level * rows * cols) entries of the full array exceed their own
    calibration quantile."""
    return (1 - alpha) * (1 + 1 / rows) * (1 + 1 / cols)


def quantile(x, level):
    x = np.sort(np.asarray(x).ravel())
    k = int(np.ceil(level * x.size))
    return np.inf if k > x.size else float(x[max(k, 1) - 1])


class Probe:
    def __init__(self, family, K, L, rng):
        self.family, self.K, self.L, self.rng = family, K, L, rng

    def fit(self, X):
        return fit(self.family, X, self.K, self.L, self.rng)

    def scores(self, m, sets):
        return {k: block_scores(self.family, m, v) for k, v in sets.items()}

    def gamma(self, mj, sj, mi, si, how):
        """The map of model j's (n, K, d) scores into model i's frame."""
        K, L = self.K, self.L
        if self.family == "ll1":
            if how == "index":
                match, sg = identity(mj, mi)
            elif how == "template":
                match, sg = match_cosine(mj, mi)
            else:
                a, b = sj["an"][:, :, 0], si["an"][:, :, 0]
                a, b = a - a.mean(0), b - b.mean(0)
                C = a.T @ b / np.sqrt((a ** 2).sum(0)[:, None] * (b ** 2).sum(0)[None])
                r, c = linear_sum_assignment(-np.abs(C))
                match = np.empty(K, int)
                match[c] = r
                sg = np.sign(C[match, np.arange(K)])
            return lambda Z: Z[:, match] * sg[None, :, None]
        if how == "index":
            return lambda Z: Z
        match, _ = match_subspace(mj, mi)
        QP = [procrustes(mj, mi, match[l], l) for l in range(K)]
        if how == "anchor":
            cand, cost = {}, np.zeros((K, K))
            for k in range(K):
                G = sj["an"][:, k].reshape(-1, L, L)
                for l in range(K):
                    T = si["an"][:, l].reshape(-1, L, L)
                    best = None
                    for flip in (False, True):
                        Q, P = procrustes(mj, mi, k, l)
                        if flip:
                            P = P @ np.diag([-1.0] + [1.0] * (L - 1))
                        for _ in range(15):
                            u, _, vt = np.linalg.svd(np.einsum("nab,bc,ndc->ad", G, P, T))
                            Q = u @ vt
                            u, _, vt = np.linalg.svd(np.einsum("nab,ac,ncd->bd", G, Q, T))
                            P = u @ vt
                        e = ((np.einsum("ac,nab,bd->ncd", Q, G, P) - T) ** 2).sum()
                        if best is None or e < best[0]:
                            best = (e, Q, P)
                    cand[k, l], cost[k, l] = best, best[0]
            r, c = linear_sum_assignment(cost)
            match = np.empty(K, int)
            match[c] = r
            QP = [cand[match[l], l][1:] for l in range(K)]

        def g(Z):
            G = Z[:, match].reshape(len(Z), K, L, L)
            out = np.empty_like(G)
            for l, (Q, P) in enumerate(QP):
                out[:, l] = Q.T @ G[:, l] @ P
            return out.reshape(len(Z), K, -1)
        return g


def joint(a, b, u):
    return np.linalg.norm(((a - b) / u[None, :, None]).reshape(len(a), -1), axis=1)


def blockwise(a, b, u):
    return np.linalg.norm(a - b, axis=2) / u[None]


_CTX = {}


def boot_distances(seed):
    """Distances to s_i(x) at the EV records of one bootstrap refit of the reporting cohort in _CTX, drawn and fitted
    on its own random stream, under the template and anchor alignments: {how: (joint (N_EV,), blockwise (N_EV, K))}."""
    c = _CTX
    r = np.random.default_rng(seed)
    pb = Probe(c["family"], c["K"], c["L"], r)
    mb = pb.fit(c["X"][r.choice(c["cohort"], c["n"])])
    sb = pb.scores(mb, dict(ev=c["ev"], an=c["an"]))
    out = {}
    for how in ALIGNMENTS[1:]:
        z = pb.gamma(mb, sb, c["mi"], c["si"], how)(sb["ev"])
        out[how] = (joint(z, c["si"]["ev"], c["u"]), blockwise(z, c["si"]["ev"], c["u"]))
    return out


def run(family, K, L, n, M, reps, X, single, first, second, n_an=N_AN, n_boot=B):
    """The replication-set measurements on the beats X (N, 12, T): cohorts, EV, AN and CA records drawn from the
    single-record indices single, repeat pairs (first, second). Returns the result dict written by main."""
    rng = np.random.default_rng(0)
    pr = Probe(family, K, L, rng)
    p = rng.permutation(single)
    ev, an, ca, pool = p[:N_EV], p[N_EV:N_EV + n_an], p[N_EV + N_AN:N_EV + N_AN + N_CA], p[N_EV + N_AN + N_CA:]
    M = min(M, len(pool) // n)
    cohorts = [pool[i * n:(i + 1) * n] for i in range(M)]
    order = rng.permutation(len(first))
    sets = dict(ev=X[ev], an=X[an], ca=X[ca], f1=X[first[order]], f2=X[second[order]])
    models = [pr.fit(X[c]) for c in cohorts]
    S = [pr.scores(m, sets) for m in models]
    err = [heldout_error(family, m, sets["ev"]) for m in models]
    print(f"{family} K={K} L={L} n={n}: {M} cohorts, held-out error {np.mean(err):.3f}", flush=True)
    out = {}
    records = {}

    def add(key, value):
        out.setdefault(key, []).append(float(value))

    n_cal = (M - 1) // 2
    lev = level(ALPHA, n_cal, len(ca))
    for i in range(min(reps, M)):
        mi, si = models[i], S[i]
        u = np.sqrt((np.linalg.norm(block_scores(family, mi, X[cohorts[i]]), axis=2) ** 2).mean(0)) + 1e-12
        norm = np.sqrt((joint(si["ev"], 0 * si["ev"], u) ** 2).mean())
        size = np.linalg.norm(si["ev"], axis=2) / u[None]
        others = [j for j in range(M) if j != i]
        if DRAW == "own":
            others = [int(j) for j in np.random.default_rng([2, i]).permutation(others)]
        cal, test = others[:n_cal], others[n_cal:]
        q_rep = quantile(joint(si["f2"], si["f1"], u), 1 - ALPHA)
        q_rep_b = [quantile(blockwise(si["f2"], si["f1"], u)[:, r], 1 - ALPHA) for r in range(K)]
        add("repeat set: radius over norm", q_rep / norm)
        add("repeat set: share excluding zero", np.mean([(size[:, r] > q_rep_b[r]).mean() for r in range(K)]))
        boots = []
        for _ in range(n_boot):
            mb = pr.fit(X[rng.choice(cohorts[i], n)])
            boots.append((mb, pr.scores(mb, sets)))
        splits = {}
        for frac in (2, 4):
            splits[frac] = []
            for _ in range(H):
                perm = rng.permutation(cohorts[i])
                pair = []
                for half in (perm[:n // frac], perm[n // frac:2 * (n // frac)]):
                    m = pr.fit(X[half])
                    pair.append((m, pr.scores(m, sets)))
                splits[frac].append(pair)
        _CTX.update(family=family, K=K, L=L, n=n, X=X, cohort=cohorts[i], mi=mi, si=si, u=u, ev=sets["ev"],
                    an=sets["an"])
        workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
        with get_context("fork").Pool(workers) as procs:
            extra = procs.map(boot_distances, [[1, i, b] for b in range(B_BASE - n_boot)])
        kb = int(np.ceil((1 - ALPHA) * (B_BASE + 1)))
        for how in ALIGNMENTS:
            g = {j: pr.gamma(models[j], S[j], mi, si, how) for j in others}
            T_ev = {j: g[j](S[j]["ev"]) for j in test}
            T_f2 = {j: g[j](S[j]["f2"]) for j in test}
            add(f"{how}: repeat set covers refit", np.mean([np.mean(joint(T_ev[j], si["ev"], u) <= q_rep) for j in test]))
            add(f"{how}: repeat set covers next visit", np.mean([np.mean(joint(T_f2[j], si["f1"], u) <= q_rep) for j in test]))
            gb = [(pr.gamma(mb, sb, mi, si, how), sb) for mb, sb in boots]
            Db_ev = np.stack([joint(gg(sb["ev"]), si["ev"], u) for gg, sb in gb])
            Db_ca = np.stack([joint(gg(sb["ca"]), si["ca"], u) for gg, sb in gb])
            sig_ev, sig_ca = np.median(Db_ev, 0) + 1e-9, np.median(Db_ca, 0) + 1e-9
            Bb_ev = np.stack([blockwise(gg(sb["ev"]), si["ev"], u) for gg, sb in gb])
            Bb_ca = np.stack([blockwise(gg(sb["ca"]), si["ca"], u) for gg, sb in gb])
            bsig_ev, bsig_ca = np.median(Bb_ev, 0) + 1e-9, np.median(Bb_ca, 0) + 1e-9

            def report(name, rad_ev, brad_ev):
                """rad_ev: (N_EV,) joint radius per record; brad_ev: (N_EV, K) block radii."""
                add(f"{name}: coverage", np.mean([np.mean(joint(T_ev[j], si["ev"], u) <= rad_ev) for j in test]))
                add(f"{name}: radius over norm", np.median(rad_ev) / norm)
                cb = [np.mean([np.mean(blockwise(T_ev[j], si["ev"], u)[:, r] <= brad_ev[:, r]) for j in test]) for r in range(K)]
                add(f"{name}: block coverage min", min(cb))
                add(f"{name}: block coverage mean", np.mean(cb))
                add(f"{name}: block radius", np.median(brad_ev))
                add(f"{name}: share excluding zero", np.mean(size > brad_ev))

            R_ca = np.concatenate([joint(g[j](S[j]["ca"]), si["ca"], u) for j in cal])
            Rb_ca = np.concatenate([blockwise(g[j](S[j]["ca"]), si["ca"], u) for j in cal])
            sc = np.tile(sig_ca, n_cal)
            bsc = np.tile(bsig_ca, (n_cal, 1))
            ones = np.ones(len(ev))
            report(f"sites {how}", quantile(R_ca, lev) * ones,
                   np.array([quantile(Rb_ca[:, r], lev) for r in range(K)])[None] * np.ones((len(ev), 1)))
            brad = np.array([quantile(Rb_ca[:, r] / bsc[:, r], lev) for r in range(K)])[None] * bsig_ev
            report(f"sites scaled {how}", quantile(R_ca / sc, lev) * sig_ev, brad)
            if RECORDS and i == 0:
                records[how] = dict(block_radius=np.round(brad, 5).tolist(),
                                    test_block_distance=[np.round(blockwise(T_ev[j], si["ev"], u), 5).tolist() for j in test])
                records["block_norm"] = np.round(size, 5).tolist()
                records["block_loading"] = np.round(si["ev"] / u[None, :, None], 5).tolist()
            R2 = np.concatenate([joint(g[j](S[j]["f2"][:1000]), si["f1"][:1000], u) for j in cal])
            q2 = quantile(R2, level(ALPHA, n_cal, 1000))
            add(f"sites {how}: next-visit coverage", np.mean([np.mean(joint(T_f2[j][1000:], si["f1"][1000:], u) <= q2) for j in test]))
            add(f"sites {how}: next-visit radius over norm", q2 / norm)
            if how == "index":
                continue
            report(f"bootstrap {how}", np.quantile(Db_ev, 1 - ALPHA, axis=0), np.quantile(Bb_ev, 1 - ALPHA, axis=0))
            Dx = np.concatenate([Db_ev, np.stack([e[how][0] for e in extra])])
            Bx = np.concatenate([Bb_ev, np.stack([e[how][1] for e in extra])])
            report(f"bootstrap{B_BASE} {how}", np.sort(Dx, 0)[kb - 1], np.sort(Bx, 0)[kb - 1])
            parts = {}
            for frac in (2, 4):
                J, Jb = [], []
                for (ma, sa), (mb, sb) in splits[frac]:
                    ga, gb2 = pr.gamma(ma, sa, mi, si, how), pr.gamma(mb, sb, mi, si, how)
                    J.append(joint(ga(sa["ca"]), gb2(sb["ca"]), u))
                    Jb.append(blockwise(ga(sa["ca"]), gb2(sb["ca"]), u))
                parts[frac] = (np.concatenate(J), np.concatenate(Jb))
            hlev = level(ALPHA, H, len(ca))
            for scaled in (False, True):
                tag = " scaled" if scaled else ""
                q = {f: quantile(parts[f][0] / (np.tile(sig_ca, H) if scaled else 1), hlev) for f in (2, 4)}
                qb = {f: np.array([quantile(parts[f][1][:, r] / (np.tile(bsig_ca[:, r], H) if scaled else 1), hlev)
                                   for r in range(K)]) for f in (2, 4)}
                je, be = (sig_ev, bsig_ev) if scaled else (ones, np.ones((len(ev), K)))
                report(f"halves{tag} {how}", q[2] * je, qb[2][None] * be)
                report(f"halves_rate{tag} {how}", q[2] ** 2 / q[4] * je, (qb[2] ** 2 / qb[4])[None] * be)
        print(f"reporting cohort {i} done", flush=True)
    return dict(family=family, K=K, L=L, n=n, cohorts=M, anchors=n_an, scaling_refits=n_boot, calibration_cohorts=n_cal, cohort_draw=DRAW, alpha=ALPHA,
                heldout_error=float(np.mean(err)),
                results={k: dict(mean=round(float(np.mean(v)), 4), sd=round(float(np.std(v)), 4)) for k, v in out.items()},
                per_cohort={k: [round(x, 4) for x in v] for k, v in out.items()},
                **(dict(records=records) if RECORDS else {}))


def grid_suffix(n_an, n_boot):
    """The result-file suffix of a sensitivity-grid run and of a shared-draw run."""
    grid = "" if (n_an, n_boot) == (N_AN, B) else f"_an{n_an}_b{n_boot}"
    return grid + ("_shared" if DRAW == "shared" else "") + ("_records" if RECORDS else "")
