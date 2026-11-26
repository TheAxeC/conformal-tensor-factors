"""Rebuild every figure and table of the manuscript from results/ and print every result number its text states.

Reads only the result files in results/ (the replication-set runs on the PTB-XL and MIMIC-IV-ECG sub-cohorts, the
sensitivity grid, the per-record run and the hospital runs). Writes:
  figures/fig1_coverage_per_cohort (Figure 1), fig2_width_separation (Figure 2), fig4_record_separation (Figure 3),
  fig3_sensitivity_grid (Figure 4) and figE1_single_records (Figure E1), each as .pdf and .png
  results/tables/level.tex (Table 1), main.tex (Table 2), one_cohort.tex (Table 3), hospitals.tex (Table 4),
  template.tex (Table 5), hospital_pairs.tex (Table 6) and supplement.tex (the appendix table of the unscaled sets,
  the bootstrap share and the quarter-to-half ratio), the tabular of each manuscript table
and prints, section by section, the numbers the text states, with the values drawn in each figure.

Usage: python3 paper.py   (from code/, a few seconds)
"""

import json
import math
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from core.paths import FIGURES, RESULTS, TABLES  # noqa: E402
from core.replication import B_BASE, H, N_CA, N_EV, level  # noqa: E402

C = N_CA
C_NEXT = 1000
ALPHA = 0.10
SETTINGS = ["ll1_K4L1_n50", "ll1_K4L1_n150", "ll1_K4L1_n500", "core_K2L2_n50", "core_K2L2_n150",
            "core_K2L2_n500", "core_K4L2_n150", "core_K4L4_n500"]
COLLECTIONS = [("PTB-XL", ""), ("MIMIC-IV-ECG", "mimic_")]
SITES = ["ll1_K4L1_n50", "ll1_K4L1_n150", "core_K2L2_n50", "core_K2L2_n150", "core_K4L2_n150"]
HOSPITALS = [("chapman_shaoxing", "Chapman-Shaoxing"), ("cpsc", "CPSC"), ("georgia", "Georgia"), ("ningbo", "Ningbo")]
ALIGNMENTS = ["index", "template", "anchor"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
})
# One fixed colour per alignment in every figure of the paper (Tol's colourblind-safe palette).
ALIGN_COLOUR = {"index": "#0077BB", "template": "#EE7733", "anchor": "#009988"}
ALIGN_MARKER = {"index": "o", "template": "s", "anchor": "^"}


def read(name):
    with open(RESULTS / name) as fh:
        return json.load(fh)


def refit(prefix, setting):
    return read(f"refit_{prefix}{setting}.json")


def sites(setting):
    return read(f"sites_{setting}.json")


def mean(d, key):
    """The mean of a result at full precision, rounded only when it is printed. A refit file holds every result per
    reporting cohort (per_cohort), so the mean is taken over those values. In a hospital file a coverage is the mean
    over its 12 reporting-to-test pairs, so it is taken over the pair means; the hospital radius and share are stored
    only as a summary over pairs and repetitions, and that stored mean is used."""
    if "per_cohort" in d:
        return exact_mean(d["per_cohort"][key])
    group, quantity = key.split(": ")
    pairs = [k for k in d["results"] if k.startswith(group + " ") and " to " in k and k.endswith(": " + quantity)]
    if pairs:
        return exact_mean([d["results"][k]["mean"] for k in pairs])
    return exact(d["results"][key]["mean"])


def exact(v):
    """A stored value as the exact decimal written in the result file (json writes the shortest repr of a float)."""
    return Fraction(repr(float(v)))


def exact_mean(values):
    """The exact mean of stored values, as a fraction."""
    return sum(exact(v) for v in values) / len(values)


def se(d, key):
    """Standard error of a setting: the n - 1 sample sd of the reporting cohorts' values over sqrt(their number)."""
    v = np.array(d["per_cohort"][key])
    return float(v.std(ddof=1) / np.sqrt(len(v)))


def label(setting):
    """Table label of a setting: family K L, n."""
    fam, kl, n = setting.split("_")
    return f"{fam} {kl[1]} {kl[3]}, {n[1:]}"


def fmt(x, digits=3):
    """The one rounding rule of every printed value: round half up to the digits shown. A mean of stored values is
    exact (a fraction of the decimals in the result file), so a tie such as 0.9245 always gives 0.925; a derived value
    with no exact form (a standard error, a ratio, a level) is rounded from the shortest decimal of its double."""
    q = Decimal(x.numerator) / Decimal(x.denominator) if isinstance(x, Fraction) else Decimal(repr(float(x)))
    if isinstance(x, Fraction) and q != x:  # a mean whose decimal does not terminate within the context precision
        q = Decimal(x.numerator * 10 ** (digits + 30) // x.denominator).scaleb(-(digits + 30))
    return str(q.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def f3(x):
    return fmt(x, 3)


def cov_se(d, key):
    return f"{f3(mean(d, key))} ({f3(se(d, key))})"


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / (name + ".pdf"))
    fig.savefig(FIGURES / (name + ".png"))
    plt.close(fig)


def write_table(name, lines):
    TABLES.mkdir(parents=True, exist_ok=True)
    with open(TABLES / f"{name}.tex", "w") as fh:
        fh.write("\n".join(lines) + "\n")


def rng_text(values, digits=3):
    return f"{fmt(min(values), digits)} to {fmt(max(values), digits)}"


# Figures


def fig1_coverage_per_cohort():
    """Coverage of the scaled several-site set under anchor alignment, per reporting cohort (128 values)."""
    key = "sites scaled anchor: coverage"

    def setting_label(s):
        fam, kl, n = s.split("_")
        return f"{fam} K={kl[1]} L={kl[3]}\nn = {n[1:]}"

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.4), sharey=True)
    all_vals = []
    rng = np.random.default_rng(0)
    for ax, (coll, prefix) in zip(axes, COLLECTIONS):
        for x, s in enumerate(SETTINGS):
            d = refit(prefix, s)
            vals = np.array(d["per_cohort"][key])
            assert d["cohort_draw"] == "own" and len(vals) == 8
            lev = level(d["alpha"], d["calibration_cohorts"], C)
            all_vals.append((coll, s, vals, lev, mean(d, key)))
            jitter = rng.uniform(-0.12, 0.12, len(vals))
            ax.scatter(x + jitter, vals, s=16, marker="^", facecolor="none", edgecolor=ALIGN_COLOUR["anchor"],
                       linewidth=0.9, zorder=3, label="Reporting cohort" if x == 0 else None)
            ax.plot([x - 0.32, x + 0.32], [lev, lev], color="black", linewidth=1.2, zorder=2,
                    label="Quantile level of the setting" if x == 0 else None)
        ax.axhline(0.90, color="black", linestyle="--", linewidth=0.9, zorder=1, label="Guarantee, 0.90")
        ax.set_xticks(range(len(SETTINGS)))
        ax.set_xticklabels([setting_label(s) for s in SETTINGS], rotation=90, fontsize=8)
        ax.set_xlim(-0.6, len(SETTINGS) - 0.4)
        ax.set_title(coll)
    axes[0].set_ylabel("Coverage of the replication target")
    axes[0].set_ylim(0.85, 1.0)
    axes[0].legend(loc="lower left", frameon=False, ncol=1)
    fig.tight_layout()
    save(fig, "fig1_coverage_per_cohort")
    flat = np.concatenate([v for _, _, v, _, _ in all_vals])
    print("Figure 1: reporting cohorts", flat.size, "at or above 0.90:", int((flat >= 0.90).sum()),
          "lowest:", round(float(flat.min()), 4))


def fig2_width_separation():
    """Radius over norm against the share separated from zero, one point per setting and alignment (48)."""
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0), sharex=True, sharey=True)
    rows = []
    for ax, (coll, prefix) in zip(axes, COLLECTIONS):
        for s in SETTINGS:
            d = refit(prefix, s)
            xs = [float(mean(d, f"sites scaled {a}: radius over norm")) for a in ALIGNMENTS]
            ys = [float(mean(d, f"sites scaled {a}: share excluding zero")) for a in ALIGNMENTS]
            ax.plot(xs, ys, color="#BBBBBB", linewidth=0.7, zorder=1)
            core = s.startswith("core")
            for a, x, y in zip(ALIGNMENTS, xs, ys):
                c = ALIGN_COLOUR[a]
                ax.scatter([x], [y], s=26, marker=ALIGN_MARKER[a], edgecolor=c, linewidth=1.0,
                           facecolor=c if core else "white", zorder=3)
            rows.append((coll, s, xs, ys))
        ax.set_title(coll)
        ax.set_xlabel("Radius over rms loading norm")
    axes[0].set_ylabel("Share of record-blocks\nseparated from zero")
    axes[0].set_ylim(-0.02, 0.6)
    handles = [Line2D([], [], linestyle="none", marker=ALIGN_MARKER[a], markersize=5, markeredgecolor=ALIGN_COLOUR[a],
                      markerfacecolor=ALIGN_COLOUR[a], label=f"{a.capitalize()} alignment") for a in ALIGNMENTS]
    handles += [Line2D([], [], linestyle="none", marker="o", markersize=5, markeredgecolor="black",
                       markerfacecolor="black", label="core family (filled)"),
                Line2D([], [], linestyle="none", marker="o", markersize=5, markeredgecolor="black",
                       markerfacecolor="white", label="ll1 family (open)")]
    axes[1].legend(handles=handles, loc="upper right", frameon=False)
    fig.tight_layout()
    save(fig, "fig2_width_separation")
    for i, a in enumerate(ALIGNMENTS):
        print(f"Figure 2: {a:8s} radius {rng_text([r[2][i] for r in rows])}, share {rng_text([r[3][i] for r in rows])}")
    print("Figure 2: points drawn", 3 * len(rows))


def fig3_sensitivity_grid():
    """Coverage and width of the scaled anchor set over the anchor count and the number of scaling refits."""
    refit_style = {10: ("o", ":"), 20: ("s", "-"), 50: ("D", "--")}
    anchors, refits = [100, 200, 400], [10, 20, 50]
    grid = [("ll1_K4L1_n150", "PTB-XL ll1 K=4 L=1, n = 150"), ("core_K2L2_n150", "PTB-XL core K=2 L=2, n = 150")]
    keys = [("sites scaled anchor: coverage", "Coverage of the\nreplication target"),
            ("sites scaled anchor: radius over norm", "Radius over rms\nloading norm")]
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.4), sharex=True, sharey="row")
    cells = {}
    for col, (s, title) in enumerate(grid):
        for b_i, b in enumerate(refits):
            marker, ls = refit_style[b]
            for row, (key, ylab) in enumerate(keys):
                means, ses = [], []
                for an in anchors:
                    d = read(grid_file(s, an, b))
                    assert d["anchors"] == an and d["scaling_refits"] == b and d["cohort_draw"] == "own"
                    pc = np.array(d["per_cohort"][key])
                    means.append(float(mean(d, key)))
                    ses.append(pc.std(ddof=1) / np.sqrt(len(pc)))
                    cells[(s, an, b, key)] = (means[-1], d["calibration_cohorts"], d["alpha"])
                x = np.array(anchors) * (1 + 0.04 * (b_i - 1))
                axes[row, col].errorbar(x, means, yerr=2 * np.array(ses), color=ALIGN_COLOUR["anchor"], marker=marker,
                                        linestyle=ls, linewidth=1.0, markersize=4, capsize=2, elinewidth=0.7,
                                        markerfacecolor="white" if b != 20 else ALIGN_COLOUR["anchor"],
                                        label=f"{b} scaling refits")
        axes[0, col].set_title(title)
        axes[1, col].set_xlabel("Anchor records")
    n_cal = {cells[k][1] for k in cells}
    alpha = {cells[k][2] for k in cells}
    assert len(n_cal) == 1 and len(alpha) == 1
    lev = (1 - alpha.pop()) * (1 + 1 / n_cal.pop()) * (1 + 1 / C)
    for col in range(2):
        axes[0, col].axhline(0.90, color="black", linestyle="--", linewidth=0.9, label="Guarantee, 0.90")
        axes[0, col].axhline(lev, color="black", linestyle="-", linewidth=0.9, label=f"Quantile level, {fmt(lev, 3)}")
        axes[1, col].set_xscale("log")
        axes[1, col].set_xticks(anchors)
        axes[1, col].set_xticklabels([str(a) for a in anchors])
        axes[1, col].minorticks_off()
    for row, (key, ylab) in enumerate(keys):
        axes[row, 0].set_ylabel(ylab)
    axes[0, 0].set_ylim(0.88, 0.98)
    axes[1, 0].set_ylim(0.0, 1.3)
    axes[0, 1].legend(loc="upper right", frameon=False, ncol=2)
    fig.tight_layout()
    save(fig, "fig3_sensitivity_grid")
    for key, _ in keys:
        v = [cells[k][0] for k in cells if k[3] == key]
        print(f"Figure 4 (sensitivity grid): {key}: {len(v)} cells, {rng_text(v, 4)}; level {fmt(lev, 4)}")


def grid_file(s, an, b):
    """The result file of one sensitivity-grid cell; the cell with 400 anchors and 20 refits is the main run."""
    return f"refit_{s}.json" if (an, b) == (400, 20) else f"refit_{s}_an{an}_b{b}.json"


def records():
    d = read("refit_core_K2L2_n150_records.json")
    assert d["family"] == "core" and d["K"] == 2 and d["L"] == 2 and d["n"] == 150
    return d["records"]


def fig4_record_separation():
    """Every evaluation record of the first reporting cohort of PTB-XL core K=2 L=2 n=150, block by block."""
    rec = records()
    norm = np.array(rec["block_norm"])
    radius = {a: np.array(rec[a]["block_radius"]) for a in ALIGNMENTS}
    assert norm.shape == (600, 2) and all(r.shape == (600, 2) for r in radius.values())
    lo = min(norm.min(), min(r.min() for r in radius.values())) / 1.3
    hi = max(norm.max(), max(r.max() for r in radius.values())) * 1.3
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.75), sharex=True, sharey=True)
    shares = {}
    for ax, a in zip(axes, ALIGNMENTS):
        c = ALIGN_COLOUR[a]
        above = norm > radius[a]
        shares[a] = (above.mean(), int(above.sum()), above.sum(0).tolist())
        ax.plot([lo, hi], [lo, hi], color="black", linewidth=0.8, zorder=1)
        ax.scatter(radius[a][:, 0], norm[:, 0], s=7, marker="o", facecolor="none", edgecolor=c, linewidth=0.5,
                   alpha=0.8, zorder=2, label="Block 1")
        ax.scatter(radius[a][:, 1], norm[:, 1], s=7, marker="x", color=c, linewidth=0.5, alpha=0.8, zorder=2,
                   label="Block 2")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xticks([0.1, 1, 10])
        ax.set_xticklabels(["0.1", "1", "10"])
        ax.set_yticks([0.1, 1, 10])
        ax.set_yticklabels(["0.1", "1", "10"])
        ax.set_title(f"{a.capitalize()} alignment")
        ax.text(0.04, 0.96, f"Above diagonal: {fmt(shares[a][0], 4)}\n({shares[a][1]:,} of {norm.size:,})",
                transform=ax.transAxes, ha="left", va="top", fontsize=8)
        ax.set_xlabel("Block set radius")
    axes[0].set_ylabel("Block norm of the record")
    leg = axes[2].legend(loc="lower right", frameon=False, handletextpad=0.2, markerscale=1.8)
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.tight_layout()
    save(fig, "fig4_record_separation")
    for a in ALIGNMENTS:
        print(f"Figure 3 (record separation): {a:8s} share above the diagonal {fmt(shares[a][0], 4)} ({shares[a][1]} of {norm.size}, "
              f"per block {shares[a][2]})")


def figE1_single_records():
    """Three single evaluation records of the same reporting cohort, drawn by a fixed rule."""
    align_hatch = {"index": "", "template": "///", "anchor": "..."}
    ranks = [(60, "10th"), (300, "50th"), (540, "90th")]
    rec = records()
    norm = np.array(rec["block_norm"])
    radius = {a: np.array(rec[a]["block_radius"]) for a in ALIGNMENTS}
    dist = {a: np.array(rec[a]["test_block_distance"]) for a in ALIGNMENTS}
    assert all(v.shape == (30, 600, 2) for v in dist.values())
    order = np.argsort(radius["anchor"].mean(1), kind="stable")
    chosen = [(int(order[r - 1]), r, p) for r, p in ranks]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.9), sharey=True)
    rng = np.random.default_rng(0)
    width = 0.26
    for ax, (idx, rank, pct) in zip(axes, chosen):
        for blk in range(2):
            for k, a in enumerate(ALIGNMENTS):
                x = blk + (k - 1) * (width + 0.03)
                c = ALIGN_COLOUR[a]
                r = radius[a][idx, blk]
                ax.bar(x, r, width=width, color=c, alpha=0.35, edgecolor=c, hatch=align_hatch[a], linewidth=0.8)
                dv = dist[a][:, idx, blk]
                ax.scatter(x + rng.uniform(-0.08, 0.08, dv.size), dv, s=5, color="black", linewidth=0, zorder=3)
            ax.plot([blk - 0.45, blk + 0.45], [norm[idx, blk]] * 2, color="black", linewidth=1.6, zorder=4)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Block 1", "Block 2"])
        ax.set_xlim(-0.55, 1.55)
        ax.set_title(f"{pct} percentile record\n(rank {rank} of 600)")
    axes[0].set_ylabel("Radius, distance and norm")
    handles = [Patch(facecolor=ALIGN_COLOUR[a], alpha=0.35, edgecolor=ALIGN_COLOUR[a], hatch=align_hatch[a],
                     label=f"{a.capitalize()} radius") for a in ALIGNMENTS]
    handles += [Line2D([], [], linestyle="none", marker="o", markersize=3, color="black", label="Test cohort distance"),
                Line2D([], [], color="black", linewidth=1.6, label="Block norm")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "figE1_single_records")
    print("Figure E1: records (0-based evaluation index)", [c[0] for c in chosen])


# Tables


def table_level():
    ns = [7, 9, 10, 14, 29, 50, 100]
    lines = [r"\begin{tabular}{lccccccc}", r"\toprule", r" & \multicolumn{7}{c}{Calibration cohorts $N$} \\",
             r"\cmidrule(lr){2-8}", r"$\alpha$ & " + " & ".join(str(n) for n in ns) + r" \\", r"\midrule"]
    for alpha in (0.10, 0.20):
        cells = [r"$>1$" if level(alpha, n, C) > 1 else f3(level(alpha, n, C)) for n in ns]
        lines.append(f"{fmt(alpha, 2)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("level", lines)


def table_main():
    lines = [r"\begin{tabular}{lccccccccccc}", r"\toprule",
             r" & & & \multicolumn{3}{c}{Anchor} & \multicolumn{3}{c}{Index} & & & \\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
             r"Setting & $N$ & Level & Cov & R & Sh & Cov & R & Sh & One-cohort & Block & Next \\", r"\midrule"]
    for i, (coll, prefix) in enumerate(COLLECTIONS):
        if i:
            lines.append(r"\midrule")
        lines.append(r"\multicolumn{12}{l}{" + coll + r"} \\")
        for s in SETTINGS:
            d = refit(prefix, s)
            n_cal = d["calibration_cohorts"]
            cells = [label(s), str(n_cal), f3(level(ALPHA, n_cal, C))]
            for a in ("anchor", "index"):
                cells += [cov_se(d, f"sites scaled {a}: coverage"), f3(mean(d, f"sites scaled {a}: radius over norm")),
                          f3(mean(d, f"sites scaled {a}: share excluding zero"))]
            cells += [cov_se(d, "halves scaled anchor: coverage"), cov_se(d, "sites scaled anchor: block coverage min"),
                      cov_se(d, "sites anchor: next-visit coverage")]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("main", lines)


def table_one_cohort():
    lines = [r"\begin{tabular}{lccccccc}", r"\toprule",
             r" & \multicolumn{5}{c}{One-cohort set} & \multicolumn{2}{c}{Aligned bootstrap, $B = 500$} \\",
             r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}",
             r"Setting & Cov & Lowest & R & Sh & Block & Cov & R \\", r" & & cohort & & & & & \\", r"\midrule"]
    for i, (coll, prefix) in enumerate(COLLECTIONS):
        if i:
            lines.append(r"\midrule")
        lines.append(r"\multicolumn{8}{l}{" + coll + r"} \\")
        for s in SETTINGS:
            d = refit(prefix, s)
            h = "halves scaled anchor"
            cells = [label(s), cov_se(d, f"{h}: coverage"), f3(min(d["per_cohort"][f"{h}: coverage"])),
                     f3(mean(d, f"{h}: radius over norm")), f3(mean(d, f"{h}: share excluding zero")),
                     f3(mean(d, f"{h}: block coverage min")), cov_se(d, f"bootstrap{B_BASE} anchor: coverage"),
                     f3(mean(d, f"bootstrap{B_BASE} anchor: radius over norm"))]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("one_cohort", lines)


def quarter_half_ratio(d):
    """q_quarter / q_half of the one-cohort set: the mean over the reporting cohorts of each cohort's ratio of its
    half-split radius to its quarter-to-half radius."""
    h = np.array(d["per_cohort"]["halves scaled anchor: radius over norm"])
    hr = np.array(d["per_cohort"]["halves_rate scaled anchor: radius over norm"])
    return float(np.mean(h / hr))


def table_supplement():
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Unscaled anchor} & \multicolumn{2}{c}{Unscaled index} & Bootstrap & One-cohort \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Setting & R & Sh & R & Sh & Sh & $q_{1/4} / q_{1/2}$ \\", r"\midrule"]
    for i, (coll, prefix) in enumerate(COLLECTIONS):
        if i:
            lines.append(r"\midrule")
        lines.append(r"\multicolumn{7}{l}{" + coll + r"} \\")
        for s in SETTINGS:
            d = refit(prefix, s)
            cells = [label(s)]
            for a in ("anchor", "index"):
                cells += [f3(mean(d, f"sites {a}: radius over norm")), f3(mean(d, f"sites {a}: share excluding zero"))]
            cells += [f3(mean(d, f"bootstrap{B_BASE} anchor: share excluding zero")), f3(quarter_half_ratio(d))]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("supplement", lines)


def pair_means(d):
    """{(reporting, test): (mean, sd)} of the 12 reporting-to-test pairs of a hospital run at alpha 0.20."""
    out = {}
    for r, _ in HOSPITALS:
        for t, _ in HOSPITALS:
            if r != t:
                v = d["results"][f"sites scaled anchor alpha 0.2 {r} to {t}: coverage"]
                out[r, t] = (exact(v["mean"]), exact(v["sd"]))
    return out


def hospital_row(d):
    """The values of one row of the hospital table; the Monte Carlo sd of a 5-repetition pair mean is the stored
    sd (n divisor) over 2, which equals the n - 1 sample sd over sqrt(5)."""
    p = pair_means(d)
    pm = sorted(m for m, _ in p.values())
    n_cal = d["calibration_hospitals"]
    return dict(N=n_cal, level=level(0.2, n_cal, C), cov=mean(d, "sites scaled anchor alpha 0.2: coverage"),
                lowest=pm[0], median=(pm[len(pm) // 2 - 1] + pm[len(pm) // 2]) / 2,
                pair_sd=float(np.std([float(m) for m in pm], ddof=1)),
                mc_sd=exact_mean([sd for _, sd in p.values()]) / 2,
                R=mean(d, "sites scaled anchor alpha 0.2: radius over norm"),
                Sh=mean(d, "sites scaled anchor alpha 0.2: share excluding zero"),
                Sh_index=mean(d, "sites scaled index alpha 0.2: share excluding zero"),
                one=mean(d, "halves scaled anchor alpha 0.2: coverage"))


def table_hospitals():
    lines = [r"\begin{tabular}{lccccccccccc}", r"\toprule",
             r"Setting & $N$ & Level & Cov & Lowest & Median & Pair sd & MC sd & R & Sh & Sh & One- \\",
             r" & & & & pair & pair & & & & & index & cohort \\", r"\midrule"]
    for s in SITES:
        h = hospital_row(sites(s))
        cells = [label(s), str(h["N"])] + [f3(h[k]) for k in ("level", "cov", "lowest", "median", "pair_sd", "mc_sd",
                                                               "R", "Sh", "Sh_index", "one")]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("hospitals", lines)


def table_template():
    lines = [r"\begin{tabular}{lccc}", r"\toprule", r"Setting & Cov & R & Sh \\", r"\midrule"]
    for i, (coll, prefix) in enumerate(COLLECTIONS):
        if i:
            lines.append(r"\midrule")
        lines.append(r"\multicolumn{4}{l}{" + coll + r"} \\")
        for s in SETTINGS:
            d = refit(prefix, s)
            lines.append(" & ".join([label(s), cov_se(d, "sites scaled template: coverage"),
                                     f3(mean(d, "sites scaled template: radius over norm")),
                                     f3(mean(d, "sites scaled template: share excluding zero"))]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("template", lines)


def table_hospital_pairs():
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Setting & Reporting & " + " & ".join(n for _, n in HOSPITALS) + r" \\", r"\midrule"]
    for i, s in enumerate(SITES):
        if i:
            lines.append(r"\midrule")
        p = pair_means(sites(s))
        for j, (r, rname) in enumerate(HOSPITALS):
            cells = [label(s) if j == 0 else "", rname] + ["" if r == t else f3(p[r, t][0]) for t, _ in HOSPITALS]
            lines.append(" & ".join(cells).replace(" &  & ", " & & ").lstrip() if j else " & ".join(cells).replace(" &  & ", " & & "))
            lines[-1] = (" " + lines[-1]) if j else lines[-1]
            lines[-1] = lines[-1] + r" \\"
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("hospital_pairs", lines)


# Numbers stated in the text


def settings_all():
    """[(collection, setting, data)] over the 16 settings."""
    return [(coll, s, refit(prefix, s)) for coll, prefix in COLLECTIONS for s in SETTINGS]


def numbers():
    rows = settings_all()
    name = {id(d): f"{coll} {label(s)}" for coll, s, d in rows}

    def over(key, rs=rows):
        return [mean(d, key) for _, _, d in rs]

    def where(key, fn, rs=rows):
        _, _, d = fn(rs, key=lambda r: mean(r[2], key))
        return name[id(d)]

    def p(text):
        print("  " + text)

    print("\nSections 3 and 4: the worked comparison and the levels")
    p(f"N C at N = 29 and C = {C}: {29 * C:,}; level at N = 29: {f3(level(ALPHA, 29, C))}, at N = 14: {f3(level(ALPHA, 14, C))}")
    first_finite = {a: min(n for n in range(1, 1000) if level(a, n, C) <= 1) for a in (0.10, 0.20)}
    p(f"smallest N with a finite set: {first_finite[0.10]} at alpha 0.10, {first_finite[0.20]} at alpha 0.20")
    p(f"one-cohort level at H = {H}: {f3(level(ALPHA, H, C))}")
    p(f"aligned bootstrap order statistic: the {math.ceil((1 - ALPHA) * (B_BASE + 1))}-th smallest of {B_BASE}")
    ex = refit("", "core_K2L2_n150")
    for a in ("index", "template", "anchor"):
        p(f"worked comparison PTB-XL core 2 2, 150, {a}: coverage {f3(mean(ex, f'sites scaled {a}: coverage'))}, "
          f"radius over norm {f3(mean(ex, f'sites scaled {a}: radius over norm'))}, "
          f"share {f3(mean(ex, f'sites scaled {a}: share excluding zero'))}")
    core = [r for r in rows if r[1].startswith("core")]
    ll1 = [r for r in rows if r[1].startswith("ll1")]

    def R(dd, a):
        return mean(dd, f"sites scaled {a}: radius over norm")

    def S(dd, a):
        return mean(dd, f"sites scaled {a}: share excluding zero")

    p(f"core settings where anchor is the narrowest: {sum(R(d, 'anchor') < min(R(d, 'index'), R(d, 'template')) for _, _, d in core)} of {len(core)}")
    p(f"core settings where the share rises index < template < anchor: "
      f"{sum(S(d, 'index') < S(d, 'template') < S(d, 'anchor') for _, _, d in core)} of {len(core)}")
    p(f"core settings where template is narrower than index: {sum(R(d, 'template') < R(d, 'index') for _, _, d in core)} of {len(core)}")

    print("\nSections 4 and 5: the quarter-to-half check and the next-visit level")
    ratios, per = [], []
    for _, _, dd in rows:
        h = np.array(dd["per_cohort"]["halves scaled anchor: radius over norm"])
        hr = np.array(dd["per_cohort"]["halves_rate scaled anchor: radius over norm"])
        ratios.append(quarter_half_ratio(dd))
        per.append(h / hr)
    per_all = np.concatenate(per)
    lo, hi = int(np.argmin(ratios)), int(np.argmax(ratios))
    p(f"q_quarter / q_half, mean over the reporting cohorts: {fmt(ratios[lo], 3)} ({rows[lo][0]} {label(rows[lo][1])}) to "
      f"{fmt(ratios[hi], 3)} ({rows[hi][0]} {label(rows[hi][1])}); above 1 in {sum(r > 1 for r in ratios)} of 16 settings "
      f"and in {int((per_all > 1).sum())} of {per_all.size} reporting cohorts")
    p(f"next-visit level at C = {C_NEXT}: {f3(level(ALPHA, 29, C_NEXT))} at N = 29, {f3(level(ALPHA, 14, C_NEXT))} at N = 14")

    print("\nSection 5.1: data and settings")
    p(f"cohorts: {sorted({d['cohorts'] for _, _, d in rows})}; calibration cohorts: {sorted({d['calibration_cohorts'] for _, _, d in rows})}; "
      f"test cohorts: {sorted({d['cohorts'] - 1 - d['calibration_cohorts'] for _, _, d in rows})}; "
      f"reporting cohorts: {sorted({len(d['per_cohort']['sites scaled anchor: coverage']) for _, _, d in rows})}")
    p(f"evaluation {N_EV}, anchor {sorted({d['anchors'] for _, _, d in rows})}, calibration {N_CA} records; scaling refits "
      f"{sorted({d['scaling_refits'] for _, _, d in rows})}; splits H = {H}; bootstrap B = {B_BASE}; next-visit calibration pairs {C_NEXT}; "
      f"cohort draw {sorted({d['cohort_draw'] for _, _, d in rows})}")
    k = "sites scaled anchor: coverage"
    tol = [((mean(d, k) - 0.90) / (2 * se(d, k)), name[id(d)]) for _, _, d in rows]
    p(f"estimate minus 2 se stays above 0.90 for a true se up to {fmt(min(tol)[0], 2)} times the stated one ({min(tol)[1]})")
    dt = next(d for _, _, d in rows if name[id(d)] == min(tol)[1])
    est, err = mean(dt, k), se(dt, k)
    est3, err3 = Fraction(f3(est)), Fraction(f3(err))
    p(f"that factor from estimate {float(est):.6f} and se {err:.6f}; from the values Table 2 shows, {f3(est3)} and {f3(err3)}: "
      f"{fmt((est3 - Fraction(9, 10)) / (2 * err3), 2)}")
    sd = sites("core_K2L2_n150")["hospitals"]
    sd50 = sites("ll1_K4L1_n50")["hospitals"]
    p("records with a median beat: " + ", ".join(f"{n} {sd[h]:,}" for h, n in HOSPITALS) + f"; PTB {sd['ptb']:,}")
    p("PTB-XL recording sites, first records of a patient: " + ", ".join(f"{sd50[f'ptbxl_site{i}']:,}" for i in range(6))
      + f"; sites at n = 150: {sum(1 for h in sd if h.startswith('ptbxl_site'))}")
    p(f"calibration hospitals: {sorted({sites(s)['calibration_hospitals'] for s in SITES})}; repetitions "
      f"{sorted({sites(s)['reps'] for s in SITES})}; reporting-to-test pairs per setting {len(pair_means(sites(SITES[0])))}")

    print("\nSection 5.2: coverage against the guarantee")
    p(f"scaled anchor coverage over 16 settings: {rng_text(over(k))}")
    low = [(mean(d, k) - 2 * se(d, k), name[id(d)]) for _, _, d in rows]
    p(f"estimate minus 2 se above 0.90 in {sum(v > 0.90 for v, _ in low)} of 16; lowest {fmt(min(low)[0], 3)} ({min(low)[1]})")
    below = [(name[id(d)], mean(d, k), level(ALPHA, d["calibration_cohorts"], C), se(d, k)) for _, _, d in rows
             if mean(d, k) < level(ALPHA, d["calibration_cohorts"], C)]
    far = [b for b in below if b[2] - b[1] > 2 * b[3]]
    p(f"setting means below their level: {len(below)} of 16; more than 2 se below: "
      + "; ".join(f"{n}, {fmt(m, 3)} against {fmt(lv, 3)}" for n, m, lv, _ in far))
    n500 = [r for r in rows if r[1].endswith("n500")]
    nsmall = [r for r in rows if not r[1].endswith("n500")]
    p(f"n = 500 settings: {rng_text(over(k, n500))}; n = 50 and 150 settings: {rng_text(over(k, nsmall))}")
    pc = [(v, name[id(d)]) for _, _, d in rows for v in d["per_cohort"][k]]
    p(f"reporting cohorts at or above 0.90: {sum(v >= 0.90 for v, _ in pc)} of {len(pc)}; lowest {fmt(min(pc)[0], 3)} ({min(pc)[1]})")
    p("reporting cohorts below 0.90: " + "; ".join(f"{n} {fmt(v, 3)}" for v, n in sorted(pc) if v < 0.90))
    p(f"scaled index coverage: {rng_text(over('sites scaled index: coverage'))}")
    p(f"lowest block coverage (scaled anchor): {rng_text(over('sites scaled anchor: block coverage min'))}")
    p(f"next-visit coverage (unscaled anchor): {rng_text(over('sites anchor: next-visit coverage'))}")

    print("\nSection 5.3: width and separation from zero")
    pt = [r for r in rows if r[0] == "PTB-XL"]
    mi = [r for r in rows if r[0] == "MIMIC-IV-ECG"]
    p(f"anchor radius over norm: {rng_text(over('sites scaled anchor: radius over norm'))} (PTB-XL "
      f"{rng_text(over('sites scaled anchor: radius over norm', pt))}, MIMIC-IV-ECG {rng_text(over('sites scaled anchor: radius over norm', mi))}); "
      f"index {rng_text(over('sites scaled index: radius over norm'))}")
    p(f"index over anchor radius: {rng_text([R(d, 'index') / R(d, 'anchor') for _, _, d in rows], 2)}")
    p(f"share separated from zero: anchor {rng_text(over('sites scaled anchor: share excluding zero'))}, "
      f"index {rng_text(over('sites scaled index: share excluding zero'))}")
    p(f"unscaled: index over anchor radius {rng_text([mean(d, 'sites index: radius over norm') / mean(d, 'sites anchor: radius over norm') for _, _, d in rows], 2)}; "
      f"share anchor {rng_text(over('sites anchor: share excluding zero'))}, index {rng_text(over('sites index: share excluding zero'))}")
    for coll, prefix in COLLECTIONS:
        p(f"{coll} anchor share at core 4 2, 150: {f3(S(refit(prefix, 'core_K4L2_n150'), 'anchor'))}")
    for coll, prefix in COLLECTIONS:
        ds = [refit(prefix, s) for s in SETTINGS[:3]]
        p(f"{coll} ll1 at n = 50, 150, 500: radius " + ", ".join(f3(R(d, "anchor")) for d in ds)
          + "; share " + ", ".join(f3(S(d, "anchor")) for d in ds))
    dm = refit("mimic_", "ll1_K4L1_n500")
    same = sum(a == b and c == e for a, b, c, e in zip(
        dm["per_cohort"]["sites scaled anchor: radius over norm"], dm["per_cohort"]["sites scaled template: radius over norm"],
        dm["per_cohort"]["sites scaled anchor: share excluding zero"], dm["per_cohort"]["sites scaled template: share excluding zero"]))
    p(f"MIMIC-IV-ECG ll1, 500: template and anchor give the same radius and share in {same} of 8 reporting cohorts; "
      f"radius {fmt(R(dm, 'anchor'), 4)} anchor, {fmt(R(dm, 'template'), 4)} template")
    other = [r for r in ll1 if r[2] is not dm]
    p(f"other ll1 settings where anchor is narrower than template: {sum(R(d, 'anchor') < R(d, 'template') for _, _, d in other)} of {len(other)}")
    dp = refit("", "ll1_K4L1_n500")
    p(f"PTB-XL ll1, 500: radius {f3(R(dp, 'anchor'))} anchor against {f3(R(dp, 'template'))} template; share "
      f"{f3(S(dp, 'anchor'))} and {f3(S(dp, 'template'))}")
    rec = records()
    norm = np.array(rec["block_norm"])
    rad = {a: np.array(rec[a]["block_radius"]) for a in ALIGNMENTS}
    p("first reporting cohort of PTB-XL core 2 2, 150, share above the diagonal: "
      + ", ".join(f"{a} {fmt((norm > rad[a]).mean(), 3)} ({int((norm > rad[a]).sum())} of {norm.size:,})" for a in ALIGNMENTS))
    p("the same as the reporting cohort's entry of the setting file: "
      + ", ".join(f"{a} {ex['per_cohort'][f'sites scaled {a}: share excluding zero'][0]}" for a in ALIGNMENTS))
    p(f"anchor radius below template for {fmt((rad['anchor'] < rad['template']).mean(), 3)} of the record-blocks; median radius "
      + ", ".join(f"{a} {fmt(np.median(rad[a]), 3)}" for a in ("anchor", "template", "index")) + f"; median block norm {fmt(np.median(norm), 3)}")

    print("\nSection 5.3.1: sensitivity to the anchor count and the scaling refits")
    cells = {s: [read(grid_file(s, an, b)) for an in (100, 200, 400) for b in (10, 20, 50)] for s in ("ll1_K4L1_n150", "core_K2L2_n150")}
    allc = cells["ll1_K4L1_n150"] + cells["core_K2L2_n150"]
    rk = "sites scaled anchor: radius over norm"
    p(f"{len(allc)} cells: coverage {rng_text([mean(d, k) for d in allc])}, radius {rng_text([mean(d, rk) for d in allc], 2)}")
    for s, ds in cells.items():
        p(f"{label(s)} ({s.split('_')[0]}): coverage {rng_text([mean(d, k) for d in ds])}, radius {rng_text([mean(d, rk) for d in ds], 2)}")

    print("\nSection 5.4: one-cohort set and aligned bootstrap")
    hk = "halves scaled anchor"
    p(f"one-cohort coverage: {rng_text(over(f'{hk}: coverage'))}; at or above 0.90 in {sum(v >= 0.90 for v in over(f'{hk}: coverage'))} of 16; "
      f"lowest setting {where(f'{hk}: coverage', min)} ({fmt(min(over(f'{hk}: coverage')), 3)}, se "
      f"{fmt(se(min(rows, key=lambda r: mean(r[2], f'{hk}: coverage'))[2], f'{hk}: coverage'), 3)})")
    hpc = [(v, name[id(d)]) for _, _, d in rows for v in d["per_cohort"][f"{hk}: coverage"]]
    p(f"lowest reporting cohort {fmt(min(hpc)[0], 3)} ({min(hpc)[1]})")
    p(f"radius over norm {rng_text(over(f'{hk}: radius over norm'), 2)}; share {rng_text(over(f'{hk}: share excluding zero'), 2)}")
    rr = [mean(d, f"{hk}: radius over norm") / R(d, "anchor") for _, _, d in rows]
    p(f"one-cohort radius over several-site radius {rng_text(rr, 2)}, wider in {sum(r > 1 for r in rr)} of 16")
    k4 = [r for r in rows if r[1] in ("core_K4L2_n150", "core_K4L4_n500")]
    p(f"core settings with K = 4: coverage {rng_text(over(f'{hk}: coverage', k4))}, share {rng_text(over(f'{hk}: share excluding zero', k4))}")
    p(f"ll1 settings: coverage {rng_text(over(f'{hk}: coverage', ll1))}, share {rng_text(over(f'{hk}: share excluding zero', ll1))}")
    p(f"lowest block coverage of the one-cohort set {rng_text(over(f'{hk}: block coverage min'))}")
    short = [(v, q) for (_, _, d), qs in zip(rows, per) for v, q in zip(d["per_cohort"][f"{hk}: coverage"], qs) if v < 0.90]
    p(f"reporting cohorts below 0.90: {len(short)} of {len(hpc)} ({rng_text([v for v, _ in short])}), quarter-to-half ratio "
      f"{rng_text([q for _, q in short], 2)}")
    bk = f"bootstrap{B_BASE} anchor"
    p(f"aligned bootstrap coverage {rng_text(over(f'{bk}: coverage'))}, below 0.90 in {sum(v < 0.90 for v in over(f'{bk}: coverage'))} of 16; "
      f"radius {rng_text(over(f'{bk}: radius over norm'))}; share {rng_text(over(f'{bk}: share excluding zero'))}")
    p(f"bootstrap radius below both sets in {sum(mean(d, f'{bk}: radius over norm') < min(R(d, 'anchor'), mean(d, f'{hk}: radius over norm')) for _, _, d in rows)} of 16; "
      f"share above the several-site set's in {sum(mean(d, f'{bk}: share excluding zero') > S(d, 'anchor') for _, _, d in rows)} of 16")
    nb = min(rows, key=lambda r: mean(r[2], f"{bk}: radius over norm"))
    p(f"narrowest bootstrap set: {name[id(nb[2])]}, radius {fmt(mean(nb[2], f'{bk}: radius over norm'), 3)}, coverage "
      f"{fmt(mean(nb[2], f'{bk}: coverage'), 3)}; lowest bootstrap coverage {where(f'{bk}: coverage', min)}")
    cg = cells["core_K2L2_n150"]
    for b in (10, 50):
        v = [mean(dd, "bootstrap anchor: coverage") for dd in cg if dd["scaling_refits"] == b]
        p(f"PTB-XL core 2 2, 150, aligned bootstrap at B = {b}: {rng_text(v, 2)}")
    p(f"PTB-XL core 2 2, 150, aligned bootstrap at B = {B_BASE}: {fmt(mean(ex, f'{bk}: coverage'), 3)}")

    print("\nSection 5.5: across hospitals (alpha 0.20)")
    hs = {s: hospital_row(sites(s)) for s in SITES}
    allp = [m for s in SITES for m, _ in pair_means(sites(s)).values()]
    p(f"coverage {rng_text([h['cov'] for h in hs.values()])}; levels " + ", ".join(sorted({f"{f3(h['level'])} at N = {h['N']}" for h in hs.values()})))
    p(f"pairs at or above 0.80: {sum(m >= 0.80 for m in allp)} of {len(allp)}; lowest {fmt(min(allp), 3)}")
    p(f"radius over norm {rng_text([h['R'] for h in hs.values()])}; share {rng_text([h['Sh'] for h in hs.values()])}; "
      f"index share at most {fmt(max(h['Sh_index'] for h in hs.values()), 3)}; one-cohort {rng_text([h['one'] for h in hs.values()])}")
    p("share by setting: " + ", ".join(f"{label(s)} {f3(h['Sh'])}" for s, h in hs.items()))
    p(f"pair sd {rng_text([h['pair_sd'] for h in hs.values()])}; Monte Carlo sd {rng_text([h['mc_sd'] for h in hs.values()])}; "
      f"median pair {rng_text([h['median'] for h in hs.values()])}; lowest pair {rng_text([h['lowest'] for h in hs.values()])}")

    print("\nSection 6: recommendation and limitations")
    for K in (2, 4):
        p(f"simultaneous block sets at alpha / K, K = {K}: finite from N = {min(n for n in range(1, 1000) if level(ALPHA / K, n, C) <= 1)}")
    p(f"example share, PTB-XL core 2 2, 150: {f3(S(ex, 'anchor'))}")

    print("\nAppendix C: template alignment")
    p(f"scaled template coverage {rng_text(over('sites scaled template: coverage'))}")

    print("\nAppendix E: single records")
    dist = {a: np.array(rec[a]["test_block_distance"]) for a in ALIGNMENTS}
    order = np.argsort(rad["anchor"].mean(1), kind="stable")
    chosen = [int(order[r - 1]) for r in (60, 300, 540)]
    p(f"records at ranks 60, 300, 540 (0-based evaluation index): {chosen}")
    sep = [(i, b, a) for i in chosen for b in range(2) for a in ALIGNMENTS if norm[i, b] > rad[a][i, b]]
    for i, b, a in sep:
        p(f"set excludes zero: record {i} block {b + 1} {a}, norm {fmt(norm[i, b], 3)} against radius {fmt(rad[a][i, b], 3)}")
    p(f"combinations with the norm below the radius: {3 * 2 * 3 - len(sep)} of 18")
    p("test-cohort block distances inside the anchor set: "
      + ", ".join(f"{sum(int((dist['anchor'][:, i, b] <= rad['anchor'][i, b]).sum()) for b in range(2))} of 60" for i in chosen))


def main():
    fig1_coverage_per_cohort()
    fig2_width_separation()
    fig3_sensitivity_grid()
    fig4_record_separation()
    figE1_single_records()
    table_level()
    table_main()
    table_one_cohort()
    table_hospitals()
    table_template()
    table_hospital_pairs()
    table_supplement()
    print(f"Figures written to {FIGURES.name}/, tables to {RESULTS.name}/{TABLES.name}/")
    numbers()


if __name__ == "__main__":
    main()
