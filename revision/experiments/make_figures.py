"""All manuscript figures, drawn only from result files in revision/results (no typed values)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "manuscript" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.2})
W1, W2 = 3.4, 7.0
C = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#555555"]
SEVEN = ["Text", "Visual", "Audio", "Text+Visual", "Text+Audio", "Visual+Audio", "Text+Visual+Audio"]
SHORT = {"Text": "T", "Visual": "V", "Audio": "A", "Text+Visual": "T+V", "Text+Audio": "T+A",
         "Visual+Audio": "V+A", "Text+Visual+Audio": "T+V+A"}


def err(v, lo, hi):
    return np.abs(np.vstack([v - lo, hi - v]))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- protocols
def protocols():
    t = pd.read_csv(RES / "protocols.csv")
    off = pd.read_csv(RES / "official.csv").set_index("model")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.4), gridspec_kw={"width_ratios": [1.7, 1]})
    x = np.arange(len(SEVEN))
    for i, (p, lab) in enumerate([("random", "Random 5-fold"), ("plain", "Brand-disjoint (primary)"),
                                  ("strat", "Brand-disjoint, stratified"), ("lobo", "Leave-one-brand-out")]):
        d = t[(t.protocol == p) & (t.population == "all")].set_index("model").loc[SEVEN]
        a.bar(x + (i - 1.5) * 0.2, d.pooled_rho, 0.2, color=C[i], label=lab,
              yerr=err(d.pooled_rho, d.ci_low, d.ci_high), error_kw={"elinewidth": 0.6})
    a.set_xticks(x, [SHORT[m] for m in SEVEN])
    a.set_ylabel(r"Pooled Spearman $\rho$")
    a.set_ylim(0, 0.78)
    a.set_yticks(np.arange(0, 0.61, 0.1))
    a.legend(ncol=2, loc="upper left")
    a.set_title("(a) All 2,181 ads", loc="left")
    order = ["Lookup"] + SEVEN
    d = off.loc[order]
    y = np.arange(len(order))[::-1]
    b.errorbar(d.rho, y, xerr=err(d.rho, d.ci_low, d.ci_high), fmt="o", ms=3.5, color=C[4], elinewidth=0.8)
    b.errorbar(d.rho.iloc[:1], y[:1], xerr=err(d.rho, d.ci_low, d.ci_high)[:, :1], fmt="o", ms=3.5, color="#D55E00")
    b.set_yticks(y, ["Brand lookup"] + [SHORT[m] for m in SEVEN])
    b.set_xlim(0, 0.8)
    b.set_xlabel(r"Spearman $\rho$")
    b.set_title("(b) Official test split", loc="left")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_protocols")


# ---------------------------------------------------------------- between vs within
def decomposition():
    d = pd.read_csv(RES / "decomposition.csv")
    d = d[d.protocol == "plain"].set_index("model")
    rows = [(SHORT[m], d.loc[m].between_rho, d.loc[m].between_lo, d.loc[m].between_hi, d.loc[m].within_rho,
             d.loc[m].within_lo, d.loc[m].within_hi) for m in SEVEN]
    s = pd.concat([pd.read_csv(RES / f"{f}.csv") for f in ("a7_strong", "a7_finetune", "a7_combined")]).set_index("model")
    for m, lab in [("mpnet", "mpnet text"), ("DINOv2", "DINOv2"), ("VideoMAE", "VideoMAE"),
                   ("CLIP-concat8", "CLIP 8-frame"), ("CLIP-finetuned", "CLIP fine-tuned"),
                   ("AllBlocks", "Selected fusion"), ("Combined", "Combined")]:
        r = s.loc[m]
        rows.append((lab, r["between"], r.between_lo, r.between_hi, r["within"], r.within_lo, r.within_hi))
    r = pd.DataFrame(rows, columns=["m", "b", "bl", "bh", "w", "wl", "wh"])
    y = np.arange(len(r))[::-1].astype(float)
    y[:7] += 0.6
    fig, (a, b) = plt.subplots(1, 2, figsize=(W1, 3.0), sharey=True)
    a.errorbar(r.b, y, xerr=err(r.b, r.bl, r.bh), fmt="o", ms=3, color=C[0], elinewidth=0.8)
    b.errorbar(r.w, y, xerr=err(r.w, r.wl, r.wh), fmt="o", ms=3, color=C[1], elinewidth=0.8)
    for ax in (a, b):
        ax.axvline(0, color="0.6", lw=0.6, ls="--")
    a.set_yticks(y, r.m)
    a.set_xlim(-0.05, 0.75)
    b.set_xlim(-0.12, 0.12)
    b.set_xticks([-0.1, 0, 0.1])
    a.set_title("(a) Between-brand")
    b.set_title("(b) Within-brand")
    for ax in (a, b):
        ax.set_xlabel(r"Spearman $\rho$")
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig_decomposition")


# ---------------------------------------------------------------- subspace controls
def subspace():
    t = pd.read_csv(RES / "subspace.csv")
    full = t[t.basis == "full"].pooled_rho.iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(W1, 2.2), sharey=True)
    ks = [8, 16, 32, 64]
    for ax, side, title in zip(axes, ["in", "comp"], ["(a) Inside subspace", "(b) Complement"]):
        for i, (basis, lab, mk) in enumerate([("brand", "Brand-mean SVD", "o"), ("pca", "All-ad PCA", "s"),
                                              ("random", "Random (20 draws)", "^")]):
            d = t[(t.basis == basis) & (t.side == side)].set_index("k").loc[ks]
            ax.plot(range(4), d.pooled_rho, marker=mk, ms=3.5, color=C[i], label=lab)
        ax.axhline(full, color="0.4", lw=0.7, ls=":", label="All 512 dimensions")
        ax.axhline(0, color="0.7", lw=0.5)
        ax.set_xticks(range(4), ks)
        ax.set_xlabel("$k$")
        ax.set_title(title)
    axes[0].set_ylabel(r"Pooled Spearman $\rho$")
    axes[0].set_ylim(-0.1, 0.4)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.11))
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig_subspace")


# ---------------------------------------------------------------- power and upper bounds
def power():
    p = pd.read_csv(RES / "power_curves.csv")
    u = pd.read_csv(RES / "upper_bounds.csv")
    scen = [("min_denominator_ge5", "Min. denominator"), ("mixed_imputed", "Mixed"), ("fixed_6", "$n=6$"),
            ("fixed_7", "$n=7$"), ("fixed_10", "$n=10$"), ("fixed_20", "$n=20$")]
    cols = ["#000000", "#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.5), gridspec_kw={"width_ratios": [1, 1.15]})
    base = p[(p.rater_model == "binomial") & (p.kappa_used == "kappa")]
    for (s, lab), c in zip(scen, cols):
        d = base[(base.n_scenario == s) & (base.rho_L <= 0.4001)]
        a.plot(d.rho_L, d.power, color=c, label=lab)
    a.axhline(0.8, color="0.5", lw=0.6, ls="--")
    a.axhline(0.025, color="0.5", lw=0.6, ls=":")
    a.set_xlabel(r"Latent within-brand Spearman $\rho_L$")
    a.set_ylabel(r"Power (one-sided $\alpha=2.5\%$)")
    a.set_title("(a) Power", loc="left")
    a.legend(loc="lower right")
    models = [("Visual", "V"), ("Text+Visual", "T+V"), ("Text", "T"), ("AllBlocks", "Selected fusion"),
              ("Combined", "Combined")]
    e = u[u.statistic == "ensemble"]
    for i, (m, lab) in enumerate(models):
        d = e[e.model == m]["upper_bound_rho_L_one_sided_97.5"]
        head = e[(e.model == m) & (e.n_scenario == "min_denominator_ge5") & (e.rater_model == "binomial")
                 & (e.kappa_used == "kappa")]["upper_bound_rho_L_one_sided_97.5"].iloc[0]
        y = len(models) - 1 - i
        b.plot([d.min(), d.max()], [y, y], color="0.6", lw=3, solid_capstyle="butt",
               label="Range over scenarios" if i == 0 else None)
        b.plot(head, y, "o", color="#000000", ms=4, label="Headline scenario" if i == 0 else None)
    b.set_yticks(range(len(models)), [m[1] for m in models][::-1])
    b.set_xlim(0, 0.3)
    b.set_ylim(-0.6, len(models) + 0.5)
    b.set_xlabel(r"One-sided 97.5% upper bound on $\rho_L$")
    b.set_title("(b) Upper bounds", loc="left")
    b.legend(loc="upper right", ncol=2)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_power_bounds")


protocols(); decomposition(); subspace(); power()
print(sorted(f.name for f in OUT.glob("*.pdf")))
