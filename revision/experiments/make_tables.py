"""Write every manuscript table from result files (no hand-typed values)."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "manuscript" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
SEVEN = ["Text", "Visual", "Audio", "Text+Visual", "Text+Audio", "Visual+Audio", "Text+Visual+Audio"]
SHORT = {"Text": "T", "Visual": "V", "Audio": "A", "Text+Visual": "T+V", "Text+Audio": "T+A",
         "Visual+Audio": "V+A", "Text+Visual+Audio": "T+V+A"}


def read(name):
    return pd.read_csv(RES / f"{name}.csv")


def f(x, d=3):
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$")


def iv(lo, hi, d=3):
    return f"[{f(lo, d)}, {f(hi, d)}]"


def pv(p):
    return "$<$0.001" if p < 0.0005 else f(p)


def table(name, caption, label, spec, head, rows, wide=False, note=None, size="\\footnotesize", sep=4):
    env = "table*" if wide else "table"
    body = "\n".join(r if r.startswith("\\") else r + r" \\" for r in rows)
    foot = f"\n\\par\\vspace{{2pt}}\\parbox{{\\linewidth}}{{\\footnotesize {note}}}" if note else ""
    tex = (f"\\begin{{{env}}}[!t]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n{size}\n"
           f"\\setlength{{\\tabcolsep}}{{{sep}pt}}\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n"
           f"{body}\n\\bottomrule\n\\end{{tabular}}{foot}\n\\end{{{env}}}\n")
    (OUT / f"{name}.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------- 1 protocols
p = read("protocols")
inf = read("inflation")
rows = []
for m in SEVEN:
    g = p[(p.population == "all") & (p.model == m)].set_index("protocol")
    d = inf[(inf.comparison == "random - plain") & (inf.model == m) & (inf.population == "all")].iloc[0]
    rows.append(" & ".join([SHORT[m], f(g.loc["random"].pooled_rho),
                            f(g.loc["plain"].pooled_rho) + " " + iv(g.loc["plain"].ci_low, g.loc["plain"].ci_high),
                            f(g.loc["strat"].pooled_rho), f(g.loc["lobo"].pooled_rho),
                            f(d["diff"]) + " " + iv(d.ci_low, d.ci_high)]))
g = p[(p.population == "all") & (p.model == "Lookup")].set_index("protocol")
rows.append("\\midrule")
rows.append(f"Brand lookup & {f(g.loc['random'].pooled_rho)} & \\multicolumn{{3}}{{c}}{{no training score exists for an unseen brand}} & --")
table("t_protocols", "Pooled Spearman correlation under four evaluation protocols (ridge, all 2,181 ads). "
      "Brackets are 95\\% brand-bootstrap intervals.", "tab:protocols", "lccccc",
      "Model & Random & Brand-disjoint (primary) & Stratified & LOBO & Random $-$ primary", rows, wide=True,
      note="T, V, A: text, visual, audio. Random, primary and stratified: 5-fold, mean of 20 seeds. LOBO: leave one "
           "brand out (263 folds, deterministic). Stratified folds use each brand's mean recall and are therefore "
           "target-informed.")

# ---------------------------------------------------------------- 2 metric details
rows = []
for m in SEVEN:
    r = p[(p.protocol == "plain") & (p.population == "all") & (p.model == m)].iloc[0]
    s = p[(p.protocol == "plain") & (p.population == "ge5") & (p.model == m)].iloc[0]
    rows.append(" & ".join([SHORT[m], f(r.pooled_rho) + " (" + f(r.pooled_sd_seeds) + ")",
                            f(r.foldmean_rho) + " (" + f(r.foldmean_sd) + ")", f(s.pooled_rho), f(r.pearson),
                            f(r.kendall), f(r.rmse), f(r.r2)]))
table("t_metrics", "Primary protocol: alternative aggregations and metrics. Parentheses are standard deviations over "
      "the 20 seeds.", "tab:metrics", "lccccccc",
      "Model & Pooled $\\rho$ & Fold-mean $\\rho$ & Pooled $\\rho$, brands $\\geq$5 & Pearson & Kendall & RMSE & $R^2$",
      rows, wide=True)

# ---------------------------------------------------------------- 3 official split
o = read("official").set_index("model")
rows = []
for m in ["Lookup", "Lookup-EB"] + SEVEN:
    r = o.loc[m]
    name = {"Lookup": "Brand lookup", "Lookup-EB": "Brand lookup, shrunk"}.get(m, SHORT.get(m))
    diff = "--" if m == "Lookup" else f(r.diff_vs_lookup) + " " + iv(r.diff_ci_low, r.diff_ci_high)
    rows.append(f"{name} & {f(r.rho)} {iv(r.ci_low, r.ci_high)} & {diff} & {f(r.rmse)}")
table("t_official", "Official test split (219 ads, 115 brands). Intervals are 95\\% brand-bootstrap intervals; the "
      "difference is paired with brand lookup.", "tab:official", "lccc",
      "Model & Spearman $\\rho$ & $\\rho - \\rho_{\\mathrm{lookup}}$ & RMSE", rows, sep=2.5, size="\\scriptsize")

# ---------------------------------------------------------------- 4 paired tests
t = read("paired_tests")
rows = []
for r in t[t.predeclared].to_dict("records"):
    rows.append(f"{SHORT[r['a']]} $-$ {SHORT[r['b']]} & {f(r['diff'])} {iv(r['ci95_low'], r['ci95_high'])} & "
                f"{pv(r['p_holm4'])} & {pv(r['p_holm21'])} & {'yes' if r['equivalent_tost_0.02'] else 'no'}")
table("t_paired", "Pre-specified paired comparisons (primary protocol). $p$-values are Holm-adjusted over the four "
      "tests shown, and over all 21 modality pairs.", "tab:paired", "lcccc",
      "Comparison & $\\Delta\\rho$ [95\\% CI] & $p_{4}$ & $p_{21}$ & Equiv.", rows, sep=3,
      note="Equiv.: 90\\% interval inside $\\pm$0.02 (two one-sided tests).", size="\\scriptsize")

# ---------------------------------------------------------------- 5 representations
dec = read("decomposition")
dec = dec[dec.protocol == "plain"].set_index("model")
st = pd.concat([read("a7_strong"), read("a7_finetune"), read("a7_combined")]).set_index("model")
wm = read("within_multiplicity").set_index("model")
pw = read("pairwise").set_index("model")
pp = p[(p.protocol == "plain") & (p.population == "all")].set_index("model")


def reprow(name, key, pooled, between, bl, bh, within, wl, wh, holm):
    a = pw.loc[key]
    return (f"{name} & {f(pooled)} & {f(between)} {iv(bl, bh, 2)} & {f(within)} {iv(wl, wh)} & {pv(holm)} & "
            f"{f(a.accuracy)} {iv(a.ci_low, a.ci_high, 2)}")


rows = []
for m in SEVEN:
    r = dec.loc[m]
    rows.append(reprow(SHORT[m], m, pp.loc[m].pooled_rho, r.between_rho, r.between_lo, r.between_hi,
                       r.within_rho, r.within_lo, r.within_hi, wm.loc[f"seven.{m}"].p_holm))
rows.append("\\midrule")
for m, lab, prefix in [("mpnet", "mpnet text", "a7_strong"), ("DINOv2", "DINOv2", "a7_strong"),
                       ("VideoMAE", "VideoMAE", "a7_strong"), ("VideoMAE-4clip", "VideoMAE, 4 clips concatenated", "a7_strong"),
                       ("CLIP-concat8", "CLIP, 8 frames concatenated", "a7_strong"),
                       ("CLIP-frozen-init", "CLIP frozen (5 seeds)", "a7_finetune"),
                       ("CLIP-finetuned", "CLIP fine-tuned", "a7_finetune"),
                       ("AllBlocks", "Selected fusion", "a7_strong"), ("Combined", "Combined", "a7_combined")]:
    r = st.loc[m]
    rows.append(reprow(lab, m, r.pooled_rho, r["between"], r.between_lo, r.between_hi, r["within"], r.within_lo,
                       r.within_hi, wm.loc[f"{prefix}.{m}"].p_holm))
table("t_representations", "Between-brand and within-brand ranking by representation (primary protocol; 128 brands "
      "with at least five ads).", "tab:representations", "lccccc",
      "Representation & Pooled $\\rho$ & Between $\\rho$ [95\\% CI] & Within $\\rho$ [95\\% CI] & Holm $p$ & "
      "Pairwise accuracy", rows, wide=True,
      note="Holm $p$: one-sided within-brand permutation $p$, adjusted over all 32 within-brand tests in this study. "
           "Pairwise accuracy: 9,797 within-brand pairs whose recall differs by at least 0.28. Fine-tuned, frozen "
           "(5 seeds) and Combined use seeds 1001--1005; all others 20 seeds.")

# ---------------------------------------------------------------- 6 nonlinear
n = read("a8_nonlinear")
n["head"], n["rep"] = zip(*n.model.str.split("|"))
reps = ["Text", "Visual", "Concat8", "Text+Visual"]
rows = []
for h, lab in [("Ridge", "Ridge"), ("LightGBM", "LightGBM"), ("MLP", "MLP (squared error)"), ("RankNet", "RankNet")]:
    g = n[n["head"] == h].set_index("rep").loc[reps]
    rows.append(lab + " & " + " & ".join(f"{f(r.pooled_rho)} / {f(r['within'])}" for _, r in g.iterrows()))
table("t_nonlinear", "Prediction heads under the primary protocol: pooled / within-brand Spearman (seeds "
      "1001--1005).", "tab:nonlinear", "lcccc", "Head & Text & Visual & 8 frames & Text+Visual", rows, sep=2.2,
      size="\\scriptsize")

# ---------------------------------------------------------------- 7 probes
b = read("brand_probe")
names = {"Visual CLIP": "OpenCLIP", "CLAP audio": "CLAP", "Text raw (TF-IDF)": "TF-IDF, raw",
         "Text masked (TF-IDF)": "TF-IDF, masked", "mpnet raw": "mpnet, raw", "mpnet masked": "mpnet, masked"}
rows = [f"{names.get(r.representation, r.representation)} & {f(r.top1)} & "
        f"{'--' if np.isnan(r.top5) else f(r.top5)} & {f(r.balanced)}" for r in b.itertuples()]
table("t_probe", "Linear probes predicting brand identity (1,837 ads, 128 brands; folds grouped by YouTube "
      "identifier).", "tab:probe", "lccc", "Representation & Top-1 & Top-5 & Balanced", rows)

# ---------------------------------------------------------------- 8 sensitivity
rows = []
for name, file in [("No brand masking", "extra_mask_none"), ("Exact-string masking", "extra_mask_exact")]:
    e = read(file).set_index("model")
    for m in ["Text", "Text+Visual"]:
        r = e.loc[m]
        rows.append(f"{name} & {SHORT[m]} & {f(r.pooled_rho)} & {f(r['between'])} & {f(r['within'])}")
for m in ["Text", "Text+Visual"]:
    r = dec.loc[m]
    rows.append(f"Alias masking (primary) & {SHORT[m]} & {f(pp.loc[m].pooled_rho)} & {f(r.between_rho)} & {f(r.within_rho)}")
rows.append("\\midrule")
led = read("ledger").set_index("id")
for m in ["Text", "Visual", "Text+Visual"]:
    rows.append(f"Near-duplicate brands grouped & {SHORT[m]} & {f(led.loc[f'A9.dedup95.{m}.pooled'].value)} & -- & --")
rows.append("\\midrule")
ex = read("extra_pooling").set_index("model")
for m, lab, mod in [("Mean", "Mean pooling", "V"), ("Concat8", "8 frames concatenated", "V"),
                    ("MeanSD", "Mean and SD pooling", "V"), ("Text+Concat8", "8 frames concatenated", "T+V"),
                    ("Text+MeanSD", "Mean and SD pooling", "T+V"), ("Metadata-only", "Metadata only", "--")]:
    r = ex.loc[m]
    rows.append(f"{lab} & {mod} & {f(r.pooled_rho)} & {f(r['between'])} & {f(r['within'])}")
rows.append("\\midrule")
ip = read("industry_prior").iloc[0]
rows.append(f"Industry-mean prior & -- & {f(ip.rho)} & {f(ip['between'])} & {f(ip['within'])}")
table("t_sensitivity", "Sensitivity analyses under the primary protocol.", "tab:sensitivity", "llccc",
      "Variant & Input & Pooled & Between & Within", rows, sep=3, size="\\scriptsize")

# ---------------------------------------------------------------- 9 ICC
ic = read("icc")
labels = {"ANOVA (method of moments)": "One-way ANOVA", "ML random intercept": "Random intercept, ML",
          "REML random intercept": "Random intercept, REML",
          "REML random intercept + industry fixed effects": "REML, industry fixed effects",
          "ANOVA on industry-demeaned recall (ad-level industry)": "ANOVA, industry mean removed (ad)",
          "ANOVA on industry-demeaned recall (brand-level industry)": "ANOVA, industry mean removed (brand)",
          "ANOVA official train only": "ANOVA, official training ads"}
rows = []
for r in ic.to_dict("records"):
    if r["estimator"] in labels:
        ci_ = "--" if np.isnan(r["ci_low"]) else iv(r["ci_low"], r["ci_high"])
        rows.append(f"{labels[r['estimator']]} & {f(r['icc'])} & {ci_}")
table("t_icc", "Intraclass correlation of observed recall by brand (2,181 ads, 263 brands).", "tab:icc", "lcc",
      "Estimator & ICC(1) & 95\\% CI", rows, size="\\scriptsize", sep=3)

# ---------------------------------------------------------------- 10 measurement scenarios
ns = read("noise_scenarios")
ns = ns[ns.design_effect == 1].set_index("n_scenario")
fit = read("hierarchical_fit").set_index("n_scenario")
sh = read("split_half_implied").set_index("n_scenario")
ce = read("ceilings_simulated")
ce = ce[ce.rater_model == "binomial"].set_index("n_scenario")
ub = read("upper_bounds")
ub = ub[(ub.statistic == "ensemble") & (ub.kappa_used == "kappa")]
rows = []
for s, lab in [("min_denominator_ge5", "Smallest $n\\geq5$ (headline)"), ("mixed_imputed", "Mixed, imputed"),
               ("fixed_6", "$n=6$"), ("fixed_7", "$n=7$"), ("fixed_10", "$n=10$"), ("fixed_20", "$n=20$")]:
    u = ub[(ub.n_scenario == s) & (ub.rater_model == "binomial")].set_index("model")
    rows.append(" & ".join([lab, f(ns.loc[s].mean_n, 1), f(ns.loc[s].noise_share_within, 2), f(fit.loc[s].latent_icc, 2),
                            f(sh.loc[s].split_half_spearman, 2), f(ce.loc[s].spearman_ceiling_within, 2),
                            f(u.loc["Text+Visual"].mde_80, 2),
                            f(u.loc["Visual"]["upper_bound_rho_L_one_sided_97.5"], 2),
                            f(u.loc["Text+Visual"]["upper_bound_rho_L_one_sided_97.5"], 2),
                            f(u.loc["Text"]["upper_bound_rho_L_one_sided_97.5"], 2)]))
table("t_scenarios", "What the measurement model implies under each assumption about the unpublished number of "
      "raters $n$ (independent binomial raters).", "tab:scenarios", "lccccccccc",
      "Assumption & Mean $n$ & Noise share & Latent ICC & Split-half $\\rho$ & Within ceiling & 80\\% power at & "
      "UB V & UB T+V & UB T", rows, wide=True,
      note="Noise share: share of within-brand score variance due to binomial sampling (moment estimator). Split-half "
           "$\\rho$: implied correlation between two random halves of the raters. Within ceiling: simulated "
           "within-brand Spearman of the true latent score. 80\\% power at: smallest latent within-brand $\\rho_L$ "
           "detected with 80\\% power. UB: one-sided 97.5\\% upper bound on $\\rho_L$ for the given model, using the prediction averaged over seeds.")
print(sorted(x.name for x in OUT.glob("*.tex")))
