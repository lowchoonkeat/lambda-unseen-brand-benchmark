"""Appendix tables (A-G), written from result files only. Output: manuscript/tables/t_app_*.tex."""
import glob
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "manuscript" / "tables"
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


def pc(x, d=0):
    return f"{100 * x:.{d}f}"


def thousands(n):
    return f"{int(n):,}".replace(",", "{,}")


def write(name, caption, label, spec, head, rows, wide=True, note=None, size="\\scriptsize", sep=3, head2=None):
    env = "table*" if wide else "table"
    body = "\n".join(r if r.startswith("\\") else r + r" \\" for r in rows)
    foot = f"\n\\par\\vspace{{2pt}}\\parbox{{\\linewidth}}{{\\scriptsize {note}}}" if note else ""
    h = head + r" \\" + (("\n" + head2 + r" \\") if head2 else "")
    tex = (f"\\begin{{{env}}}[!t]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n{size}\n"
           f"\\setlength{{\\tabcolsep}}{{{sep}pt}}\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n{h}\n\\midrule\n"
           f"{body}\n\\bottomrule\n\\end{{tabular}}{foot}\n\\end{{{env}}}\n")
    (OUT / f"{name}.tex").write_text(tex, encoding="utf-8")


def blocks(rows, n):
    """Split a list of row-cell-lists into n side-by-side blocks, padded."""
    per = -(-len(rows) // n)
    cols = len(rows[0])
    out = []
    for i in range(per):
        cells = []
        for b in range(n):
            j = b * per + i
            cells += rows[j] if j < len(rows) else [""] * cols
        out.append(" & ".join(cells))
    return out


# ------------------------------------------------------------------ A evidence map
ver = read("verification")
facts = read("data_facts").set_index("fact").value
pr = read("protocols")
inf = read("inflation")
dec = read("decomposition")
icc = read("icc").iloc[0]
off = read("official").set_index("model")
pt = read("paired_tests").set_index(["a", "b"])
wm = read("within_multiplicity").set_index("model")
ub = read("upper_bounds")
bc = read("bound_calibration")
ndup = read("near_duplicates").set_index("threshold").loc[0.95]
probe = read("brand_probe")
mi = json.loads((RES / "measurement_info.json").read_text())
svc = read("subspace_vs_controls")


def outcome(groups, extra=""):
    g = ver[ver.finding.str.match(r"^(" + "|".join(str(x) for x in groups) + r") ")]
    ok = int(g["pass"].sum())
    n = len(g)
    bad = g[~g["pass"]]
    s = f"{ok} of {n} comparisons within tolerance"
    if len(bad):
        s += "; outside: " + "; ".join(f"{q} ({f(r_, 3)} against {f(c_, 3)})" for q, r_, c_ in
                                       zip(bad.quantity, bad.reported, bad.recomputed))
    return s + extra


def sel(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df.iloc[0]


p_all = lambda prot, m: pr[(pr.protocol == prot) & (pr.model == m) & (pr.population == "all")].iloc[0]
d_ri = sel(inf, comparison="random - plain", model="Text+Visual", population="all")
dc = dec[(dec.protocol == "plain") & (dec.model == "Text+Visual")].iloc[0]
tvv, tvt = pt.loc[("Text+Visual", "Visual")], pt.loc[("Text+Visual", "Text")]
mp = wm.loc["a7_strong.mpnet"]
best = read("a7_combined").iloc[0]
head = ub[(ub.model == "Text+Visual") & (ub.statistic == "ensemble") & (ub.n_scenario == "min_denominator_ge5")
          & (ub.rater_model == "binomial") & (ub.kappa_used == "kappa")].iloc[0]
tvu = ub[(ub.model == "Text+Visual") & (ub.statistic == "ensemble")]["upper_bound_rho_L_one_sided_97.5"]
m_cov = bc[(bc.check == "2_coverage_matched") & (bc.rho_L > 0)]
w_cov = bc[(bc.check == "3_coverage_headline_bound") & (bc.rho_L > 0)]
pca16 = svc[(svc.k == 16) & (svc.side == "in") & (svc.control == "pca")].iloc[0]
pca64 = svc[(svc.k == 64) & (svc.side == "in") & (svc.control == "pca")].iloc[0]
ids = {r_.quantity: r_ for r_ in ver.itertuples()}
iv_plain = iv
iv = lambda lo, hi, d=3: "\\mbox{" + iv_plain(lo, hi, d) + "}"
fm = lambda x: f"{x:.3f}"
rows = [
    [f"{int(facts['test_ads_shared_brand'])} of {int(facts['analysed_test'])} official test ads share a brand with the training ads "
     f"({int(facts['analysed_ads'])} ads, {int(facts['brands'])} brands)",
     "Sec. IV-A, Table~\\ref{tab:official}", "data\\_facts.csv", "facts.py",
     "Recount from the raw metadata with an independent brand key. " + outcome([1, 2])],
    [f"Brand lookup on the official split: $\\rho = {f(off.loc['Lookup', 'rho'])}$ {iv(off.loc['Lookup', 'ci_low'], off.loc['Lookup', 'ci_high'])}",
     "Table~\\ref{tab:official}", "official.csv", "analyze\\_protocols.py", "Recomputed from the raw data. " + outcome([3])],
    [f"T+V ridge: random {f(p_all('random', 'Text+Visual').pooled_rho)}, brand-disjoint {f(p_all('plain', 'Text+Visual').pooled_rho)}, "
     f"difference {f(d_ri['diff'])} {iv(d_ri.ci_low, d_ri.ci_high)}",
     "Table~\\ref{tab:protocols}, Fig.~\\ref{fig:protocols}", "protocols.csv, inflation.csv", "run\\_protocols.py, analyze\\_protocols.py",
     "Pooled values for four protocols recomputed; no brand appears in two folds in any plain, stratified or LOBO split; "
     "brand-bootstrap intervals recomputed with own code and seed. " + outcome([4, 5, 7])],
    [f"Between-brand $\\rho = {f(dc.between_rho)}$, within-brand \\mbox{{$\\rho = {fm(dc.within_rho)}$}} {iv(dc.within_lo, dc.within_hi)}",
     "Table~\\ref{tab:representations}, Fig.~\\ref{fig:decomposition}", "decomposition.csv", "analyze\\_protocols.py",
     "Both statistics recomputed (ad-count-weighted within-brand mean). " + outcome([6])],
    [f"T+V against V: {f(tvv['diff'])} {iv(tvv.ci95_low, tvv.ci95_high)}; against T: {f(tvt['diff'])} {iv(tvt.ci95_low, tvt.ci95_high)}",
     "Table~\\ref{tab:paired}", "paired\\_tests.csv", "analyze\\_protocols.py", "Interval ends recomputed by an independent paired bootstrap (in the bootstrap group above)."],
    [f"Largest within-brand value, masked sentence embeddings: {f(mp.within)}, $p = {f(mp.p)}$, Holm $p = {f(mp.p_holm, 2)}$ (32 tests)",
     "Table~\\ref{tab:representations}, App.~\\ref{app:tests}", "within\\_multiplicity.csv", "within\\_multiplicity.py",
     "All 32 permutation tests and the Holm step redone with own code ($10^4$ permutations). " + outcome([11])],
    [f"Stronger encoders, fine-tuning and tuned heads: best pooled value {f(best.pooled_rho)} (combined); no within-brand value survives Holm correction",
     "Tables~\\ref{tab:representations}, \\ref{tab:nonlinear}", "a7\\_*.csv, a8\\_nonlinear.csv", "run\\_strong.py, finetune\\_clip.py, nonlinear.py",
     "Pooled values of seven models recomputed from saved predictions. " + outcome([10])],
    [f"Brand-level share of recall variance: ICC(1) $= {f(icc.icc)}$, $F = {f(icc.F, 2)}$, $k_0 = {f(icc.k0, 2)}$",
     "Table~\\ref{tab:icc}", "icc.csv", "icc.py", "ANOVA quantities recomputed. " + outcome([8])],
    [f"Brand-mean subspace against all-ad PCA subspace (inside, $k=16$): {f(pca16.brand_minus_control)} {iv(pca16.ci_low, pca16.ci_high)}; "
     f"$k=64$: {f(pca64.brand_minus_control)} {iv(pca64.ci_low, pca64.ci_high)}",
     "Fig.~\\ref{fig:subspace}, App.~\\ref{app:subspace}", "subspace.csv, subspace\\_vs\\_controls.csv", "subspace.py",
     "No independent check; the ridge implementation is checked against library code in sanity\\_checks.csv."],
    [f"{int(mi['count_not_6_or_7'])} ads have recall values impossible for six or seven raters; {int(mi['n_unique_values'])} distinct values",
     "Sec. V-A, App.~\\ref{app:data}", "measurement\\_info.json, recall\\_values.csv", "psychometrics.py", "Recount from the raw data. " + outcome([9])],
    [f"Upper bound for the latent within-brand correlation of T+V: {f(head['upper_bound_rho_L_one_sided_97.5'], 2)} "
     f"(headline), {f(tvu.min(), 2)}--{f(tvu.max(), 2)} over scenarios",
     "Table~\\ref{tab:scenarios}, Fig.~\\ref{fig:power}, App.~\\ref{app:meas}", "upper\\_bounds.csv, bound\\_calibration.csv", "psychometrics.py, bound\\_calibration.py",
     f"Threshold and bound reproduced by an independent CPU simulation. {outcome([13])}. Calibration: coverage {f(m_cov.value.min())}--{f(m_cov.value.max())} "
     f"under the assumed model, down to {f(w_cov.value.min())} if the assumptions fail."],
    [f"Near-duplicates: {int(ndup.pairs)} pairs, {pc(ndup.ads_with_cross_fold_duplicate_plain, 2)}\\% of ads have a duplicate in another fold",
     "Table~\\ref{tab:sensitivity}", "near\\_duplicates.csv, near\\_duplicate\\_pairs.csv", "diagnostics.py",
     "Cross-fold share recomputed from the pair file; the similarity search itself is script output only. " + outcome([12])],
    [f"Brand identity from the representations: top-1 accuracy {f(probe[probe.representation.str.contains('CLIP')].top1.iloc[0])} (CLIP) against "
     f"{f(probe[probe.representation.str.contains('Majority')].top1.iloc[0])} (majority class)",
     "Table~\\ref{tab:probe}", "brand\\_probe.csv", "diagnostics.py", "Script output only."],
]
write("t_app_evidence", "Evidence map: each main finding, where it is shown, the file and script behind it, and the check it has had "
      "(\\texttt{verify\\_findings.py}, results in \\texttt{verification.csv}).", "tab:evidence",
      "p{4.8cm}p{2.5cm}>{\\raggedright\\arraybackslash}p{2.4cm}>{\\raggedright\\arraybackslash}p{2.2cm}p{4.5cm}", "Finding & Shown in & Result file & Script & Check and outcome",
      [(" & ".join(r_)).replace("\\_", "\\_\\allowbreak ") for r_ in rows], size="\\scriptsize\\nohyph ", note="The checks use only the raw metadata and the saved out-of-fold predictions. Tolerances are $10^{-4}$ for "
      "correlations, 0 for counts, 0.015 for bootstrap interval ends, 0.01 for permutation $p$ and 0.10 for Holm-adjusted $p$.")

iv = iv_plain

# ------------------------------------------------------------------ B data and folds
fs = read("fold_summary")
rows = [["Ads in the raw release (train + test)", f"{thousands(facts['raw_train_rows'])} + {thousands(facts['raw_test_rows'])} = {thousands(facts['raw_total'])}", ""],
        ["Removed: two ads with corrupted audio streams (IDs 253, 1128)", "2", ""],
        ["Analysed ads (train / test)", f"{thousands(facts['analysed_ads'])} ({thousands(facts['analysed_train'])} / {thousands(facts['analysed_test'])})",
         f"{int(facts['brands'])} ({int(facts['train_brands'])} / {int(facts['test_brands'])})"],
        ["Brands with at least five ads", thousands(facts["ads_ge5"]), f"{int(facts['brands_ge5'])}"],
        ["Brands with fewer than five ads", thousands(facts["ads_lt5"]), f"{int(facts['brands_lt5'])}"],
        ["Largest brand", f"{int(facts['largest_brand_ads'])}", "1"]]
left = ("\\begin{tabular}{p{5.2cm}rr}\n\\toprule\nSample & Ads & Brands \\\\\n\\midrule\n" +
        "\n".join(" & ".join(r_) + r" \\" for r_ in rows) + "\n\\bottomrule\n\\end{tabular}")
fr = []
for r_ in fs.itertuples():
    fr.append(f"{r_.protocol} & {r_.seeds} & {r_.folds_per_seed} & {r_.ads_min}--{r_.ads_max} & {r_.brands_min}--{r_.brands_max}")
right = ("\\begin{tabular}{p{3.6cm}rrrr}\n\\toprule\nProtocol & Seeds & Folds & Ads per fold & Brands per fold \\\\\n\\midrule\n" +
         "\n".join(x + r" \\" for x in fr) + "\n\\bottomrule\n\\end{tabular}")
tex = ("\\begin{table*}[!t]\n\\centering\n\\caption{Sample derivation (left) and fold sizes by protocol (right; range over all folds and "
       "seeds).}\n\\label{tab:data}\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n" + left + "\\hfill\n" + right + "\n\\end{table*}\n")
(OUT / "t_app_data.tex").write_text(tex, encoding="utf-8")

rv = read("recall_values")
cells = [[f(r_.value, 2), thousands(r_.count), str(int(r_.smallest_n_ge5))] for r_ in rv.itertuples()]
rows = blocks(cells, 5)
write("t_app_values", "The 29 distinct recall values, the number of ads at each, and the smallest rater count $n \\geq 5$ compatible "
      "with the value (used in the headline scenario).", "tab:values", "rrr|rrr|rrr|rrr|rrr",
      " & ".join(["Value & Ads & $n$"] * 5), rows,
      note="Values 0.00 and 1.00 are compatible with any $n$; the smallest $n \\geq 5$ is then 5. Values compatible with neither six nor seven raters "
           f"cover {int(mi['count_not_6_or_7'])} ads.")

# ------------------------------------------------------------------ C tuning
WV, WA = [0.25, 0.5, 1.0, 2.0, 4.0], [0.1, 0.25, 0.5, 1.0, 2.0]


def hp(prefix):
    fs_ = sorted(glob.glob(str(RES / "preds" / f"{prefix}__plain__*.hp.csv")))
    return pd.concat([pd.read_csv(x) for x in fs_], ignore_index=True)


ALPH = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]
h7 = hp("seven")
rows = []
for m in SEVEN:
    g = h7[h7.model == m]
    al = g.alpha
    r_ = [SHORT[m], str(len(g)), pc((al == ALPH[0]).mean()), pc((al == ALPH[-1]).mean()), f"{al.median():g}"]
    wc = []
    for col, grid in (("w_clip", WV), ("w_clap", WA)):
        if m in ("Text+Visual", "Text+Visual+Audio") and col == "w_clip" or m in ("Text+Audio", "Visual+Audio", "Text+Visual+Audio") and col == "w_clap":
            wc.append(f"{col[2:]} {pc((g[col] == grid[0]).mean())} / {pc((g[col] == grid[-1]).mean())}")
    r_.append("; ".join(wc) if wc else "--")
    rows.append(" & ".join(r_))
hs = hp("strong")
rows.append("\\midrule")
for m in ["VideoMAE", "VideoMAE-4clip", "mpnet", "DINOv2", "CLIP-concat8", "AllBlocks"]:
    g = hs[hs.model == m]
    al = g.alpha
    extra = "--"
    if m == "AllBlocks":
        wcols = [c for c in g.columns if c.startswith("w_")]
        extra = f"{g[wcols].notna().sum(1).median():g} of 6 blocks (median)"
    rows.append(" & ".join([m, str(len(g)), pc((al == ALPH[0]).mean()), pc((al == ALPH[-1]).mean()), f"{al.median():g}", extra]))
write("t_app_tuning1", "Ridge-type models: grid searched and how often the selected setting lay on the edge of the grid "
      "(shares of all outer-fold selections, per cent).", "tab:tuning1", "lrrrrl",
      "Model & Selections & $\\alpha = 0.01$ & $\\alpha = 1000$ & Median $\\alpha$ & Fusion weight: lowest / highest",
      rows, note="Penalty grid: 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000. Weight grids: visual 0.25, 0.5, 1, 2, 4; audio 0.1, 0.25, 0.5, 1, 2 "
           "(text weight fixed at 1). AllBlocks chooses among all 63 non-empty subsets of six blocks (TF-IDF, mpnet, CLIP, DINOv2, VideoMAE, CLAP). "
           "Selections: 20 seeds $\\times$ 5 folds.")

head_edges = []
nl = hp("nonlinear")
ft = hp("finetune")
rows = []
for head, grid, kind in [("Ridge", "11 penalties as above", "ridge"), ("LightGBM", "leaves \\{7, 31\\} $\\times$ min. child \\{10, 50\\} $\\times$ 12 round counts (50--600)", "gbm"),
                         ("MLP", "hidden \\{64, 256\\} $\\times$ weight decay \\{0.01, 0.1\\} $\\times$ 30 epoch checkpoints (5--150)", "mlp"),
                         ("RankNet", "as MLP, pairwise logistic loss", "mlp")]:
    g = nl[nl.model.str.startswith(head + "|")]
    ci_ = g.config_index.to_numpy()
    if kind == "ridge":
        lo, hi, other = (ci_ == 0).mean(), (ci_ == 10).mean(), "--"
    elif kind == "gbm":
        r_ = ci_ % 12
        lo, hi = (r_ == 0).mean(), (r_ == 11).mean()
        other = f"31 leaves: {pc((ci_ // 12 // 2 == 1).mean())}\\%; child 50: {pc((ci_ // 12 % 2 == 1).mean())}\\%"
    else:
        e = ci_ % 30
        lo, hi = (e == 0).mean(), (e == 29).mean()
        other = f"256 hidden: {pc((ci_ // 30 // 2 == 1).mean())}\\%; decay 0.1: {pc((ci_ // 30 % 2 == 1).mean())}\\%"
    head_edges.append((head, lo, hi))
    rows.append(" & ".join([head, grid, str(len(g)), pc(lo), pc(hi), other]))
rows.append(" & ".join(["CLIP fine-tuning", "blocks/learning rate \\{1/$10^{-5}$, 2/$3\\times10^{-6}$\\} $\\times$ epochs 0--8", str(len(ft)),
                        pc((ft.epochs == 0).mean()), pc((ft.epochs == 8).mean()), f"two blocks: {pc((ft.n_blocks == 2).mean())}\\%"]))
write("t_app_tuning2", "Non-linear heads and fine-tuning: grid searched and edge selections (per cent of all selections; "
      "lower and upper edge are the smallest and largest value of the last grid factor).", "tab:tuning2", "lp{6.6cm}rrrl",
      "Head & Grid & Selections & Lower edge & Upper edge & Other settings", rows,
      note="Heads: four inputs (T, V, eight-frame concatenation, T+V) $\\times$ 5 seeds $\\times$ 5 folds. LightGBM learning rate 0.02; MLP: AdamW, "
           "learning rate $5\\times10^{-4}$, dropout 0.3. Fine-tuning: 5 seeds $\\times$ 5 folds; zero epochs selects the frozen features.")

# ------------------------------------------------------------------ D tests
pts = read("paired_tests")
cells = [[f"{SHORT[r_.a]} $-$ {SHORT[r_.b]}", f"{f(r_.diff)} {iv(r_.ci95_low, r_.ci95_high)}", pv(r_.p), pv(r_.p_holm21),
          "yes" if r_._10 else "no"] for r_ in pts.rename(columns={"equivalent_tost_0.02": "_10"}).itertuples()]
rows = blocks(cells, 2)
write("t_app_paired", "All 21 pairwise comparisons of the seven modality combinations (primary protocol, all 2,181 ads): "
      "paired difference in pooled $\\rho$ with 95\\% brand-bootstrap interval, two-sided $p$, Holm-adjusted $p$ over 21 tests, "
      "and equivalence within $\\pm 0.02$.", "tab:paired21", "lcccc|lcccc",
      " & ".join(["Comparison & $\\Delta\\rho$ [95\\% CI] & $p$ & Holm & Equiv."] * 2), rows)


def nm(k):
    pre, m = k.split(".", 1)
    if pre == "seven":
        return SHORT[m]
    if pre == "a8_nonlinear":
        h_, i_ = m.split("|")
        return f"{h_}, {SHORT.get(i_, i_)}"
    return m


wm2 = read("within_multiplicity")
cells = [[nm(r_.model), f(r_.within), pv(r_.p), f(r_.p_holm, 2)] for r_ in wm2.itertuples()]
rows = blocks(cells, 3)
write("t_app_within", "Within-brand correlation for all 32 models and tests (primary protocol, brands with at least five ads): "
      "weighted $\\rho_w$, one-sided permutation $p$ (10,000 permutations), and Holm-adjusted $p$ over the 32 tests.", "tab:within32",
      "lccc|lccc|lccc", " & ".join(["Model & $\\rho_w$ & $p$ & Holm"] * 3), rows,
      note="First seven rows: the seven modality combinations; then VideoMAE, VideoMAE with four clips, mpnet, DINOv2, CLIP concatenation, "
           "all blocks, fine-tuned and frozen CLIP, the combined model, and the four heads on three inputs. "
           "T: text, V: visual, C8: eight-frame concatenation.")

rows = []
for m in SEVEN:
    cells = [SHORT[m]]
    for cmp_ in ("random - plain", "random - strat", "random - lobo"):
        d = inf[(inf.comparison == cmp_) & (inf.model == m) & (inf.population == "ge5")].iloc[0]
        cells.append(f"{f(d['diff'])} {iv(d.ci_low, d.ci_high)}")
    rows.append(" & ".join(cells))
write("t_app_inflation", "Random minus brand-disjoint pooled $\\rho$ for all seven models on the matched population (1,837 ads in brands with "
      "at least five ads), with 95\\% brand-bootstrap intervals.", "tab:inflation", "llll",
      "Model & Random $-$ primary & Random $-$ stratified & Random $-$ LOBO", rows, wide=False, size="\\scriptsize", sep=2)

# ------------------------------------------------------------------ E measurement model
fit = read("hierarchical_fit").set_index("n_scenario")
ns = read("noise_scenarios")
LABEL = {"min_denominator_ge5": "Smallest $n\\geq5$ (headline)", "mixed_imputed": "Mixed, imputed", "fixed_6": "$n=6$",
         "fixed_7": "$n=7$", "fixed_10": "$n=10$", "fixed_20": "$n=20$"}
ORDER = ["min_denominator_ge5", "mixed_imputed", "fixed_6", "fixed_7", "fixed_10", "fixed_20"]
rows = []
for s in ORDER:
    r_ = fit.loc[s]
    rows.append(" & ".join([LABEL[s], f(r_.m0, 3), f(r_.c0, 2), f"{f(r_.kappa, 1)} [{f(r_.kappa_lo, 1)}, {f(r_.kappa_hi, 1)}]",
                            f(r_.latent_var_between, 4), f(r_.latent_var_within, 4), f(r_.latent_icc, 2), f(r_.loglik, 0)]))
write("t_app_fit", "Fitted hierarchical Beta-Binomial model for each rater-count scenario (marginal maximum likelihood); "
      "$\\kappa$ with its 95\\% profile-likelihood interval.", "tab:fit", "lccccccc",
      "Scenario & $m_0$ & $c_0$ & $\\kappa$ [95\\% interval] & Latent variance between & Latent variance within & Latent ICC & Log-likelihood",
      rows, wide=True,
      note="Parameters: $\\mu_b \\sim \\mathrm{Beta}(m_0 c_0, (1-m_0)c_0)$; $p_i \\mid \\mu_b \\sim \\mathrm{Beta}(\\mu_b\\kappa, (1-\\mu_b)\\kappa)$.")

VAR = [("min_denominator_ge5", "binomial", "kappa", "Headline"), ("mixed_imputed", "binomial", "kappa", "Mixed, imputed"),
       ("fixed_6", "binomial", "kappa", "$n=6$"), ("fixed_7", "binomial", "kappa", "$n=7$"), ("fixed_10", "binomial", "kappa", "$n=10$"),
       ("fixed_20", "binomial", "kappa", "$n=20$"), ("min_denominator_ge5", "overdispersed_tau0.1", "kappa", "Headline, correlated raters"),
       ("min_denominator_ge5", "binomial", "kappa_lo", "Headline, $\\kappa$ lower limit"),
       ("min_denominator_ge5", "binomial", "kappa_hi", "Headline, $\\kappa$ upper limit")]
rows = []
UBC = "upper_bound_rho_L_one_sided_97.5"
for sc, rm, kk, lab in VAR:
    cells = [lab]
    for mdl in ("Text+Visual", "Visual", "Text"):
        for st in ("ensemble", "mean_over_seeds"):
            g = ub[(ub.model == mdl) & (ub.statistic == st) & (ub.n_scenario == sc) & (ub.rater_model == rm) & (ub.kappa_used == kk)].iloc[0]
            cells.append(f(g[UBC], 2))
    rows.append(" & ".join(cells))
obsrow = ["Observed $\\rho_w$"]
for mdl in ("Text+Visual", "Visual", "Text"):
    for st in ("ensemble", "mean_over_seeds"):
        g = ub[(ub.model == mdl) & (ub.statistic == st)].iloc[0]
        obsrow.append(f(g.observed, 3))
rows = [" & ".join(obsrow), "\\midrule"] + rows
write("t_app_bounds", "One-sided 97.5\\% upper bounds on the latent within-brand correlation under every simulated variant, for the "
      "seed-averaged prediction (A) and for the mean of the per-seed correlations of Eq.~(1) (B).", "tab:bounds", "lcccccc",
      "Variant & T+V (A) & T+V (B) & V (A) & V (B) & T (A) & T (B)", rows, wide=False, sep=2,
      note="Rows 3 to 8 reproduce the ensemble values of Table~\\ref{tab:scenarios}.")

cells_m = {}
for lab_ in ["min_den_ge5", "mixed_imputed", "fixed_6", "fixed_7", "fixed_10", "fixed_20", "min_den_ge5_tau0.1", "min_den_ge5_kappa_lo", "min_den_ge5_kappa_hi"]:
    cells_m[lab_] = []
CL = {"min_den_ge5": "Headline", "mixed_imputed": "Mixed, imputed", "fixed_6": "$n=6$", "fixed_7": "$n=7$", "fixed_10": "$n=10$",
      "fixed_20": "$n=20$", "min_den_ge5_tau0.1": "Headline, correlated raters", "min_den_ge5_kappa_lo": "Headline, $\\kappa$ lower",
      "min_den_ge5_kappa_hi": "Headline, $\\kappa$ upper"}
rows = []
for lab_, text in CL.items():
    cells = [text]
    for chk in ("2_coverage_matched", "3_coverage_headline_bound"):
        g = bc[(bc.check == chk) & (bc.data_variant == lab_) & (bc.rho_L > 0)].sort_values("rho_L")
        cells += [f(v_) if len(g) else "--" for v_ in (g.value.tolist() if len(g) else [0] * 4)]
        if not len(g):
            cells[-4:] = ["--"] * 4
    rows.append(" & ".join(cells))
write("t_app_cover", "Coverage of the one-sided 97.5\\% upper bound by simulation (10,000 fresh replicates per cell, Monte Carlo standard error at most "
      "0.003). Left: data and assumed model agree. Right: data come from the row's model but the bound assumes the headline model.", "tab:cover",
      "l cccc|cccc", "& \\multicolumn{4}{c}{Assumed model correct} & \\multicolumn{4}{c}{Bound assumes headline model}",
      rows, wide=True, head2="Data generated by & 0.05 & 0.10 & 0.15 & 0.20 & 0.05 & 0.10 & 0.15 & 0.20",
      note="Column labels are the true latent correlation $\\rho_L$. At $\\rho_L = 0$ coverage is 1 by construction. "
           "Noiseless statistic against target (copula check): see text; all values in \\texttt{bound\\_calibration.csv}.")

fitr = bc[bc.check == "5_model_fit"]
obs_ = {r_.metric: r_.target for r_ in fitr.itertuples()}
mets = ["share at 1", "share at 0", "overall variance", "within-brand mean square"]
rows = ["Observed & " + " & ".join(f(obs_[m_], 4) for m_ in mets) + " & --"]
rows.append("\\midrule")
import re
for lab_, text in CL.items():
    cells = [text]
    inside = 0
    for m_ in mets:
        r_ = fitr[(fitr.data_variant == lab_) & (fitr.metric == m_)].iloc[0]
        q = float(re.search(r"quantile ([0-9.]+)", r_.note).group(1))
        ok = 0.025 <= q <= 0.975
        inside += ok
        cells.append(f(r_.value, 4) + ("" if ok else "$^{*}$"))
    cells.append(f"{inside} of 4")
    rows.append(" & ".join(cells))
write("t_app_modelfit", "Model fit: mean predicted value of four statistics of the recall distribution under each simulated variant, "
      "against the observed value.", "tab:modelfit", "lccccc",
      "Variant & Share at 1.0 & Share at 0.0 & Overall variance & Within-brand mean square & Inside central 95\\%", rows, wide=True, sep=2,
      note="$^{*}$ The observed value lies outside the central 95\\% of 2,000 simulated data sets. Statistics are computed over all 2,181 ads.")

# ------------------------------------------------------------------ F subspace
sub = read("subspace")
rows = []
for side in ("in", "comp"):
    for k in (8, 16, 32, 64):
        g = sub[(sub.k == k) & (sub.side == side)].set_index("basis")
        cells = [("Inside" if side == "in" else "Complement") + f", $k={k}$", f(g.loc["brand"].pooled_rho), f(g.loc["pca"].pooled_rho),
                 f(g.loc["random"].pooled_rho)]
        for c_ in ("pca", "random"):
            r_ = svc[(svc.k == k) & (svc.side == side) & (svc.control == c_)].iloc[0]
            cells.append(f"{f(r_.brand_minus_control)} {iv(r_.ci_low, r_.ci_high)}")
        cells.append(pv(svc[(svc.k == k) & (svc.side == side) & (svc.control == "pca")].iloc[0].p_holm))
        rows.append(" & ".join(cells))
full = sub[sub.basis == "full"].iloc[0]
write("t_app_subspace", "Values behind Fig.~\\ref{fig:subspace}: pooled $\\rho$ of ridge on CLIP features restricted to a basis of $k$ directions "
      "(inside) or to its orthogonal complement, for three bases, and the paired differences between the brand-mean basis and each control.",
      "tab:subspace", "lcccccc",
      "Subspace & Brand-mean SVD & All-ad PCA & Random (mean of 20) & Brand $-$ PCA [95\\% CI] & Brand $-$ random [95\\% CI] & Holm $p$ (PCA)",
      rows, wide=True, note=f"Full 512-dimensional features: {f(full.pooled_rho)} {iv(full.ci_low, full.ci_high)}. Holm $p$ over the 16 comparisons.")

# ------------------------------------------------------------------ generated sentences
vv = ver
exact = vv[vv.tolerance <= 1e-4]
lastp = vv[vv.quantity.str.startswith("Holm-adjusted p") & vv.quantity.str.contains("mpnet")].iloc[0]
nfail = int((~vv["pass"]).sum())
sent = (f"All {len(vv)} comparisons are within their stated tolerance" if nfail == 0 else f"{len(vv) - nfail} of {len(vv)} comparisons are within their stated tolerance")
mx = exact.difference.abs().max()
sent += (f"; the largest difference among the quantities checked to a tolerance of $10^{{-4}}$ or less (correlations and counts) is "
         f"{'below 0.0001' if mx < 5e-5 else f(mx, 4)}. The Holm-adjusted $p$ for the masked sentence embeddings is {f(lastp.reported, 2)} in the stored "
         f"results and {f(lastp.recomputed, 2)} in the independent run: a Holm $p$ is 32 times a permutation $p$ whose standard error is about 0.001, "
         f"so two runs differ by about 0.05.")
(OUT / "app_verify.tex").write_text(sent + "\n", encoding="utf-8")
edges = []
for r_ in h7.groupby("model"):
    pass
msg = []
for m in SEVEN:
    g = h7[h7.model == m]
    if (g.alpha == ALPH[-1]).mean() >= 0.25 or (g.alpha == ALPH[0]).mean() >= 0.25:
        msg.append(f"{SHORT[m]} (penalty at the edge in {pc(max((g.alpha == ALPH[0]).mean(), (g.alpha == ALPH[-1]).mean()))}\\% of selections)")
for m in ["VideoMAE", "VideoMAE-4clip", "mpnet", "DINOv2", "CLIP-concat8", "AllBlocks"]:
    g = hs[hs.model == m]
    if (g.alpha == ALPH[-1]).mean() >= 0.25 or (g.alpha == ALPH[0]).mean() >= 0.25:
        msg.append(f"{m} ({pc(max((g.alpha == ALPH[0]).mean(), (g.alpha == ALPH[-1]).mean()))}\\%)")
wedge = []
for m in ("Text+Visual", "Text+Audio", "Visual+Audio", "Text+Visual+Audio"):
    g = h7[h7.model == m]
    for col, grid in (("w_clip", WV), ("w_clap", WA)):
        if g[col].notna().any() and col in g and not (m == "Text+Audio" and col == "w_clip"):
            e_ = max((g[col] == grid[0]).mean(), (g[col] == grid[-1]).mean())
            if e_ >= 0.25 and g[col].notna().mean() == 1.0 and g[col].nunique() > 1:
                wedge.append(f"{SHORT[m]} {'audio' if col == 'w_clap' else 'visual'} weight ({pc(e_)}\\%)")
hedge = [f"{h_} at the {'lowest' if lo_ >= hi_ else 'highest'} checkpoint or setting ({pc(max(lo_, hi_))}\\%)" for h_, lo_, hi_ in head_edges if max(lo_, hi_) >= 0.25]
sent2 = ("Ridge penalties at the edge of the grid in at least a quarter of selections: " + (", ".join(msg) if msg else "none") +
         ". Fusion weights at the edge of their grids in at least a quarter of selections: " + (", ".join(wedge) if wedge else "none") +
         ". Non-linear heads with the lowest or highest value of the last grid factor chosen in at least a quarter of selections: " + (", ".join(hedge) if hedge else "none") + ".")
(OUT / "app_tuning_edges.tex").write_text(sent2 + "\n", encoding="utf-8")
sv = json.loads((RES / "software_versions.json").read_text())
sent3 = (f"Python {sv['python']}, NumPy {sv['numpy']}, pandas {sv['pandas']}, SciPy {sv['scipy']}, scikit-learn {sv['sklearn']}, PyTorch {sv['torch']} "
         f"(CUDA, {sv['gpu']}), transformers {sv['transformers']}, open\\_clip {sv['open_clip']}, LightGBM {sv['lightgbm']}, Matplotlib {sv['matplotlib']}.")
(OUT / "app_versions.tex").write_text(sent3 + "\n", encoding="utf-8")
print(sorted(x.name for x in OUT.glob("t_app_*.tex")))
