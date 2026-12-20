"""Independent verification of the main findings.

Deliberately does NOT import common.py or stats.py: it recomputes from the raw metadata parquet files and the saved
out-of-fold predictions with its own code (own brand key, own Spearman, own bootstrap and permutation seeds, a CPU
simulation for the upper bound) and compares with the values stored in the result files.
Writes results/verification.csv: finding, quantity, reported, recomputed, difference, tolerance, pass, note.
Usage: python verify_findings.py     (needs data/metadata/*.parquet in the project root)
"""
import glob
import json
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta as betadist, norm, rankdata

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "revision" / "results"
PRE = RES / "preds"
rows = []


def add(finding, quantity, reported, recomputed, tol, note=""):
    d = float(recomputed) - float(reported)
    rows.append({"finding": finding, "quantity": quantity, "reported": float(reported), "recomputed": float(recomputed),
                 "difference": d, "tolerance": tol, "pass": bool(abs(d) <= tol), "note": note})


# ------------------------------------------------------------------ data
raw = {s: pd.read_parquet(ROOT / "data" / "metadata" / f"{s}-00000-of-00001.parquet") for s in ("train", "test")}
facts = pd.read_csv(RES / "data_facts.csv").set_index("fact").value
df = pd.concat([raw[s].assign(split=s) for s in raw])
n_raw = len(df)
df = df[~df.video_id.isin([253, 1128])].reset_index(drop=True)
df["brand"] = df.ad_details.map(lambda d: re.sub(r"[^a-z0-9]", "", str(d.get("Brand", "")).lower()))
y = df.recall_score.to_numpy(float)
vid = df.video_id.to_numpy()
ub, code = np.unique(df.brand.to_numpy(), return_inverse=True)
G = [np.flatnonzero(code == k) for k in range(len(ub))]
BIG = [i for i in G if len(i) >= 5]
big_mask = np.zeros(len(y), bool)
for i in BIG:
    big_mask[i] = True
N = len(y)

F1 = "1 Sample and brands"
add(F1, "ads in the raw release", facts["raw_total"], n_raw, 0)
add(F1, "analysed ads (two corrupted audio streams removed)", facts["analysed_ads"], N, 0)
add(F1, "brands", facts["brands"], len(G), 0)
add(F1, "brands with >=5 ads", facts["brands_ge5"], len(BIG), 0)
add(F1, "ads in brands with >=5 ads", facts["ads_ge5"], sum(len(i) for i in BIG), 0)
tr = (df.split == "train").to_numpy()
te = ~tr
add(F1, "official test ads", facts["analysed_test"], te.sum(), 0)
shared = np.isin(df.brand[te], df.brand[tr]).sum()
add("2 Brand overlap", "official test ads whose brand occurs in training", facts["test_ads_shared_brand"], shared, 0)


# ------------------------------------------------------------------ helpers
def sp(a, b):
    return np.corrcoef(rankdata(a), rankdata(b))[0, 1]


def load(exp, prot, model):
    out = []
    for f in sorted(glob.glob(str(PRE / f"{exp}__{prot}__*.parquet"))):
        d = pd.read_parquet(f)
        d = d[d.model == model].set_index("video_id").loc[vid]
        out.append((d.y_hat.to_numpy(), d.fold.to_numpy()))
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])


def within_w(p):
    """ad-count-weighted mean of per-brand Spearman over brands with >=5 ads (constant brands excluded)."""
    n = d = 0.0
    for i in BIG:
        if np.ptp(y[i]) > 0 and np.ptp(p[i]) > 0:
            n += len(i) * sp(p[i], y[i])
            d += len(i)
    return n / d


def between(p):
    m = np.array([[y[i].mean(), p[i].mean()] for i in BIG])
    return sp(m[:, 0], m[:, 1])


# ------------------------------------------------------------------ lookup on the official split
mean_b = df[tr].groupby("brand").recall_score.mean()
pred = df[te].brand.map(mean_b).fillna(df[tr].recall_score.mean())
off = pd.read_csv(RES / "official.csv").set_index("model")
add("3 Brand lookup", "official split, Spearman of brand lookup", off.loc["Lookup", "rho"], sp(pred, y[te]), 1e-4)

# ------------------------------------------------------------------ protocols
pr = pd.read_csv(RES / "protocols.csv")
dec = pd.read_csv(RES / "decomposition.csv")
store = {}
for prot in ("plain", "random", "strat", "lobo"):
    for m in ("Text+Visual", "Visual", "Text", "Audio"):
        P, Fo = load("seven", prot, m)
        store[prot, m] = (P, Fo)
        rep = pr[(pr.protocol == prot) & (pr.model == m) & (pr.population == "all")].pooled_rho.iloc[0]
        add("4 Random against brand-disjoint", f"pooled rho, {prot}, {m}", rep, np.mean([sp(p, y) for p in P]), 1e-4)
        if m == "Text+Visual" and prot in ("plain", "strat", "lobo"):
            split_brands = max((pd.Series(f).groupby(df.brand.to_numpy()).nunique() > 1).sum() for f in Fo)
            add("5 Folds are brand-disjoint", f"brands present in more than one fold, {prot}, max over seeds", 0,
                split_brands, 0)
tv, v, t = (store["plain", m][0] for m in ("Text+Visual", "Visual", "Text"))
rnd = store["random", "Text+Visual"][0]
d = dec[(dec.protocol == "plain") & (dec.model == "Text+Visual")].iloc[0]
add("6 Between and within brand", "between-brand rho, plain, T+V", d.between_rho, np.mean([between(p) for p in tv]), 1e-4)
add("6 Between and within brand", "within-brand rho (ad-count weighted), plain, T+V", d.within_rho,
    np.mean([within_w(p) for p in tv]), 1e-4)

# ------------------------------------------------------------------ brand-cluster bootstrap with own code and seed
rng = np.random.default_rng(20261221)
B = 1000
inf = pd.read_csv(RES / "inflation.csv")
rep_inf = inf[(inf.comparison == "random - plain") & (inf.model == "Text+Visual") & (inf.population == "all")].iloc[0]
pt = pr[(pr.protocol == "plain") & (pr.model == "Text+Visual") & (pr.population == "all")].iloc[0]
pt_tests = pd.read_csv(RES / "paired_tests.csv").set_index(["a", "b"])
tvv = pt_tests.loc[("Text+Visual", "Visual")]
tvt = pt_tests.loc[("Text+Visual", "Text")]
boot = []
for _ in range(B):
    ix = np.concatenate([G[k] for k in rng.integers(len(G), size=len(G))])
    yy = rankdata(y[ix])
    r = lambda M: np.mean([np.corrcoef(rankdata(p[ix]), yy)[0, 1] for p in M])
    a = r(tv)
    boot.append((a, r(rnd) - a, a - r(v), a - r(t)))
boot = np.array(boot)
q = lambda c: np.percentile(c, [2.5, 97.5])
for j, (lab, lo, hi) in enumerate([("T+V pooled rho, plain", pt.ci_low, pt.ci_high),
                                   ("random minus plain, T+V", rep_inf.ci_low, rep_inf.ci_high),
                                   ("T+V minus V", tvv.ci95_low, tvv.ci95_high),
                                   ("T+V minus T", tvt.ci95_low, tvt.ci95_high)]):
    a, b = q(boot[:, j])
    add("7 Brand-cluster bootstrap", f"95% CI lower end, {lab}", lo, a, 0.015, f"own bootstrap, B={B}, own seed")
    add("7 Brand-cluster bootstrap", f"95% CI upper end, {lab}", hi, b, 0.015, f"own bootstrap, B={B}, own seed")
add("7 Brand-cluster bootstrap", "random minus plain, T+V, point estimate", rep_inf["diff"],
    np.mean([sp(p, y) for p in rnd]) - np.mean([sp(p, y) for p in tv]), 1e-4)

# ------------------------------------------------------------------ ICC, rater counts
icc = pd.read_csv(RES / "icc.csv").iloc[0]
g = df.groupby("brand").recall_score
n = g.size().to_numpy()
mu = g.mean().to_numpy()
K = len(n)
msb = (n * (mu - y.mean()) ** 2).sum() / (K - 1)
msw = ((y - g.transform("mean").to_numpy()) ** 2).sum() / (N - K)
k0 = (N - (n ** 2).sum() / N) / (K - 1)
add("8 Brand-level variance (ICC)", "one-way ANOVA F", icc.F, msb / msw, 1e-6)
add("8 Brand-level variance (ICC)", "group-size term k0", icc.k0, k0, 1e-6)
add("8 Brand-level variance (ICC)", "ICC(1), one-way ANOVA", icc.icc, (msb - msw) / (msb + (k0 - 1) * msw), 1e-6)
info = json.loads((RES / "measurement_info.json").read_text())
ok = {round(k / m, 2) for m in (6, 7) for k in range(m + 1)}
add("9 Rater counts", "ads with a recall value impossible for 6 or 7 raters", info["count_not_6_or_7"],
    sum(round(v_, 2) not in ok for v_ in y), 0)
add("9 Rater counts", "distinct recall values", info["n_unique_values"], len(np.unique(y.round(4))), 0)
add("9 Rater counts", "ads at recall 1.0", info["n_at_1"], (y == 1).sum(), 0)

# ------------------------------------------------------------------ stronger models and heads
for key, exp, model, col in [("strong.AllBlocks", "strong", "AllBlocks", "a7_strong"), ("strong.DINOv2", "strong", "DINOv2", "a7_strong"),
                             ("strong.VideoMAE", "strong", "VideoMAE", "a7_strong"),
                             ("finetune.CLIP-finetuned", "finetune", "CLIP-finetuned", "a7_finetune"),
                             ("combined.Combined", "combined", "Combined", "a7_combined"),
                             ("nonlinear.RankNet|Text+Visual", "nonlinear", "RankNet|Text+Visual", "a8_nonlinear"),
                             ("nonlinear.LightGBM|Text+Visual", "nonlinear", "LightGBM|Text+Visual", "a8_nonlinear")]:
    P_, _ = load(exp, "plain", model)
    r = pd.read_csv(RES / f"{col}.csv").set_index("model").loc[model]
    add("10 Stronger models and tuned heads", f"pooled rho, {key}", r.pooled_rho, np.mean([sp(p, y) for p in P_]), 1e-4)

# ------------------------------------------------------------------ within-brand permutation tests and Holm (all 32 models)
wm = pd.read_csv(RES / "within_multiplicity.csv")
EXP = {"seven": "seven", "a7_strong": "strong", "a7_finetune": "finetune", "a7_combined": "combined", "a8_nonlinear": "nonlinear"}
zmean, vals = {}, {}
for key in wm.model:
    pre, m = key.split(".", 1)
    P_, _ = load(EXP[pre], "plain", m)
    zs = []
    for i in BIG:
        r_ = rankdata(P_[:, i], axis=1)
        r_ = r_ - r_.mean(1, keepdims=True)
        zs.append((r_ / np.sqrt((r_ ** 2).sum(1, keepdims=True))).mean(0))
    zmean[key] = zs
rngp = np.random.default_rng(424242)
R = 10000
nn = np.array([len(i) for i in BIG], float)
obs = {k: 0.0 for k in wm.model}
null = {k: np.zeros(R) for k in wm.model}
for bi, i in enumerate(BIG):
    ry = rankdata(y[i])
    ry = ry - ry.mean()
    ry = ry / np.sqrt((ry ** 2).sum())
    perm = np.argsort(rngp.random((R, len(i))), axis=1)
    Zy = ry[perm]
    for k in wm.model:
        obs[k] += len(i) * float(zmean[k][bi] @ ry)
        null[k] += len(i) * (Zy @ zmean[k][bi])
pv = {}
for k in wm.model:
    o = obs[k] / nn.sum()
    pv[k] = (np.sum(null[k] / nn.sum() >= o) + 1) / (R + 1)
    vals[k] = o
order = np.argsort([pv[k] for k in wm.model])
m_ = len(wm)
holm = np.empty(m_)
run = 0.0
ps = np.array([pv[k] for k in wm.model])
for rank, j in enumerate(order):
    run = max(run, (m_ - rank) * ps[j])
    holm[j] = min(1.0, run)
for j, k in enumerate(wm.model):
    r = wm.iloc[j]
    if k in ("a7_strong.mpnet", "seven.Text+Visual", "seven.Text"):
        add("11 Within-brand tests", f"within-brand rho, {k}", r.within, vals[k], 1e-4)
        add("11 Within-brand tests", f"unadjusted one-sided permutation p, {k}", r.p, ps[j], 0.01,
            f"own permutation test, {R} permutations")
        add("11 Within-brand tests", f"Holm-adjusted p (over {m_} tests), {k}", r.p_holm, holm[j], 0.10,
            "own Holm on own p-values; Holm p is 32 times a permutation p whose standard error is about 0.001, so two runs differ by about 0.05 (tolerance 0.10)")
add("11 Within-brand tests", "smallest Holm-adjusted p over all 32 tests", wm.p_holm.min(), holm.min(), 0.10, "same tolerance as the single Holm p-values")
add("11 Within-brand tests", "number of Holm-adjusted p below 0.05", int((wm.p_holm < 0.05).sum()), int((holm < 0.05).sum()), 0)

# ------------------------------------------------------------------ near-duplicates across folds
pairs = pd.read_csv(RES / "near_duplicate_pairs.csv")
nd = pd.read_csv(RES / "near_duplicates.csv").set_index("threshold").loc[0.95]
pairs = pairs[(pairs.sim >= 0.95 - 1e-9) | pairs.same_youtube.astype(bool)]
shares = []
pos = {v_: i for i, v_ in enumerate(vid)}
for fo in store["plain", "Text+Visual"][1]:
    hit = set()
    for a, b_ in zip(pairs.a, pairs.b):
        if a in pos and b_ in pos and fo[pos[a]] != fo[pos[b_]]:
            hit |= {a, b_}
    shares.append(len(hit) / N)
add("12 Near-duplicates", "pairs at similarity >= 0.95 (or same YouTube id) listed in the pair file", nd.pairs, len(pairs), 0,
    "pair file lists the pairs found by diagnostics.py; the similarity search itself is not repeated")
add("12 Near-duplicates", "share of ads with a duplicate in another fold, plain folds", nd.ads_with_cross_fold_duplicate_plain,
    np.mean(shares), 2e-4)

# ------------------------------------------------------------------ independent CPU simulation of the headline bound
hf = pd.read_csv(RES / "hierarchical_fit.csv").iloc[0]
ub_csv = pd.read_csv(RES / "upper_bounds.csv")
h = ub_csv[(ub_csv.model == "Text+Visual") & (ub_csv.statistic == "ensemble") & (ub_csv.n_scenario == "min_denominator_ge5")
           & (ub_csv.rater_model == "binomial") & (ub_csv.kappa_used == "kappa")].iloc[0]
tvmean = tv.mean(0)
obs_stat = within_w(tvmean)
add("13 Power and upper bound", "observed within-brand rho of the seed-averaged T+V prediction", h.observed, obs_stat, 1e-4)


def feas(x):
    k_ = 5
    while not any(abs(round(j / k_, 2) - x) < 1e-9 for j in range(k_ + 1)):
        k_ += 1
    return k_


nrat = np.array([feas(x) for x in y])
post = np.load(RES / "features" / "posterior_min_denominator_ge5.npy")
grid = (np.arange(400) + 0.5) / 400
kap = hf.kappa
rs = np.random.default_rng(99)


def sim(r, M):
    rr = 2 * np.sin(np.pi * r / 6)
    num = np.zeros(M)
    den = np.zeros(M)
    for k_, i in enumerate(G):
        if len(i) < 5:
            continue
        pk = post[k_] / post[k_].sum()
        mu_ = grid[rs.choice(400, size=M, p=pk)][:, None]
        z = rs.standard_normal((M, len(i)))
        p = betadist.ppf(np.clip(norm.cdf(z), 1e-9, 1 - 1e-9), mu_ * kap, (1 - mu_) * kap)
        o = rs.binomial(nrat[i], np.clip(p, 0, 1)) / nrat[i]
        s = rr * z + np.sqrt(1 - rr * rr) * rs.standard_normal(z.shape)
        A, O = rankdata(s, axis=1), rankdata(o, axis=1)
        A -= A.mean(1, keepdims=True)
        O -= O.mean(1, keepdims=True)
        qq = np.sqrt((A ** 2).sum(1) * (O ** 2).sum(1))
        okk = qq > 0
        num += len(i) * np.where(okk, (A * O).sum(1) / np.where(okk, qq, 1), 0)
        den += len(i) * okk
    return num / den


t0 = time.time()
T0 = sim(0.0, 4000)
thr = np.percentile(T0, 97.5)
add("13 Power and upper bound", "97.5th percentile of the statistic at rho_L = 0 (detection threshold)", h.null_threshold_p975, thr,
    0.004, "independent CPU simulation, 4,000 replicates")
tails = {}
for r in np.round(np.arange(0.08, 0.20, 0.01), 2):
    T = sim(r, 3000)
    tails[r] = np.mean(T <= obs_stat)
    if r in (0.10, 0.15, 0.19):
        pass
okg = [r for r, tl in tails.items() if tl >= 0.025]
add("13 Power and upper bound", "headline upper bound for T+V (largest rho_L with tail probability >= 2.5%)",
    h["upper_bound_rho_L_one_sided_97.5"], max(okg) if okg else 0.0, 0.02,
    "independent CPU simulation, 3,000 replicates per grid point; tolerance allows two grid steps of Monte Carlo noise; "
    "tail probabilities by rho_L: " + ", ".join(f"{r:.2f}:{v_:.3f}" for r, v_ in tails.items()))
T19 = sim(0.19, 3000)
add("13 Power and upper bound", "power at rho_L = 0.19 (reported value is the headline 80% point)", 0.80,
    np.mean(T19 > thr), 0.05, "independent CPU simulation")
print("simulation seconds", round(time.time() - t0))

out = pd.DataFrame(rows)
out.to_csv(RES / "verification.csv", index=False)
print(out.groupby("finding")["pass"].agg(["sum", "count"]))
print(out[~out["pass"]].to_string())
