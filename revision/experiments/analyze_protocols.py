"""A1-A3 tables from the saved out-of-fold predictions."""
import sys
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import stats as S

df, Y = C.load_meta(), S.Y
ALL = np.ones(len(df), bool)
POPS = {"all": (ALL, "all 2181 ads"), "ge5": (S.GE5, f"brands>=5 ({S.GE5.sum()} ads)")}
W = {k: S.brand_weights(m) for k, (m, _) in POPS.items()}
SCRIPT = "analyze_protocols.py"
led, rows, boots = [], [], {}


def seeds_text(seeds):
    return f"{seeds[0]}-{seeds[-1]}" if len(seeds) > 1 else str(seeds[0])


for proto in ["plain", "random", "strat", "lobo"]:
    preds, seeds = C.load_preds("seven", proto)
    look, _ = C.load_preds("lookup", proto)
    preds.update(look)
    folds = [C.folds(proto, s) for s in seeds]
    for m, P in preds.items():
        for pk, (mask, pname) in POPS.items():
            mean, sd = S.pooled(P, mask)
            boot = S.pooled_boot(P, W[pk], mask)
            boots[proto, m, pk] = (mean, boot)
            fm, undefined, total = [], 0, 0
            for p, f in zip(P, folds):
                v = [C.spear(p[(f == k) & mask], Y[(f == k) & mask]) for k in np.unique(f[mask])]
                undefined += int(np.sum(~np.isfinite(v)))
                total += len(v)
                fm.append(np.nanmean(v))
            r = {"protocol": proto, "model": m, "population": pk, "n": int(mask.sum()), "pooled_rho": mean,
                 "pooled_sd_seeds": sd, "ci_low": S.ci(boot)[0], "ci_high": S.ci(boot)[1],
                 "foldmean_rho": float(np.mean(fm)), "foldmean_sd": float(np.std(fm, ddof=1)) if len(fm) > 1 else 0.0,
                 "folds_undefined": undefined, "folds_total": total, **S.metrics_row(P, mask), "n_seeds": len(seeds)}
            rows.append(r)
            src = "results/protocols.csv"
            led.append(S.row(f"A1.{proto}.{m}.{pk}.pooled", mean, S.ci(boot), pname, proto, "Spearman",
                             "pooled per seed, mean over seeds; brand-cluster bootstrap CI", seeds_text(seeds), src, SCRIPT))
            led.append(S.row(f"A1.{proto}.{m}.{pk}.foldmean", r["foldmean_rho"], (None, None), pname, proto,
                             "Spearman", f"mean of fold rho ({undefined}/{total} folds undefined)", seeds_text(seeds), src, SCRIPT))
pd.DataFrame(rows).to_csv(C.RES / "protocols.csv", index=False)

# inflation: random minus brand-disjoint, same model, same ads, paired brand bootstrap
inf = []
for (proto, m, pk), (mean, boot) in boots.items():
    if proto == "random":
        continue
    d = boots["random", m, pk][1] - boot
    r = {"comparison": f"random - {proto}", "model": m, "population": pk,
         "diff": boots["random", m, pk][0] - mean, "ci_low": S.ci(d)[0], "ci_high": S.ci(d)[1], "p": S.boot_p(d)}
    inf.append(r)
    led.append(S.row(f"A1.inflation.{proto}.{m}.{pk}", r["diff"], S.ci(d), POPS[pk][1], f"random - {proto}",
                     "Spearman difference", "paired brand-cluster bootstrap", "see protocols",
                     "results/inflation.csv", SCRIPT))
pd.DataFrame(inf).to_csv(C.RES / "inflation.csv", index=False)

# training-set size ablation for LOBO
p80, _ = C.load_preds("lobo80", "lobo")
full, _ = C.load_preds("seven", "lobo")
hp = pd.read_csv(C.PREDS / "lobo80__lobo__1001.hp.csv")
abl = []
for pk, (mask, pname) in POPS.items():
    d = S.pooled_boot(full["Text+Visual"][:1], W[pk], mask) - S.pooled_boot(p80["Text+Visual"], W[pk], mask)
    a, b = S.pooled(full["Text+Visual"][:1], mask)[0], S.pooled(p80["Text+Visual"], mask)[0]
    abl.append({"population": pk, "lobo_full": a, "lobo_80pct_train": b, "diff": a - b, "ci_low": S.ci(d)[0],
                "ci_high": S.ci(d)[1], "mean_n_train_80": hp.n_train.mean()})
    led.append(S.row(f"A1.lobo_trainsize.{pk}", a - b, S.ci(d), pname, "LOBO full - LOBO reduced to ~80% train",
                     "Spearman difference", "paired brand-cluster bootstrap", "1001", "results/lobo_trainsize.csv", SCRIPT))
pd.DataFrame(abl).to_csv(C.RES / "lobo_trainsize.csv", index=False)

# official split
off = pd.read_parquet(C.PREDS / "official.parquet")
test = (df.split == "test").to_numpy()
Wt = S.brand_weights(test)
mats = {m: np.stack([g[g.seed == s].set_index("video_id").y_hat.reindex(df.video_id).to_numpy()
                     for s in sorted(g.seed.unique())]) for m, g in off.groupby("model")}
ob = {m: (S.pooled(P, test)[0], S.pooled_boot(P, Wt, test)) for m, P in mats.items()}
orows = []
for m, (v, b) in ob.items():
    d = b - ob["Lookup"][1]
    orows.append({"model": m, "rho": v, "ci_low": S.ci(b)[0], "ci_high": S.ci(b)[1],
                  "diff_vs_lookup": v - ob["Lookup"][0], "diff_ci_low": S.ci(d)[0], "diff_ci_high": S.ci(d)[1],
                  "diff_p": S.boot_p(d) if m != "Lookup" else np.nan,
                  "rmse": S.metrics_row(mats[m], test)["rmse"], "n_test": int(test.sum()),
                  "n_test_brands": int(df.bkey[test].nunique())})
    led.append(S.row(f"A1.official.{m}", v, S.ci(b), "official test (219 ads)", "official", "Spearman",
                     "brand-cluster bootstrap CI; ridge averaged over inner-fold seeds", "1001-1020",
                     "results/official.csv", SCRIPT))
    if m != "Lookup":
        led.append(S.row(f"A1.official.{m}.minus_lookup", v - ob["Lookup"][0], S.ci(d), "official test (219 ads)",
                         "official", "Spearman difference", "paired brand-cluster bootstrap", "1001-1020",
                         "results/official.csv", SCRIPT))
pd.DataFrame(orows).to_csv(C.RES / "official.csv", index=False)
d = 0.6310 - ob["Lookup"][1]
shared = test & df.bkey.isin(set(df.bkey[~test])).to_numpy()
led.append(S.row("A1.official.shared_test_ads", int(shared.sum()), population="official test", split="official",
                 metric="count of test ads whose brand is in train", aggregation="", seeds="", script=SCRIPT))

# A2 paired tests between modality combinations (plain protocol, all ads)
models = list(C.SEVEN)
pre = [("Text+Visual", "Visual"), ("Text+Visual", "Text"), ("Text+Visual+Audio", "Text+Visual"),
       ("Visual+Audio", "Visual")]
allpairs = pre + [p for p in combinations(models, 2) if p not in pre and p[::-1] not in pre]
prs = []
for a, b in allpairs:
    d = boots["plain", a, "all"][1] - boots["plain", b, "all"][1]
    lo90, hi90 = S.ci(d, 90)
    prs.append({"a": a, "b": b, "diff": boots["plain", a, "all"][0] - boots["plain", b, "all"][0],
                "ci95_low": S.ci(d)[0], "ci95_high": S.ci(d)[1], "ci90_low": lo90, "ci90_high": hi90,
                "p": S.boot_p(d), "predeclared": (a, b) in pre, "equivalent_tost_0.02": lo90 > -0.02 and hi90 < 0.02})
prs = pd.DataFrame(prs)
prs.loc[prs.predeclared, "p_holm4"] = S.holm(prs.p[prs.predeclared])
prs["p_holm21"] = S.holm(prs.p)
prs.to_csv(C.RES / "paired_tests.csv", index=False)
for r in prs.to_dict("records"):
    led.append(S.row(f"A2.{r['a']}-{r['b']}", r["diff"], (r["ci95_low"], r["ci95_high"]), split="plain",
                     metric="Spearman difference",
                     aggregation=f"paired brand bootstrap; p={r['p']:.4f}; Holm4={r['p_holm4']:.4f}; Holm21={r['p_holm21']:.4f}; "
                                 f"90% CI [{r['ci90_low']:.4f},{r['ci90_high']:.4f}]; TOST(0.02)={r['equivalent_tost_0.02']}",
                     source="results/paired_tests.csv", script=SCRIPT))
S.ledger("a1_a2", led)

# A3 between / within for every protocol and model
dec, led = [], []
for proto in ["plain", "random", "strat", "lobo"]:
    preds, seeds = C.load_preds("seven", proto)
    for m, P in preds.items():
        bp, bci, _ = S.between(P)
        w = S.within(P)
        w.pop("boot")
        dec.append({"protocol": proto, "model": m, "between_rho": bp, "between_lo": bci[0], "between_hi": bci[1],
                    **{f"within_{k}": v for k, v in w.items()}})
        led.append(S.row(f"A3.{proto}.{m}.between", bp, bci, "128 brands >=5 ads", proto, "Spearman of brand means",
                         "per seed then averaged; brand bootstrap", seeds_text(seeds), "results/decomposition.csv", SCRIPT))
        led.append(S.row(f"A3.{proto}.{m}.within", w["rho"], (w["lo"], w["hi"]), "brands >=5 ads", proto,
                         "weighted within-brand Spearman",
                         f"null p97.5={w['null_p975']:.4f}; perm p={w['p_perm_one_sided']:.4f}; "
                         f"{w['brands_used']} brands used, {w['brands_excluded']} undefined excluded",
                         seeds_text(seeds), "results/decomposition.csv", SCRIPT))
pd.DataFrame(dec).to_csv(C.RES / "decomposition.csv", index=False)
S.ledger("a3_decomp", led)
print("done")
