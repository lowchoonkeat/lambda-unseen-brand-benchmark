"""A1/A2: seven modality combinations under random, plain brand-disjoint, stratified and LOBO
protocols with one identical nested pipeline; brand-mean lookup under the same folds; official split."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import common as C

df = C.load_meta()
y, vid = df.y.to_numpy(), df.video_id.to_numpy()

for proto in ["plain", "random", "strat"]:
    C.run_cv("seven", C.SEVEN, proto, C.SEEDS)
C.run_cv("seven", C.SEVEN, "lobo", [1001])


# training-set size ablation: LOBO with whole brands removed until training size matches 5-fold (~1745)
def shrink(tr, seed, fold):
    rng = np.random.default_rng([seed, int(fold), 11])
    b = df.bkey.to_numpy()[tr]
    drop, removed = set(), 0
    target = len(tr) - int(round(len(df) * 0.8))
    uniq, counts = np.unique(b, return_counts=True)
    for i in rng.permutation(len(uniq)):
        if removed >= target:
            break
        if removed + counts[i] <= target + 20:
            drop.add(uniq[i])
            removed += counts[i]
    return tr[~np.isin(b, list(drop))]


C.run_cv("lobo80", {"Text+Visual": C.SEVEN["Text+Visual"]}, "lobo", [1001], train_filter=shrink)

# brand-mean lookup on the same folds
for proto, seeds in [("plain", C.SEEDS), ("random", C.SEEDS), ("strat", C.SEEDS), ("lobo", [1001])]:
    for s in seeds:
        fold = C.folds(proto, s)
        pred = np.zeros(len(df))
        for f in np.unique(fold):
            te, tr = fold == f, fold != f
            means = df[tr].groupby("bkey").y.mean()
            pred[te] = df.bkey[te].map(means).fillna(y[tr].mean())
        pd.DataFrame({"video_id": vid, "model": "Lookup", "fold": fold, "y_hat": pred, "protocol": proto,
                      "seed": s}).to_parquet(C.PREDS / f"lookup__{proto}__{s}.parquet", index=False)

# official split (inner folds brand-grouped, 3-fold)
tr = np.flatnonzero(df.split == "train")
te = np.flatnonzero(df.split == "test")
rows, hp = [], []
for s in C.SEEDS:
    res = C.nested_ridge(C.SEVEN, tr, te, C.inner_folds(tr, s, 0))
    for m, (pred, chosen) in res.items():
        rows.append(pd.DataFrame({"video_id": vid[te], "model": m, "y_hat": pred, "seed": s}))
        hp.append({"model": m, "seed": s, **chosen})
means = df.iloc[tr].groupby("bkey").y.mean()
n = df.iloc[tr].groupby("bkey").y.size()
g = y[tr].mean()
# empirical Bayes shrinkage from train-only ANOVA components
d = df.iloc[tr]
K, N = len(means), len(d)
ssb = float((n * (means - g) ** 2).sum())
ssw = float(((d.y - d.bkey.map(means)) ** 2).sum())
msb, msw = ssb / (K - 1), ssw / (N - K)
n0 = (N - (n ** 2).sum() / N) / (K - 1)
s2b = max(0.0, (msb - msw) / n0)
eb = (n * s2b / (n * s2b + msw)) * means + (1 - n * s2b / (n * s2b + msw)) * g
for name, table in [("Lookup", means), ("Lookup-EB", eb)]:
    rows.append(pd.DataFrame({"video_id": vid[te], "model": name, "seed": 0,
                              "y_hat": df.bkey.iloc[te].map(table).fillna(g).to_numpy()}))
pd.concat(rows).to_parquet(C.PREDS / "official.parquet", index=False)
pd.DataFrame(hp).to_csv(C.PREDS / "official.hp.csv", index=False)
print("protocols complete")
