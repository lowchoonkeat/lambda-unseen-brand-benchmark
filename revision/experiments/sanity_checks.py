"""Independent re-computation checks of the shared machinery (CPU libraries vs our implementations)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import stats as S

df, Y = C.load_meta(), S.Y
out = []

# 1. kernel ridge (GPU, float32) against sklearn Ridge on visual features, one plain fold
fold = C.folds("plain", 1001)
tr, te = np.flatnonzero(fold != 0), np.flatnonzero(fold == 0)
X = C.feature("clip").astype(np.float64)
for alpha in (0.1, 1.0, 10.0):
    ks = C.kernels(["clip"], tr, te)
    ours = C.ridge_path(ks, {"clip": 1.0}, Y[tr], [alpha])[:, 0]
    ref = Ridge(alpha=alpha).fit(X[tr], Y[tr]).predict(X[te])
    out.append(("ridge_max_abs_diff_alpha_%g" % alpha, float(np.abs(ours - ref).max())))

# 2. brand-disjointness of every plain fold and no brand in two folds
for s in C.SEEDS:
    f = C.folds("plain", s)
    assert df.assign(f=f).groupby("bkey").f.nunique().max() == 1
out.append(("plain_folds_brand_disjoint_all_seeds", 1.0))

# 3. saved predictions: pooled Spearman recomputed with scipy, and weighted-rank bootstrap weights of 1
P, seeds = C.load_preds("seven", "plain")
for m, M in P.items():
    ref = np.mean([spearmanr(p, Y)[0] for p in M])
    ours = S.pooled(M, np.ones(len(df), bool))[0]
    w = float(S.wspear(M[0], Y, torch.ones((1, len(Y)), device=C.DEV))[0]) if m == "Visual" else None
    out.append((f"pooled_scipy_minus_ours_{m}", float(ref - ours)))
    if w is not None:
        out.append(("wspear_unit_weights_minus_scipy_Visual", float(w - spearmanr(M[0], Y)[0])))
pd.DataFrame(out, columns=["check", "value"]).to_csv(C.RES / "sanity_checks.csv", index=False)
print(pd.DataFrame(out, columns=["check", "value"]).to_string(index=False))
