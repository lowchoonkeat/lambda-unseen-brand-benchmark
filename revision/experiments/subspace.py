"""A6: brand-mean subspace against matched controls (all-ad PCA, random orthonormal) and complements.

Plain brand-disjoint protocol, CLIP 512-d. All bases are fitted on the training ads of the split
(inner or outer). Ridge with intercept on the projected coordinates, alpha tuned on 3 inner folds.
No re-normalisation after projection, for every variant alike."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import stats as S

df, Y = C.load_meta(), S.Y
X = torch.as_tensor(C.feature("clip"), device="cuda")
y = torch.as_tensor(Y, dtype=torch.float32, device="cuda")
KS = [8, 16, 32, 64]
DRAWS = 20
ALPHAS = torch.as_tensor(np.concatenate([[1e-3, 3e-3], C.ALPHAS]), dtype=torch.float32, device="cuda")
VARIANTS = [("full", 512, "in", 0)] + [(kind, k, side, d) for k in KS for side in ("in", "comp")
                                        for kind, nd in (("brand", 1), ("pca", 1), ("random", DRAWS))
                                        for d in range(nd)]
OUT = C.PREDS


def random_bases(seed, fold):
    g = torch.Generator(device="cuda").manual_seed(seed * 10 + fold)
    return {(k, d): torch.linalg.qr(torch.randn(512, k, device="cuda", generator=g))[0]
            for k in KS for d in range(DRAWS)}


def fit_split(tr, te, rnd):
    """predictions[variant] : (len(te), n_alpha)"""
    mx = X[tr].mean(0)
    A, B = X[tr] - mx, X[te] - mx
    my = y[tr].mean()
    t = y[tr] - my
    G, b = A.T @ A, A.T @ t
    codes = torch.as_tensor(S.BR[tr], device="cuda")
    u, inv = torch.unique(codes, return_inverse=True)
    M = torch.zeros((len(u), 512), device="cuda").index_add_(0, inv, X[tr])
    M = M / torch.bincount(inv).float()[:, None]
    Vb = torch.linalg.svd(M - M.mean(0), full_matrices=False).Vh.T
    Vp = torch.linalg.svd(A, full_matrices=False).Vh.T
    I = torch.eye(512, device="cuda")
    out = {}
    for var in VARIANTS:
        kind, k, side, d = var
        if kind == "full":
            P = I
        else:
            P = Vb[:, :k] if kind == "brand" else Vp[:, :k] if kind == "pca" else rnd[k, d]
        if side == "in":
            H, hb, Bz = P.T @ G @ P, P.T @ b, B @ P
        else:
            Q = I - P @ P.T
            H, hb, Bz = Q @ G @ Q, Q @ b, B @ Q
        L, V = torch.linalg.eigh((H + H.T) / 2)
        coef = (V.T @ hb)[:, None] / (L.clamp_min(0)[:, None] + ALPHAS[None, :])
        out[var] = ((Bz @ V) @ coef + my).cpu().numpy()
    return out


def run(seed):
    path = OUT / f"subspace__plain__{seed}.npz"
    if path.exists():
        return
    fold = C.folds("plain", seed)
    pred = np.zeros((len(VARIANTS), len(df)), np.float32)
    for f in range(5):
        te, tr = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
        inner = C.inner_folds(tr, seed, f)
        rnd = random_bases(seed, f)
        score = {v: 0 for v in VARIANTS}
        for k in range(3):
            res = fit_split(tr[inner != k], tr[inner == k], rnd)
            for v in VARIANTS:
                score[v] = score[v] + np.nan_to_num(C.spear_cols(res[v], Y[tr[inner == k]]), nan=-1) / 3
        res = fit_split(tr, te, rnd)
        for i, v in enumerate(VARIANTS):
            pred[i, te] = res[v][:, int(np.argmax(score[v]))]
    np.savez_compressed(path, pred=pred)
    print("subspace seed", seed, flush=True)


for seed in C.SEEDS:
    run(seed)

P = np.stack([np.load(OUT / f"subspace__plain__{s}.npz")["pred"] for s in C.SEEDS], axis=1)  # var x seed x ad
ALL = np.ones(len(df), bool)
W = S.brand_weights(ALL)
full_rho = S.pooled(P[0], ALL)[0]
groups = {}
for i, (kind, k, side, d) in enumerate(VARIANTS):
    groups.setdefault((kind, k, side), []).append(i)
rows, boot = [], {}
for (kind, k, side), idx in groups.items():
    rho = [S.pooled(P[i], ALL)[0] for i in idx]
    btw = [S.between(P[i], b=10)[0] for i in idx]
    boot[kind, k, side] = np.mean([S.pooled_boot(P[i], W, ALL) for i in idx], axis=0)
    rows.append({"basis": kind, "k": k, "side": side, "draws": len(idx), "pooled_rho": float(np.mean(rho)),
                 "ci_low": S.ci(boot[kind, k, side])[0], "ci_high": S.ci(boot[kind, k, side])[1],
                 "draw_min": float(np.min(rho)), "draw_max": float(np.max(rho)), "between_rho": float(np.mean(btw)),
                 "fraction_of_full": float(np.mean(rho) / full_rho)})
    print(rows[-1], flush=True)
t = pd.DataFrame(rows)
t.to_csv(C.RES / "subspace.csv", index=False)
cmp_ = []
for k in KS:
    for side in ("in", "comp"):
        for ctrl in ("pca", "random"):
            d = boot["brand", k, side] - boot[ctrl, k, side]
            v = lambda kind: t[(t.basis == kind) & (t.k == k) & (t.side == side)].pooled_rho.iloc[0]
            cmp_.append({"k": k, "side": side, "control": ctrl, "brand_minus_control": v("brand") - v(ctrl),
                         "ci_low": S.ci(d)[0], "ci_high": S.ci(d)[1], "p": S.boot_p(d)})
cmp_ = pd.DataFrame(cmp_)
cmp_["p_holm"] = S.holm(cmp_.p)
cmp_.to_csv(C.RES / "subspace_vs_controls.csv", index=False)
led = [S.row(f"A6.{r.basis}.k{r.k}.{r.side}", r.pooled_rho, (r.ci_low, r.ci_high),
             aggregation=f"pooled, mean over seeds and {r.draws} draw(s); between={r.between_rho:.4f}; "
                         f"fraction of full={r.fraction_of_full:.3f}", source="results/subspace.csv",
             script="subspace.py") for r in t.itertuples()]
led += [S.row(f"A6.brand_minus_{r.control}.k{r.k}.{r.side}", r.brand_minus_control, (r.ci_low, r.ci_high),
              metric="Spearman difference", aggregation=f"paired brand bootstrap; Holm p={r.p_holm:.4f}",
              source="results/subspace_vs_controls.csv", script="subspace.py") for r in cmp_.itertuples()]
S.ledger("a6_subspace", led)
print("subspace complete")
