"""Brand-cluster bootstrap, between/within decomposition, permutation null, ledger writer."""
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, pearsonr, kendalltau

import common as C

df = C.load_meta()
Y = df.y.to_numpy()
BR = np.unique(df.bkey, return_inverse=True)[1]
NB = np.bincount(BR)
GE5 = NB[BR] >= 5
B = 2000


def brand_weights(mask, b=B, seed=20261220, codes=None):
    """b x len(mask) matrix: multiplicity of each ad when brands present in mask are resampled."""
    codes = BR if codes is None else codes
    present = np.unique(codes[mask])
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(present), size=(b, len(present)))
    counts = np.stack([np.bincount(d, minlength=len(present)) for d in draws])
    col = np.full(codes.max() + 1, -1)
    col[present] = np.arange(len(present))
    W = np.zeros((b, len(codes)), np.float32)
    W[:, mask] = counts[:, col[codes[mask]]]
    return torch.as_tensor(W, device=C.DEV)


def _wranks(x, W):
    u, gid = np.unique(x, return_inverse=True)
    g = torch.as_tensor(gid, device=C.DEV)
    G = torch.zeros((W.shape[0], len(u)), device=C.DEV, dtype=torch.float64).index_add_(1, g, W.double())
    mid = G.cumsum(1) - G / 2 + 0.5
    return mid[:, g]


def wspear(x, y, W):
    """Weighted (= resampled with multiplicity) Spearman for every row of W."""
    out = []
    for i in range(0, W.shape[0], 500):
        w = W[i:i + 500].double()
        rx, ry = _wranks(x, w), _wranks(y, w)
        n = w.sum(1, keepdim=True)
        rx = rx - (w * rx).sum(1, keepdim=True) / n
        ry = ry - (w * ry).sum(1, keepdim=True) / n
        out.append((w * rx * ry).sum(1) / torch.sqrt((w * rx ** 2).sum(1) * (w * ry ** 2).sum(1)))
    return torch.cat(out).cpu().numpy()


def pooled_boot(P, W, mask, y=None):
    """Bootstrap distribution of the seed-averaged pooled Spearman on the ads in mask."""
    y = Y if y is None else y
    Wm = W[:, torch.as_tensor(mask, device=C.DEV)]
    return np.mean([wspear(p[mask], y[mask], Wm) for p in np.atleast_2d(P)], axis=0)


def pooled(P, mask, y=None):
    y = Y if y is None else y
    v = np.array([C.spear(p[mask], y[mask]) for p in np.atleast_2d(P)])
    return float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0


def ci(v, level=95):
    v = v[np.isfinite(v)]
    a = (100 - level) / 2
    return float(np.percentile(v, a)), float(np.percentile(v, 100 - a))


def boot_p(d):
    d = d[np.isfinite(d)]
    return float(min(1.0, 2 * min((np.sum(d <= 0) + 1) / (len(d) + 1), (np.sum(d >= 0) + 1) / (len(d) + 1))))


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


# ------------------------------------------------ between / within brand
def brand_groups(min_n=5):
    return [np.flatnonzero(BR == b) for b in range(len(NB)) if NB[b] >= min_n]


def between(P, min_n=5, b=B, y=None):
    """Spearman of brand-mean prediction vs brand-mean recall; CI by resampling brands."""
    y = Y if y is None else y
    g = brand_groups(min_n)
    ym = np.array([y[i].mean() for i in g])
    Pm = np.array([[p[i].mean() for i in g] for p in np.atleast_2d(P)])
    point = float(np.nanmean([C.spear(p, ym) for p in Pm]))
    rng = np.random.default_rng(5)
    W = torch.as_tensor(np.stack([np.bincount(rng.integers(len(g), size=len(g)), minlength=len(g))
                                  for _ in range(b)]).astype(np.float32), device=C.DEV)
    boot = np.mean([wspear(p, ym, W) for p in Pm], axis=0)
    return point, ci(boot), boot


def _zr(x):
    r = rankdata(x, axis=-1)
    r = r - r.mean(-1, keepdims=True)
    n = np.sqrt((r ** 2).sum(-1, keepdims=True))
    with np.errstate(invalid="ignore"):
        return r / n


def within(P, min_n=5, b=B, perms=10000, y=None, groups=None):
    """Ad-count-weighted within-brand Spearman, averaged over seeds.

    Brands with constant recall (or constant predictions in any seed) are undefined: excluded and
    counted. Returns dict with point, bootstrap CI, permutation null p97.5 and one-sided p."""
    y = Y if y is None else y
    groups = brand_groups(min_n) if groups is None else groups
    P = np.atleast_2d(P)
    rng = np.random.default_rng(11)
    zs, n, r = [], [], []
    excluded = 0
    for i in groups:
        zy = _zr(y[i])
        zp = _zr(P[:, i])
        if np.ptp(y[i]) == 0 or np.any(np.ptp(P[:, i], axis=1) == 0):
            excluded += 1
            continue
        mz = zp.mean(0)
        zs.append((mz, zy))
        n.append(len(i))
        r.append(float(mz @ zy))
    n, r = np.array(n, float), np.array(r)
    point = float((n * r).sum() / n.sum())
    draws = rng.integers(len(r), size=(b, len(r)))
    boot = (n[draws] * r[draws]).sum(1) / n[draws].sum(1)
    null = np.zeros(perms)
    for (mz, zy), k in zip(zs, n):
        perm = np.argsort(rng.random((perms, len(zy))), axis=1)
        null += k * (zy[perm] @ mz)
    null /= n.sum()
    lo, hi = ci(boot)
    return {"rho": point, "lo": lo, "hi": hi, "null_p975": float(np.percentile(null, 97.5)),
            "p_perm_one_sided": float((np.sum(null >= point) + 1) / (perms + 1)),
            "share_positive": float(np.mean(r > 0)), "brands_used": len(r), "brands_excluded": excluded,
            "boot": boot}


def pair_data(min_diff=0.28 - 1e-9, min_n=5):
    """Within-brand ad pairs whose rounded recall differs by at least 2/7 (0.28 after rounding)."""
    I, J, G = [], [], []
    for gi, idx in enumerate(brand_groups(min_n)):
        a, b = np.triu_indices(len(idx), 1)
        keep = np.abs(Y[idx[a]] - Y[idx[b]]) >= min_diff
        I += list(idx[a][keep])
        J += list(idx[b][keep])
        G += [gi] * int(keep.sum())
    return np.array(I), np.array(J), np.array(G)


def pairwise_accuracy(P, b=B):
    I, J, G = pair_data()
    P = np.atleast_2d(P)
    target = np.sign(Y[I] - Y[J])
    s = np.mean([(np.sign(p[I] - p[J]) == target) + 0.5 * (p[I] == p[J]) for p in P], axis=0)
    ng = G.max() + 1
    num, den = np.bincount(G, s, ng), np.bincount(G, minlength=ng).astype(float)
    keep = den > 0
    num, den = num[keep], den[keep]
    rng = np.random.default_rng(12)
    d = rng.integers(len(num), size=(b, len(num)))
    boot = num[d].sum(1) / den[d].sum(1)
    return float(s.mean()), ci(boot), len(I), int(keep.sum())


def metrics_row(P, mask, fold=None):
    y = Y[mask]
    P = np.atleast_2d(P)[:, mask]
    out = {"rmse": float(np.mean([np.sqrt(np.mean((p - y) ** 2)) for p in P])),
           "r2": float(np.mean([1 - np.mean((p - y) ** 2) / np.var(y) for p in P]))}
    out["pearson"] = float(np.mean([pearsonr(p, y)[0] for p in P]))
    out["kendall"] = float(np.mean([kendalltau(p, y)[0] for p in P]))
    return out


# ------------------------------------------------ ledger
def ledger(part, rows):
    d = C.RES / "ledger_parts"
    d.mkdir(exist_ok=True)
    cols = ["id", "value", "ci_low", "ci_high", "population", "split", "metric", "aggregation", "seeds",
            "source", "script"]
    pd.DataFrame(rows).reindex(columns=cols).to_csv(d / f"{part}.csv", index=False)


def row(id, value, ci_=(None, None), population="all 2181 ads", split="plain", metric="Spearman",
        aggregation="pooled, mean over seeds", seeds="1001-1020", source="", script=""):
    return {"id": id, "value": value, "ci_low": ci_[0], "ci_high": ci_[1], "population": population,
            "split": split, "metric": metric, "aggregation": aggregation, "seeds": seeds,
            "source": source, "script": script}
