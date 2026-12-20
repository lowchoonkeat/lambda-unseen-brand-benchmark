"""A3: ICC(1) of brand under stated estimators, with and without industry."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import stats as S

df = C.load_meta()
ind = pd.read_csv(C.ROOT / "results" / "new" / "e7_ad_industry_assignments.csv").set_index("video_id").industry
df = df.assign(industry=ind.loc[df.video_id].to_numpy())
# one industry per brand (majority of its ads) so that brand is nested in industry
maj = df.groupby("bkey").industry.agg(lambda s: s.mode().iloc[0])
df["brand_industry"] = df.bkey.map(maj)
agree = float((df.industry == df.brand_industry).mean())


def anova(y, g):
    d = pd.DataFrame({"y": y, "g": g})
    a = d.groupby("g").y.agg(["mean", "size", "var"])
    N, K = len(d), len(a)
    msb = float((a["size"] * (a["mean"] - d.y.mean()) ** 2).sum() / (K - 1))
    msw = float(((d.y - d.g.map(a["mean"])) ** 2).sum() / (N - K))
    k0 = (N - (a["size"] ** 2).sum() / N) / (K - 1)
    return {"icc": (msb - msw) / (msb + (k0 - 1) * msw), "MSB": msb, "MSW": msw, "F": msb / msw,
            "k0": float(k0), "eta2": float((a["size"] * (a["mean"] - d.y.mean()) ** 2).sum() / ((d.y - d.y.mean()) ** 2).sum()),
            "df1": K - 1, "df2": N - K}


def mixed(y, g, X, reml):
    """y = X b + u_g + e, profile likelihood over lambda = var_u / var_e."""
    y = np.asarray(y, float)
    groups = [np.flatnonzero(g == k) for k in np.unique(g)]
    N, p = X.shape

    def parts(lam):
        XtX, Xty, yty, logdet = np.zeros((p, p)), np.zeros(p), 0.0, 0.0
        for i in groups:
            n = len(i)
            c = lam / (1 + n * lam)
            sx, sy = X[i].sum(0), y[i].sum()
            XtX += X[i].T @ X[i] - c * np.outer(sx, sx)
            Xty += X[i].T @ y[i] - c * sx * sy
            yty += y[i] @ y[i] - c * sy * sy
            logdet += np.log1p(n * lam)
        b = np.linalg.solve(XtX, Xty)
        rss = yty - b @ Xty
        dof = N - p if reml else N
        nll = dof * np.log(rss / dof) + logdet + (np.linalg.slogdet(XtX)[1] if reml else 0)
        return nll, rss / dof

    res = minimize(lambda t: parts(np.exp(t[0]))[0], [0.0], method="Nelder-Mead",
                   options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 2000})
    lam = float(np.exp(res.x[0]))
    s2e = parts(lam)[1]
    return {"icc": lam / (1 + lam), "var_brand": lam * s2e, "var_within": s2e}


y = df.y.to_numpy()
g = np.unique(df.bkey, return_inverse=True)[1]
ones = np.ones((len(df), 1))
X_ind = np.column_stack([ones, pd.get_dummies(df.brand_industry, drop_first=True).to_numpy(float)])
rows = []
for name, est in [("ANOVA (method of moments)", anova(y, g)), ("ML random intercept", mixed(y, g, ones, False)),
                  ("REML random intercept", mixed(y, g, ones, True)),
                  ("REML random intercept + industry fixed effects", mixed(y, g, X_ind, True)),
                  ("ANOVA on industry-demeaned recall (ad-level industry)",
                   anova(y - df.groupby("industry").y.transform("mean").to_numpy(), g)),
                  ("ANOVA on industry-demeaned recall (brand-level industry)",
                   anova(y - df.groupby("brand_industry").y.transform("mean").to_numpy(), g)),
                  ("ANOVA official train only", anova(y[df.split == "train"], g[df.split == "train"]))]:
    rows.append({"estimator": name, **est})
# brand-cluster bootstrap CI for the ANOVA estimator (resampled brands are treated as distinct)
rng = np.random.default_rng(3)
groups = [np.flatnonzero(g == k) for k in np.unique(g)]
boot = []
for _ in range(2000):
    d = rng.integers(len(groups), size=len(groups))
    idx = np.concatenate([groups[i] for i in d])
    lab = np.concatenate([np.full(len(groups[i]), j) for j, i in enumerate(d)])
    boot.append(anova(y[idx], lab)["icc"])
lo, hi = S.ci(np.array(boot))
rows[0]["ci_low"], rows[0]["ci_high"] = lo, hi
rows[0]["industry_majority_agreement"] = agree
ind_eta = anova(y, df.industry.to_numpy())["eta2"]
rows.append({"estimator": "industry alone: eta2 on ad-level industry", "eta2": ind_eta})
pd.DataFrame(rows).to_csv(C.RES / "icc.csv", index=False)
led = [S.row(f"A3.icc.{r['estimator']}", r.get("icc", r.get("eta2")), (r.get("ci_low"), r.get("ci_high")),
             "2181 ads, 263 brands (industry = CLIP zero-shot label, 10 classes)", "none", "ICC(1)",
             r["estimator"], "", "results/icc.csv", "icc.py") for r in rows]
S.ledger("a3_icc", led)
print(pd.DataFrame(rows).to_string())
