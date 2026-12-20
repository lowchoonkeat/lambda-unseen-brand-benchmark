"""A4 (measurement audit) and A5 (hierarchical Beta-Binomial model, power, Neyman upper bound).

Model (per rater-count scenario, k_i = round(y_i * n_i)):
    mu_b ~ Beta(m0*c0, (1-m0)*c0);  p_i | mu_b ~ Beta(mu_b*kappa, (1-mu_b)*kappa);  k_i ~ Bin(n_i, p_i)
Fitted by marginal maximum likelihood (mu_b integrated on a grid).
Simulation: Gaussian copula within brand. p_i = F^-1(Phi(z_i)); prediction s_i = r*z_i + sqrt(1-r^2)*e_i,
r = 2 sin(pi*rho_L/6), so that the latent Spearman correlation between s and p is rho_L.
Usage: python psychometrics.py [fit|bounds]   (bounds reads out-of-fold predictions)
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, logsumexp
from scipy.stats import beta as betadist

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import stats as S

df, Y = C.load_meta(), S.Y
N = len(Y)
SCRIPT = "psychometrics.py"
values, counts = np.unique(Y, return_counts=True)


def feasible(v, nmax=50):
    return [n for n in range(1, nmax + 1) if any(abs(round(k / n, 2) - v) < 1e-9 for k in range(n + 1))]


def scenarios():
    mind1 = np.array([feasible(v)[0] for v in Y])
    mind5 = np.array([next(n for n in feasible(v) if n >= 5) for v in Y])
    out = {"min_denominator_ge5": mind5, "fixed_6": np.full(N, 6), "fixed_7": np.full(N, 7),
           "fixed_10": np.full(N, 10), "fixed_20": np.full(N, 20)}
    amb = np.array([sum(n in feasible(v) for n in (5, 6, 7, 8)) != 1 for v in Y])  # ambiguous fractions
    rng = np.random.default_rng(2026)
    mixed = mind5.copy()
    pool = mind5[~amb]
    for i in np.flatnonzero(amb):
        ok = [n for n in (5, 6, 7, 8, 9, 10) if n in feasible(Y[i])] or [mind5[i]]
        p = np.array([np.sum(pool == n) + 1 for n in ok], float)
        mixed[i] = rng.choice(ok, p=p / p.sum())
    out["mixed_imputed"] = mixed
    return out, mind1


# ------------------------------------------------------------------ A4
def audit():
    vt = pd.DataFrame([{"value": v, "count": int(c), "smallest_n": feasible(v)[0],
                        "smallest_n_ge5": next(n for n in feasible(v) if n >= 5),
                        "feasible_n_le20": " ".join(map(str, [n for n in feasible(v) if n <= 20]))}
                       for v, c in zip(values, counts)])
    vt.to_csv(C.RES / "recall_values.csv", index=False)
    sc, mind1 = scenarios()
    mu, vobs = Y.mean(), Y.var(ddof=1)
    g = df.bkey.to_numpy()
    means = df.groupby("bkey").y.transform("mean").to_numpy()
    msw = ((Y - means) ** 2).sum() / (N - len(np.unique(g)))
    rows = []
    for name, n in {**sc, "min_denominator_any": mind1}.items():
        m = np.mean(1.0 / n)
        for d in (0.5, 0.75, 1.0, 1.25, 1.5):
            if d * m >= 1:
                continue
            vp = (vobs - d * mu * (1 - mu) * m) / (1 - d * m)
            noise = vobs - vp
            R, Rw = vp / vobs, 1 - noise / msw
            rows.append({"n_scenario": name, "design_effect": d, "mean_n": float(n.mean()), "mean_inv_n": m,
                         "var_latent": vp, "noise_var": noise, "noise_share_total": noise / vobs,
                         "noise_share_within": noise / msw, "reliability_total": R,
                         "pearson_ceiling_total": np.sqrt(max(R, 0)), "pearson_ceiling_within": np.sqrt(max(Rw, 0))})
    t = pd.DataFrame(rows)
    t.to_csv(C.RES / "noise_scenarios.csv", index=False)
    info = {"n_unique_values": len(values), "var_obs": vobs, "mean": mu, "msw_within": msw,
            "share_at_1": float(np.mean(Y == 1)), "n_at_1": int(np.sum(Y == 1)), "n_at_0": int(np.sum(Y == 0)),
            "count_not_6_or_7": int(sum(c for v, c in zip(values, counts) if not ({6, 7} & set(feasible(v))))),
            "values_not_6_or_7": [float(v) for v in values if not ({6, 7} & set(feasible(v)))]}
    (C.RES / "measurement_info.json").write_text(json.dumps(info, indent=1))
    led = [S.row(f"A4.info.{k}", v if not isinstance(v, list) else len(v), split="none", metric=k, aggregation="",
                 seeds="", source="results/measurement_info.json", script=SCRIPT) for k, v in info.items()]
    base = t[t.n_scenario != "min_denominator_any"]
    for col in ["noise_share_total", "noise_share_within", "pearson_ceiling_total", "pearson_ceiling_within"]:
        for label, sub in [("binomial_d1", base[base.design_effect == 1]), ("all_n_and_design_effects", base)]:
            led.append(S.row(f"A4.range.{col}.{label}", float(sub[col].median()), (float(sub[col].min()), float(sub[col].max())),
                             split="none", metric=f"{col} (value=median, interval=min..max)",
                             aggregation="moment decomposition across scenarios", seeds="",
                             source="results/noise_scenarios.csv", script=SCRIPT))
    S.ledger("a4_noise", led)


# ------------------------------------------------------------------ hierarchical fit
GRID = (np.arange(400) + 0.5) / 400
brands = [np.flatnonzero(S.BR == b) for b in range(len(S.NB))]


def brand_loglik(kappa, k, n, deff=1.0):
    """log P(k_i | mu) for every ad and grid point."""
    a, b = GRID * kappa, (1 - GRID) * kappa
    out = np.empty((N, len(GRID)))
    for kk, nn in set(zip(k, n)):
        sel = (k == kk) & (n == nn)
        out[sel] = gammaln(nn + 1) - gammaln(kk + 1) - gammaln(nn - kk + 1) + betaln(kk + a, nn - kk + b) - betaln(a, b)
    return out


def fit(n):
    k = np.rint(Y * n).astype(int)

    def brand_ll(theta):
        m0, c0, kap = 1 / (1 + np.exp(-theta[0])), np.exp(theta[1]), np.exp(theta[2])
        prior = betadist.logpdf(GRID, m0 * c0, (1 - m0) * c0)
        prior -= logsumexp(prior)
        ll = brand_loglik(kap, k, n)
        return np.stack([prior + ll[i].sum(0) for i in brands]), kap

    nll = lambda t: -logsumexp(brand_ll(t)[0], axis=1).sum()
    res = minimize(nll, [0.5, np.log(6), np.log(10)], method="Nelder-Mead",
                   options={"maxiter": 600, "xatol": 1e-4, "fatol": 1e-6})
    # profile likelihood interval for kappa (other parameters re-optimised)
    def prof(lk):
        r = minimize(lambda t: nll([t[0], t[1], lk]), res.x[:2], method="Nelder-Mead",
                     options={"maxiter": 250, "xatol": 1e-3, "fatol": 1e-4})
        return r.fun - res.fun - 1.92

    ends = []
    for sign in (-1, 1):
        lo, step = res.x[2], 0.2
        hi = lo + sign * step
        while prof(hi) < 0 and abs(hi - res.x[2]) < 4:
            lo, hi = hi, hi + sign * step
        for _ in range(8):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if prof(mid) < 0 else (lo, mid)
        ends.append(float(np.exp((lo + hi) / 2)))
    ll, kap = brand_ll(res.x)
    post = np.exp(ll - logsumexp(ll, axis=1, keepdims=True))
    m0, c0 = 1 / (1 + np.exp(-res.x[0])), np.exp(res.x[1])
    var_b = m0 * (1 - m0) / (c0 + 1)
    var_w = (m0 * (1 - m0) - var_b) / (kap + 1)
    info = {"m0": float(m0), "c0": float(c0), "kappa": float(kap), "kappa_lo": ends[0], "kappa_hi": ends[1],
            "latent_var_between": float(var_b), "latent_var_within": float(var_w),
            "latent_icc": float(var_b / (var_b + var_w)), "loglik": float(-res.fun)}
    return info, post


# ------------------------------------------------------------------ simulation
MU_G = np.linspace(0.005, 0.995, 100)
U_G = np.linspace(0, 1, 2001)


class Sim:
    def __init__(self, n, post, kappa, tau=0.0, min_n=5, seed=1):
        self.groups = [i for i in brands if len(i) >= min_n]
        self.ids = [b for b in range(len(brands)) if len(brands[b]) >= min_n]
        u = np.clip(U_G, 1e-6, 1 - 1e-6)
        self.table = torch.as_tensor(np.nan_to_num(betadist.ppf(u[None, :], MU_G[:, None] * kappa,
                                                               (1 - MU_G[:, None]) * kappa)), device=C.DEV,
                                     dtype=torch.float32)
        self.post = torch.as_tensor(post, device=C.DEV, dtype=torch.float32)
        self.n, self.tau, self.seed = n, tau, seed

    def draw(self, idx, b, S_, gen):
        """latent copula z, latent p and observed y for brand b, S_ replicates."""
        m = len(idx)
        gi = torch.multinomial(self.post[b], S_, replacement=True, generator=gen)
        mu = torch.as_tensor(GRID, device=C.DEV, dtype=torch.float32)[gi]
        mi = torch.clamp(((mu - 0.005) / 0.99 * 99).round().long(), 0, 99)
        z = torch.randn(S_, m, device=C.DEV, generator=gen)
        ui = (torch.special.ndtr(z) * 2000).round().long()
        p = self.table[mi[:, None], ui]
        pp = p
        if self.tau > 0:  # correlated raters: beta-binomial response probability, design effect 1+(n-1)tau
            c = (1 - self.tau) / self.tau
            a = torch.clamp(p * c, 1e-4)
            bb = torch.clamp((1 - p) * c, 1e-4)
            ga, gb = torch._standard_gamma(a), torch._standard_gamma(bb)
            pp = torch.nan_to_num(ga / (ga + gb), nan=0.5)
        n = torch.as_tensor(self.n[idx], device=C.DEV, dtype=torch.float32).expand(S_, m)
        y = torch.binomial(n, pp, generator=gen) / n
        return z, p, y

    @staticmethod
    def midrank(x):
        s = torch.sort(x, dim=1).values.contiguous()
        x = x.contiguous()
        return (torch.searchsorted(s, x) + torch.searchsorted(s, x, right=True) + 1).float() / 2

    def statistic(self, rho_L, S_=20000):
        gen = torch.Generator(device=C.DEV).manual_seed(self.seed)
        torch.manual_seed(self.seed)
        r = 2 * np.sin(np.pi * rho_L / 6)
        num = torch.zeros(S_, device=C.DEV)
        den = torch.zeros(S_, device=C.DEV)
        for idx, b in zip(self.groups, self.ids):
            z, _, y = self.draw(idx, b, S_, gen)
            s = r * z + np.sqrt(1 - r * r) * torch.randn(z.shape, device=C.DEV, generator=gen)
            a, o = self.midrank(s), self.midrank(y)
            a = a - a.mean(1, keepdim=True)
            o = o - o.mean(1, keepdim=True)
            d = torch.sqrt((a * a).sum(1) * (o * o).sum(1))
            ok = d > 0
            rho = torch.where(ok, (a * o).sum(1) / torch.where(ok, d, torch.ones_like(d)), torch.zeros_like(d))
            num += len(idx) * rho * ok
            den += len(idx) * ok
        return (num / den).cpu().numpy()

    def ceilings(self, S_=2000, pair_min=0.28 - 1e-9):
        """Oracle predictor = latent p: Spearman and Pearson ceilings (overall, within) and pairwise accuracy."""
        gen = torch.Generator(device=C.DEV).manual_seed(self.seed + 1)
        torch.manual_seed(self.seed + 1)
        allp, ally = [], []
        num = torch.zeros(S_, device=C.DEV)
        den = torch.zeros_like(num)
        nump = torch.zeros_like(num)
        hit = torch.zeros_like(num)
        tot = torch.zeros_like(num)
        for b, idx in enumerate(brands):
            z, p, y = self.draw(idx, b, S_, gen)
            allp.append(p)
            ally.append(y)
            if len(idx) < 5:
                continue
            for kind, a, o in (("s", self.midrank(p), self.midrank(y)), ("p", p, y)):
                a = a - a.mean(1, keepdim=True)
                o = o - o.mean(1, keepdim=True)
                d = torch.sqrt((a * a).sum(1) * (o * o).sum(1))
                ok = d > 1e-9
                rho = torch.where(ok, (a * o).sum(1) / torch.where(ok, d, torch.ones_like(d)), torch.zeros_like(d))
                if kind == "s":
                    num += len(idx) * rho * ok
                    den += len(idx) * ok
                else:
                    nump += len(idx) * rho * ok
            i, j = torch.triu_indices(len(idx), len(idx), 1, device=C.DEV)
            dy = y[:, i] - y[:, j]
            keep = dy.abs() >= pair_min
            agree = torch.sign(p[:, i] - p[:, j]) == torch.sign(dy)
            hit += (agree & keep).sum(1)
            tot += keep.sum(1)
        P, O = torch.cat(allp, 1), torch.cat(ally, 1)

        def corr(a, o):
            a = a - a.mean(1, keepdim=True)
            o = o - o.mean(1, keepdim=True)
            return float(((a * o).sum(1) / torch.sqrt((a * a).sum(1) * (o * o).sum(1))).mean())

        return {"spearman_ceiling_total": corr(self.midrank(P), self.midrank(O)), "pearson_ceiling_total": corr(P, O),
                "spearman_ceiling_within": float((num / den).mean()), "pearson_ceiling_within": float((nump / den).mean()),
                "pairwise_oracle_accuracy": float((hit / tot).mean())}


def run_fit():
    audit()
    sc, _ = scenarios()
    fits, ceil = [], []
    for name, n in sc.items():
        info, post = fit(n)
        np.save(C.FEAT / f"posterior_{name}.npy", post)
        fits.append({"n_scenario": name, **info})
        print(name, info, flush=True)
        for tau_name, tau in [("binomial", 0.0), ("overdispersed_tau0.1", 0.1)]:
            sim = Sim(n, post, info["kappa"], tau)
            ceil.append({"n_scenario": name, "rater_model": tau_name, **sim.ceilings()})
    pd.DataFrame(fits).to_csv(C.RES / "hierarchical_fit.csv", index=False)
    c = pd.DataFrame(ceil)
    c.to_csv(C.RES / "ceilings_simulated.csv", index=False)
    led = []
    for f in fits:
        for k in ["kappa", "latent_var_within", "latent_var_between", "latent_icc"]:
            ci_ = (f["kappa_lo"], f["kappa_hi"]) if k == "kappa" else (None, None)
            led.append(S.row(f"A5.fit.{f['n_scenario']}.{k}", f[k], ci_, split="none", metric=k,
                             aggregation="marginal ML", seeds="", source="results/hierarchical_fit.csv", script=SCRIPT))
    for col in c.columns[2:]:
        led.append(S.row(f"A4.sim.{col}", float(c[col].median()), (float(c[col].min()), float(c[col].max())),
                         split="simulation", metric=f"{col} (value=median, interval=min..max over scenarios)",
                         aggregation="oracle = latent p, mean of 2000 replicates", seeds="",
                         source="results/ceilings_simulated.csv", script=SCRIPT))
    S.ledger("a4_sim", led)


# ------------------------------------------------------------------ A5 bounds
GRID_RHO = np.round(np.arange(0, 0.805, 0.01), 2)


def observed(P):
    """Weighted within-brand Spearman of one prediction vector (same exclusion rule as the simulation)."""
    num = den = 0.0
    for i in brands:
        if len(i) >= 5:
            r = C.spear(P[i], Y[i])
            if np.isfinite(r):
                num += len(i) * r
                den += len(i)
    return num / den


def run_bounds(targets):
    sc, _ = scenarios()
    fits = pd.read_csv(C.RES / "hierarchical_fit.csv").set_index("n_scenario")
    obs = {}
    for exp, model, label in targets:
        preds, seeds = C.load_preds(exp, "plain")
        P = preds[model]
        obs[label] = {"ensemble": observed(P.mean(0)), "mean_over_seeds": float(np.mean([observed(p) for p in P]))}
    power, bounds = [], []
    variants = [(s, "binomial", 0.0, "kappa") for s in sc]
    variants += [("min_denominator_ge5", "overdispersed_tau0.1", 0.1, "kappa"),
                 ("min_denominator_ge5", "binomial", 0.0, "kappa_lo"),
                 ("min_denominator_ge5", "binomial", 0.0, "kappa_hi")]
    for name, rm, tau, kkey in variants:
        post = np.load(C.FEAT / f"posterior_{name}.npy")
        sim = Sim(sc[name], post, fits.loc[name, kkey], tau)
        T = {r: sim.statistic(r) for r in GRID_RHO}
        thr = float(np.percentile(T[0.0], 97.5))
        pw = np.array([np.mean(T[r] > thr) for r in GRID_RHO])
        above = np.flatnonzero(pw >= 0.8)
        mde = float(GRID_RHO[above[0]]) if len(above) else np.nan
        for r, p in zip(GRID_RHO, pw):
            power.append({"n_scenario": name, "rater_model": rm, "kappa_used": kkey, "rho_L": r, "power": p,
                          "mean_stat": float(T[r].mean()), "sd_stat": float(T[r].std()),
                          "q025": float(np.percentile(T[r], 2.5)), "q975": float(np.percentile(T[r], 97.5)), "threshold": thr})
        for label, o in obs.items():
            for kind, t in o.items():
                tail = np.array([np.mean(T[r] <= t) for r in GRID_RHO])
                ok = np.flatnonzero(tail >= 0.025)
                ub = float(GRID_RHO[ok[-1]]) if len(ok) else 0.0
                bounds.append({"model": label, "statistic": kind, "observed": t, "n_scenario": name,
                               "rater_model": rm, "kappa_used": kkey, "kappa": fits.loc[name, kkey],
                               "upper_bound_rho_L_one_sided_97.5": ub, "bound_at_grid_edge": ub >= GRID_RHO[-1],
                               "null_threshold_p975": thr, "mde_80": mde,
                               "power_at_0.10": float(pw[10]), "power_at_0.15": float(pw[15]), "power_at_0.20": float(pw[20])})
        print(name, rm, kkey, "thr", round(thr, 4), "mde", mde, flush=True)
    pd.DataFrame(power).to_csv(C.RES / "power_curves.csv", index=False)
    b = pd.DataFrame(bounds)
    b.to_csv(C.RES / "upper_bounds.csv", index=False)
    led = []
    for (m, kind), g in b.groupby(["model", "statistic"]):
        led.append(S.row(f"A5.upper_bound.{m}.{kind}", float(g["upper_bound_rho_L_one_sided_97.5"].max()),
                         (float(g["upper_bound_rho_L_one_sided_97.5"].min()), float(g["upper_bound_rho_L_one_sided_97.5"].max())),
                         "brands>=5", "plain", "upper bound on latent within-brand Spearman, one-sided alpha=2.5%",
                         f"value=weakest (largest) bound over scenarios; interval=min..max; observed={g.observed.iloc[0]:.4f}",
                         "1001-1020", "results/upper_bounds.csv", SCRIPT))
    for col in ["mde_80", "power_at_0.10", "power_at_0.15", "power_at_0.20", "null_threshold_p975"]:
        led.append(S.row(f"A5.{col}", float(b[col].median()), (float(b[col].min()), float(b[col].max())), "brands>=5",
                         "simulation", col, "value=median, interval=min..max over scenarios; one-sided alpha=2.5%",
                         "", "results/upper_bounds.csv", SCRIPT))
    S.ledger("a5_bounds", led)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        run_fit()
    else:
        targets = [("seven", "Text+Visual", "Text+Visual"), ("seven", "Visual", "Visual"), ("seven", "Text", "Text")]
        if (C.PREDS / "strong__plain__1001.parquet").exists():
            targets += [("strong", "AllBlocks", "AllBlocks")]
        if (C.PREDS / "combined__plain__1001.parquet").exists():
            targets += [("combined", "Combined", "Combined")]
        run_bounds(targets)
