"""Calibration checks for the one-sided 97.5% upper bound on the latent within-brand Spearman correlation.

Reuses Sim and the fitted hierarchical models from psychometrics.py (results/hierarchical_fit.csv, posterior_*.npy);
nothing is refitted and no existing result is changed.

1. copula: noiseless statistic (within-brand rank of the prediction against the rank of the latent p) against target rho_L.
2. coverage: share of fresh replicates (seed differs from the one that builds the tail grid) whose bound is >= true rho_L,
   data and assumed model equal (tau = 0 for every rater-count scenario, and the correlated-rater model).
3. robustness: same, but data come from another scenario / kappa / correlated raters while the bound assumes the headline model.
4. tail probability against rho_L at the observed values: monotone? accepted set an interval? bounds reproduced?
5. model fit: predictive distribution of share at 1, share at 0, overall variance and within-brand mean square.
Usage: python bound_calibration.py
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import stats as S
import psychometrics as P

SCRIPT = "bound_calibration.py"
GRID_SEED, DATA_SEED = 1, 4242
RHOS = [0.0, 0.05, 0.10, 0.15, 0.20]
R_COV = 10000          # replicates per (data model, true rho)
R_GRID = 20000         # replicates per grid point, as in psychometrics.py
R_FIT = 2000
ALPHA = 0.025

sc, _ = P.scenarios()
fits = pd.read_csv(C.RES / "hierarchical_fit.csv").set_index("n_scenario")
HEAD = "min_den_ge5"
# label -> (scenario, tau, kappa column)
VARS = {HEAD: ("min_denominator_ge5", 0.0, "kappa"), "fixed_6": ("fixed_6", 0.0, "kappa"),
        "fixed_7": ("fixed_7", 0.0, "kappa"), "fixed_10": ("fixed_10", 0.0, "kappa"),
        "fixed_20": ("fixed_20", 0.0, "kappa"), "mixed_imputed": ("mixed_imputed", 0.0, "kappa"),
        "min_den_ge5_tau0.1": ("min_denominator_ge5", 0.1, "kappa"),
        "min_den_ge5_kappa_lo": ("min_denominator_ge5", 0.0, "kappa_lo"),
        "min_den_ge5_kappa_hi": ("min_denominator_ge5", 0.0, "kappa_hi")}
MATCHED = [HEAD, "fixed_6", "fixed_7", "fixed_10", "fixed_20", "mixed_imputed", "min_den_ge5_tau0.1"]


def make_sim(label, seed):
    name, tau, kk = VARS[label]
    post = np.load(C.FEAT / f"posterior_{name}.npy")
    return P.Sim(sc[name], post, fits.loc[name, kk], tau, seed=seed)


rows = []


def add(check, metric, data, assumed, rho, n, value, se=np.nan, target=np.nan, note=""):
    rows.append({"check": check, "metric": metric, "data_variant": data, "assumed_variant": assumed, "rho_L": rho,
                 "n_rep": n, "value": value, "mc_se": se, "target": target, "note": note})


def noiseless(sim, rho_L, S_=5000):
    """Same weighting and brands as Sim.statistic, but ranks of the latent p instead of the observed y."""
    gen = torch.Generator(device=C.DEV).manual_seed(sim.seed)
    torch.manual_seed(sim.seed)
    r = 2 * np.sin(np.pi * rho_L / 6)
    num = torch.zeros(S_, device=C.DEV)
    den = torch.zeros(S_, device=C.DEV)
    for idx, b in zip(sim.groups, sim.ids):
        z, p, _ = sim.draw(idx, b, S_, gen)
        s = r * z + np.sqrt(1 - r * r) * torch.randn(z.shape, device=C.DEV, generator=gen)
        a, o = sim.midrank(s), sim.midrank(p)
        a, o = a - a.mean(1, keepdim=True), o - o.mean(1, keepdim=True)
        d = torch.sqrt((a * a).sum(1) * (o * o).sum(1))
        ok = d > 0
        rho = torch.where(ok, (a * o).sum(1) / torch.where(ok, d, torch.ones_like(d)), torch.zeros_like(d))
        num += len(idx) * rho * ok
        den += len(idx) * ok
    return (num / den).cpu().numpy()


def bounds_from(grid_sorted, t):
    """Largest grid rho whose tail probability P(T_rho <= t) is at least ALPHA (0 if none), for every t."""
    tails = np.stack([np.searchsorted(g, t, side="right") / len(g) for g in grid_sorted])   # (grid, reps)
    ok = tails >= ALPHA
    last = np.where(ok.any(0), len(P.GRID_RHO) - 1 - np.argmax(ok[::-1], axis=0), -1)
    return np.where(last >= 0, P.GRID_RHO[np.clip(last, 0, None)], 0.0)


def main():
    t0 = time.time()
    # ---------------- 1 copula
    for lab in (HEAD, "fixed_10", "min_den_ge5_tau0.1"):
        sim = make_sim(lab, DATA_SEED)
        for r in RHOS:
            v = noiseless(sim, r)
            add("1_copula", "mean noiseless within-brand statistic", lab, lab, r, len(v), float(v.mean()),
                float(v.std(ddof=1) / np.sqrt(len(v))), r)
    print("copula done", round(time.time() - t0), flush=True)

    # ---------------- tail grids (same seed and size as psychometrics.py) and fresh data statistics
    grids, data = {}, {}
    for lab in VARS:
        sim = make_sim(lab, GRID_SEED)
        grids[lab] = [np.sort(sim.statistic(r, R_GRID)) for r in P.GRID_RHO]
        sd = make_sim(lab, DATA_SEED)
        data[lab] = {r: sd.statistic(r, R_COV) for r in RHOS}
        print("grid+data", lab, round(time.time() - t0), flush=True)

    # ---------------- 2 coverage (matched) and 3 robustness (headline bound, other data)
    for lab in VARS:
        for r in RHOS:
            for assumed, check in ((lab, "2_coverage_matched"), (HEAD, "3_coverage_headline_bound")):
                if check == "2_coverage_matched" and lab not in MATCHED:
                    continue
                if check == "3_coverage_headline_bound" and lab == HEAD:
                    continue
                b = bounds_from(grids[assumed], data[lab][r])
                cov = float(np.mean(b >= r - 1e-9))
                se = float(np.sqrt(cov * (1 - cov) / len(b)))
                add(check, "coverage of one-sided 97.5% bound", lab, assumed, r, len(b), cov, se, 1 - ALPHA,
                    f"mean bound {b.mean():.3f}")

    # ---------------- 4 monotonicity at the observed values, reproduction of upper_bounds.csv
    ub = pd.read_csv(C.RES / "upper_bounds.csv")
    names = {v[0] + "|" + str(v[1]) + "|" + v[2]: k for k, v in VARS.items()}
    for _, rw in ub.iterrows():
        key = rw.n_scenario + "|" + str(0.1 if rw.rater_model.startswith("over") else 0.0) + "|" + rw.kappa_used
        lab = names[key]
        t = rw.observed
        tail = np.array([np.mean(g <= t) for g in grids[lab]])
        acc = tail >= ALPHA
        first_rej = np.argmax(~acc) if (~acc).any() else len(acc)
        inc = np.diff(tail)
        mine = float(P.GRID_RHO[np.flatnonzero(acc)[-1]]) if acc.any() else 0.0
        add("4_monotonicity", "grid points above the first rejected one that are accepted again", lab, lab, np.nan,
            R_GRID, int(acc[first_rej:].sum()), np.nan, 0, f"{rw.model}/{rw.statistic}; max upward step {inc.max():.4f}")
        add("4_monotonicity", "recomputed bound minus stored bound", lab, lab, np.nan, R_GRID,
            mine - rw["upper_bound_rho_L_one_sided_97.5"], np.nan, 0, f"{rw.model}/{rw.statistic}")
    print("coverage/monotonicity done", round(time.time() - t0), flush=True)

    # ---------------- 5 model fit
    info = json.loads((C.RES / "measurement_info.json").read_text())
    Y = S.Y
    obs = {"share at 1": info["share_at_1"], "share at 0": info["n_at_0"] / len(Y), "overall variance": info["var_obs"],
           "within-brand mean square": info["msw_within"]}
    nb = len(P.brands)
    for lab in VARS:
        sim = make_sim(lab, DATA_SEED + 1)
        gen = torch.Generator(device=C.DEV).manual_seed(99)
        s1 = s0 = sy = syy = ssw = torch.zeros(R_FIT, device=C.DEV)
        for b, idx in enumerate(P.brands):
            _, _, y = sim.draw(idx, b, R_FIT, gen)
            s1 = s1 + (y >= 1 - 1e-6).sum(1)
            s0 = s0 + (y <= 1e-6).sum(1)
            sy = sy + y.sum(1)
            syy = syy + (y * y).sum(1)
            ssw = ssw + ((y - y.mean(1, keepdim=True)) ** 2).sum(1)
        N = len(Y)
        pred = {"share at 1": s1 / N, "share at 0": s0 / N, "overall variance": (syy - sy * sy / N) / (N - 1),
                "within-brand mean square": ssw / (N - nb)}
        for k, v in pred.items():
            v = v.cpu().numpy()
            add("5_model_fit", k, lab, lab, np.nan, R_FIT, float(v.mean()), float(v.std(ddof=1)), obs[k],
                f"pred 2.5%={np.percentile(v, 2.5):.4f} 97.5%={np.percentile(v, 97.5):.4f}; observed at predictive quantile {np.mean(v <= obs[k]):.3f}")
    print("fit done", round(time.time() - t0), flush=True)

    t = pd.DataFrame(rows)
    t.to_csv(C.RES / "bound_calibration.csv", index=False)
    led = []
    for r in t.itertuples():
        if r.check == "4_monotonicity":
            continue
        rid = f"B1.{r.check}.{r.metric.split(' of ')[0].replace(' ', '_')}.{r.data_variant}"
        if r.check == "3_coverage_headline_bound":
            rid += f".bound_assumes_{r.assumed_variant}"
        if not np.isnan(r.rho_L):
            rid += f".rho{r.rho_L:.2f}"
        led.append(S.row(rid, float(r.value), (None, None), "brands>=5", "simulation", r.metric,
                         f"{r.check}; target={r.target}; mc_se={r.mc_se:.4f}; n_rep={r.n_rep}; {r.note}", "",
                         "results/bound_calibration.csv", SCRIPT))
    m4 = t[t.check == "4_monotonicity"]
    for metric, g in m4.groupby("metric"):
        led.append(S.row("B1.4_monotonicity." + metric.split(" ")[0] + "." + ("regained" if "again" in metric else "recomputed_minus_stored"),
                         float(g.value.abs().max()), (float(g.value.min()), float(g.value.max())), "brands>=5", "simulation",
                         metric, f"max |value| over {len(g)} model/variant/statistic combinations; interval=min..max", "",
                         "results/bound_calibration.csv", SCRIPT))
    S.ledger("b1_bound_calibration", led)
    print("done", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
