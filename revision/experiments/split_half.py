"""External check of the rater-count scenarios: split-half Spearman implied by each fitted model.

Harini et al. report a split-half Spearman of 0.77 for brand recall (human consistency). For every
rater-count scenario the fitted hierarchical Beta-Binomial model is used to draw latent p for all ads;
the n_i raters of each ad are split into halves of floor/ceil size and Spearman is taken between halves."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import stats as S
import psychometrics as P

sc, _ = P.scenarios()
fits = pd.read_csv(C.RES / "hierarchical_fit.csv").set_index("n_scenario")
R = 2000
rows = []
for name, n in sc.items():
    post = np.load(C.FEAT / f"posterior_{name}.npy")
    sim = P.Sim(n, post, fits.loc[name, "kappa"])
    gen = torch.Generator(device=C.DEV).manual_seed(2026)
    torch.manual_seed(2026)
    A, B = [], []
    for b, idx in enumerate(P.brands):
        _, p, _ = sim.draw(idx, b, R, gen)
        nn = torch.as_tensor(n[idx], device=C.DEV, dtype=torch.float32).expand(R, len(idx))
        odd = (nn % 2) * (torch.rand(nn.shape, device=C.DEV, generator=gen) < 0.5)
        n1 = torch.floor(nn / 2) + odd
        n2 = nn - n1
        A.append(torch.binomial(n1, p, generator=gen) / n1)
        B.append(torch.binomial(n2, p, generator=gen) / n2)
    a, b = P.Sim.midrank(torch.cat(A, 1)), P.Sim.midrank(torch.cat(B, 1))
    a = a - a.mean(1, keepdim=True)
    b = b - b.mean(1, keepdim=True)
    rho = ((a * b).sum(1) / torch.sqrt((a * a).sum(1) * (b * b).sum(1))).cpu().numpy()
    rows.append({"n_scenario": name, "mean_n": float(n.mean()), "split_half_spearman": float(rho.mean()),
                 "q025": float(np.percentile(rho, 2.5)), "q975": float(np.percentile(rho, 97.5))})
    print(rows[-1], flush=True)
t = pd.DataFrame(rows)
t.to_csv(C.RES / "split_half_implied.csv", index=False)
led = [S.row(f"X.splithalf.{r.n_scenario}", r.split_half_spearman, (r.q025, r.q975), split="simulation",
             metric="implied split-half Spearman", aggregation="mean and 2.5-97.5 percentiles of 2000 replicates",
             seeds="", source="results/split_half_implied.csv", script="split_half.py") for r in t.itertuples()]
S.ledger("x_splithalf", led)
