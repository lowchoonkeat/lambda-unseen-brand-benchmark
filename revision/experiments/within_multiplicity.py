"""Holm correction of the within-brand permutation p-values over every model evaluated on the plain protocol."""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import stats as S

d = pd.read_csv(C.RES / "decomposition.csv")
rows = [{"model": f"seven.{r.model}", "within": r.within_rho, "p": r.within_p_perm_one_sided}
        for r in d[d.protocol == "plain"].itertuples()]
for f in ["a7_strong", "a7_finetune", "a7_combined", "a8_nonlinear"]:
    for r in pd.read_csv(C.RES / f"{f}.csv").to_dict("records"):
        rows.append({"model": f"{f}.{r['model']}", "within": r["within"], "p": r["within_perm_p"]})
t = pd.DataFrame(rows)
t["p_holm"] = S.holm(t.p)
t.to_csv(C.RES / "within_multiplicity.csv", index=False)
S.ledger("a3_within_holm", [S.row("A3.within.n_models_tested", len(t), source="results/within_multiplicity.csv", script="within_multiplicity.py"),
                             S.row("A3.within.min_holm_p", float(t.p_holm.min()), split="plain",
                                   metric="Holm-adjusted one-sided permutation p",
                                   aggregation=f"smallest, model {t.model[t.p.idxmin()]}", source="results/within_multiplicity.csv",
                                   script="within_multiplicity.py")])
print(t.sort_values("p").head(5).to_string(index=False))
