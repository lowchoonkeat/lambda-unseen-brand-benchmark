"""Descriptive facts and derived table entries cited in the text (nothing typed by hand)."""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import stats as S

df = C.load_meta()
raw = {s: len(pd.read_parquet(C.ROOT / "data" / "metadata" / f"{s}-00000-of-00001.parquet")) for s in ("train", "test")}
size = df.groupby("bkey").size()
tr, te = df[df.split == "train"], df[df.split == "test"]
facts = {"raw_train_rows": raw["train"], "raw_test_rows": raw["test"], "raw_total": sum(raw.values()),
         "analysed_ads": len(df), "analysed_train": len(tr), "analysed_test": len(te), "brands": len(size),
         "train_brands": tr.bkey.nunique(), "test_brands": te.bkey.nunique(),
         "brands_ge5": int((size >= 5).sum()), "ads_ge5": int(size[size >= 5].sum()),
         "brands_lt5": int((size < 5).sum()), "ads_lt5": int(size[size < 5].sum()),
         "largest_brand_ads": int(size.max()), "test_ads_shared_brand": int(te.bkey.isin(set(tr.bkey)).sum()),
         "test_share_shared_pct": float(100 * te.bkey.isin(set(tr.bkey)).mean()),
         "recall_mean": df.y.mean(), "recall_sd": df.y.std(), "ceiling_pct": float(100 * (df.y == 1).mean())}
lobo = pd.read_csv(C.RES / "lobo_trainsize.csv").set_index("population")
facts["lobo_80pct_train_rho"] = lobo.loc["all", "lobo_80pct_train"]
facts["lobo_80pct_mean_n_train"] = lobo.loc["all", "mean_n_train_80"]
pd.DataFrame(list(facts.items()), columns=["fact", "value"]).to_csv(C.RES / "data_facts.csv", index=False)
led = [S.row(f"X.fact.{k}", float(v), split="none", metric=k, aggregation="", seeds="",
             source="results/data_facts.csv", script="facts.py") for k, v in facts.items()]
u = pd.read_csv(C.RES / "upper_bounds.csv")
h = u[(u.n_scenario == "min_denominator_ge5") & (u.rater_model == "binomial") & (u.kappa_used == "kappa")
      & (u.statistic == "ensemble")]
for r in h.to_dict("records"):
    led.append(S.row(f"X.upper_headline.{r['model']}", r["upper_bound_rho_L_one_sided_97.5"], population="brands>=5",
                     metric="upper bound, headline scenario", aggregation="seed-averaged prediction; one-sided 2.5%",
                     source="results/upper_bounds.csv", script="facts.py"))
for k in ("mde_80", "power_at_0.10", "power_at_0.15", "null_threshold_p975"):
    led.append(S.row(f"X.headline.{k}", h[k].iloc[0], population="brands>=5", split="simulation", metric=k,
                     aggregation="min-denominator>=5 binomial scenario", seeds="",
                     source="results/upper_bounds.csv", script="facts.py"))
S.ledger("x_facts", led)
for k, v in facts.items():
    print(k, v)
