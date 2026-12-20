"""Fold sizes and brands per fold for every protocol (Appendix B), from the saved out-of-fold predictions and the metadata.
Writes results/fold_summary.csv. Independent of common.py."""
import glob
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "revision" / "results"
df = pd.concat([pd.read_parquet(ROOT / "data" / "metadata" / f"{s}-00000-of-00001.parquet") for s in ("train", "test")])
df = df[~df.video_id.isin([253, 1128])]
brand = df.set_index("video_id").ad_details.map(lambda d: re.sub(r"[^a-z0-9]", "", str(d.get("Brand", "")).lower()))
rows = []
for prot, label in [("random", "Random 5-fold"), ("plain", "Brand-disjoint (primary)"), ("strat", "Brand-disjoint, stratified"),
                    ("lobo", "Leave-one-brand-out")]:
    sizes, nbr, nf = [], [], []
    files = sorted(glob.glob(str(RES / "preds" / f"seven__{prot}__*.parquet")))
    for f in files:
        d = pd.read_parquet(f)
        d = d[d.model == "Text"].drop_duplicates("video_id")
        b = brand.loc[d.video_id].to_numpy()
        g = pd.DataFrame({"fold": d.fold.to_numpy(), "b": b}).groupby("fold")
        sizes += list(g.size())
        nbr += list(g.b.nunique())
        nf.append(g.ngroups)
    rows.append({"protocol": label, "seeds": len(files), "folds_per_seed": int(np.median(nf)),
                 "ads_min": int(min(sizes)), "ads_median": float(np.median(sizes)), "ads_max": int(max(sizes)),
                 "brands_min": int(min(nbr)), "brands_median": float(np.median(nbr)), "brands_max": int(max(nbr))})
pd.DataFrame(rows).to_csv(RES / "fold_summary.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))

# software versions actually used (the environment that produced the results)
import json
import platform
import importlib
ver = {"python": platform.python_version(), "platform": platform.system() + " " + platform.release()}
for mod in ("numpy", "pandas", "scipy", "sklearn", "torch", "transformers", "open_clip", "lightgbm", "matplotlib", "pyarrow"):
    try:
        ver[mod] = importlib.import_module(mod).__version__
    except Exception as e:  # pragma: no cover
        ver[mod] = "not installed"
try:
    import torch
    ver["cuda_available"] = bool(torch.cuda.is_available())
    ver["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
except Exception:
    pass
(RES / "software_versions.json").write_text(json.dumps(ver, indent=1))
print(ver)
