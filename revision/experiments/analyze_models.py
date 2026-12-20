"""A7/A8 and extra tables: overall, between and within results with CIs, paired tests vs a reference."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import stats as S

df = C.load_meta()
ALL = np.ones(len(df), bool)
W = S.brand_weights(ALL)
SCRIPT = "analyze_models.py"


def table(exp, outname, ref=None, refname="Text+Visual"):
    """ref: {model: matrix} used for the paired difference, restricted to the same seeds."""
    preds, seeds = C.load_preds(exp, "plain")
    ref_preds, ref_seeds = C.load_preds("seven", "plain")
    idx = [ref_seeds.index(s) for s in seeds]
    rows, led = [], []
    base = ref_preds[refname][idx]
    base_boot = S.pooled_boot(base, W, ALL)
    stext = f"{seeds[0]}-{seeds[-1]}"
    for m, P in preds.items():
        rho, sd = S.pooled(P, ALL)
        boot = S.pooled_boot(P, W, ALL)
        d = boot - base_boot
        bp, bci, _ = S.between(P)
        w = S.within(P)
        folds = [C.folds("plain", s) for s in seeds]
        fm = np.mean([np.nanmean([C.spear(p[f == k], S.Y[f == k]) for k in range(5)]) for p, f in zip(P, folds)])
        rows.append({"model": m, "pooled_rho": rho, "sd_seeds": sd, "ci_low": S.ci(boot)[0], "ci_high": S.ci(boot)[1],
                     "foldmean_rho": fm, **S.metrics_row(P, ALL), "between": bp, "between_lo": bci[0], "between_hi": bci[1],
                     "within": w["rho"], "within_lo": w["lo"], "within_hi": w["hi"], "within_perm_p": w["p_perm_one_sided"],
                     "within_null_p975": w["null_p975"], "within_brands_excluded": w["brands_excluded"],
                     f"diff_vs_{refname}": rho - S.pooled(base, ALL)[0], "diff_lo": S.ci(d)[0], "diff_hi": S.ci(d)[1],
                     "diff_p": S.boot_p(d), "seeds": stext})
    t = pd.DataFrame(rows)
    t["diff_p_holm"] = S.holm(t.diff_p)
    t.to_csv(C.RES / f"{outname}.csv", index=False)
    src = f"results/{outname}.csv"
    for r in t.to_dict("records"):
        m = r["model"]
        led.append(S.row(f"{outname}.{m}.pooled", r["pooled_rho"], (r["ci_low"], r["ci_high"]), seeds=stext, source=src, script=SCRIPT))
        led.append(S.row(f"{outname}.{m}.foldmean", r["foldmean_rho"], seeds=stext, aggregation="mean of 5 fold rho, over seeds",
                         source=src, script=SCRIPT))
        led.append(S.row(f"{outname}.{m}.between", r["between"], (r["between_lo"], r["between_hi"]), "128 brands >=5 ads",
                         metric="Spearman of brand means", seeds=stext, source=src, script=SCRIPT))
        led.append(S.row(f"{outname}.{m}.within", r["within"], (r["within_lo"], r["within_hi"]), "brands >=5 ads",
                         metric="weighted within-brand Spearman", seeds=stext,
                         aggregation=f"perm p={r['within_perm_p']:.4f}; null p97.5={r['within_null_p975']:.4f}", source=src, script=SCRIPT))
        led.append(S.row(f"{outname}.{m}.minus_{refname}", r[f"diff_vs_{refname}"], (r["diff_lo"], r["diff_hi"]),
                         metric="Spearman difference", seeds=stext,
                         aggregation=f"paired brand bootstrap; p={r['diff_p']:.4f}; Holm={r['diff_p_holm']:.4f}", source=src, script=SCRIPT))
    S.ledger(outname, led)
    print(outname)
    print(t[["model", "pooled_rho", "ci_low", "ci_high", "between", "within", "within_lo", "within_hi"]].to_string(index=False))


def combined():
    """A7 (d), pre-specified: average of the fine-tuned CLIP and the inner-selected fusion predictions."""
    ft, seeds = C.load_preds("finetune", "plain")
    st, st_seeds = C.load_preds("strong", "plain")
    vid = df.video_id.to_numpy()
    for i, s in enumerate(seeds):
        p = (ft["CLIP-finetuned"][i] + st["AllBlocks"][st_seeds.index(s)]) / 2
        pd.DataFrame({"video_id": vid, "model": "Combined", "fold": C.folds("plain", s), "y_hat": p,
                      "protocol": "plain", "seed": s}).to_parquet(C.PREDS / f"combined__plain__{s}.parquet", index=False)


def finetune_vs_frozen():
    ft, seeds = C.load_preds("finetune", "plain")
    d = S.pooled_boot(ft["CLIP-finetuned"], W, ALL) - S.pooled_boot(ft["CLIP-frozen-init"], W, ALL)
    v = S.pooled(ft["CLIP-finetuned"], ALL)[0] - S.pooled(ft["CLIP-frozen-init"], ALL)[0]
    S.ledger("a7_ft_vs_frozen", [S.row("A7.finetune_minus_frozen", v, S.ci(d), metric="Spearman difference",
                                       aggregation=f"paired brand bootstrap; p={S.boot_p(d):.4f}", seeds="1001-1005",
                                       source="preds/finetune", script=SCRIPT)])


if __name__ == "__main__":
    for step in sys.argv[1:]:
        if step == "combined":
            combined()
            table("combined", "a7_combined")
        elif step == "finetune":
            finetune_vs_frozen()
            table("finetune", "a7_finetune")
        elif step == "strong":
            table("strong", "a7_strong")
        elif step == "nonlinear":
            table("nonlinear", "a8_nonlinear")
        elif step == "extra":
            table("pooling", "extra_pooling")
            table("mask_none", "extra_mask_none")
            table("mask_exact", "extra_mask_exact")
