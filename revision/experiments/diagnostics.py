"""A9: brand probes, warm within-brand control, pairwise accuracy, industry prior, near-duplicates."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import stats as S

df, Y = C.load_meta(), S.Y
vid = df.video_id.to_numpy()
ALL = np.ones(len(df), bool)
SCRIPT = "diagnostics.py"


# ------------------------------------------------------------ brand probe
def logreg(A, B, lab, ncls, Cval):
    """Multinomial logistic regression (objective of sklearn: C*sum CE + 0.5||W||^2), LBFGS on GPU."""
    W = torch.zeros((A.shape[1], ncls), device="cuda", requires_grad=True)
    b = torch.zeros(ncls, device="cuda", requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=300, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-6, history_size=20)

    def closure():
        opt.zero_grad()
        loss = (Cval * torch.nn.functional.cross_entropy(A @ W + b, lab, reduction="sum") + 0.5 * (W ** 2).sum()) / len(lab)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return B @ W + b


def probe():
    idx = np.flatnonzero(S.GE5)
    lab_all = np.unique(S.BR[idx], return_inverse=True)[1]
    ncls = lab_all.max() + 1
    groups = df.youtube_id.to_numpy()[idx]
    lab = torch.as_tensor(lab_all, device="cuda")
    reps = {"Visual CLIP": "clip", "DINOv2": "dino", "VideoMAE": "vmae", "CLAP audio": "clap",
            "Text raw (TF-IDF)": "text_raw", "Text masked (TF-IDF)": "text_masked",
            "mpnet raw": "mpnet_raw", "mpnet masked": "mpnet"}
    mp_raw = None
    rows = [{"representation": "Majority class", "top1": np.bincount(lab_all).max() / len(idx), "balanced": 1 / ncls}]
    for name, key in reps.items():
        logits = torch.zeros((len(idx), ncls), device="cuda")
        chosen = []
        for tr, te in GroupKFold(5).split(idx, groups=groups):
            def data(a, b):
                if key.startswith("text_"):
                    vec = TfidfVectorizer(min_df=2, max_df=0.98, ngram_range=(1, 2), max_features=30000,
                                          sublinear_tf=True, dtype=np.float32)
                    t = df[key].to_numpy()[idx]
                    A = vec.fit_transform(t[a])
                    return (torch.as_tensor(A.toarray(), device="cuda"),
                            torch.as_tensor(vec.transform(t[b]).toarray(), device="cuda"))
                if key == "mpnet_raw":
                    z = np.load(C.FEAT / "mpnet_raw.npz")
                    X = z["features"]
                else:
                    X = C.feature(key)
                return (torch.as_tensor(X[idx][a], device="cuda"), torch.as_tensor(X[idx][b], device="cuda"))

            grid = [1.0, 10.0, 100.0, 1000.0]
            sc = np.zeros(len(grid))
            for itr, iva in GroupKFold(3).split(tr, groups=groups[tr]):
                A, B = data(tr[itr], tr[iva])
                for j, c in enumerate(grid):
                    sc[j] += float((logreg(A, B, lab[tr[itr]], ncls, c).argmax(1) == lab[tr[iva]]).float().mean())
            c = grid[int(sc.argmax())]
            chosen.append(c)
            A, B = data(tr, te)
            logits[te] = logreg(A, B, lab[tr], ncls, c)
        top = logits.topk(5, 1).indices
        hit1 = (top[:, 0] == lab).cpu().numpy()
        hit5 = (top == lab[:, None]).any(1).cpu().numpy()
        bal = np.mean([hit1[lab_all == k].mean() for k in range(ncls)])
        rows.append({"representation": name, "top1": hit1.mean(), "top5": hit5.mean(), "balanced": bal,
                     "C_chosen": " ".join(map(str, chosen))})
        print(rows[-1], flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(C.RES / "brand_probe.csv", index=False)
    led = []
    for r in t.to_dict("records"):
        for k in ("top1", "top5", "balanced"):
            if np.isfinite(r.get(k, np.nan)):
                led.append(S.row(f"A9.probe.{r['representation']}.{k}", r[k], population=f"{len(idx)} ads, {ncls} brands (>=5)",
                                 split="5-fold grouped by youtube_id", metric=f"{k} accuracy", aggregation="C tuned on inner folds",
                                 seeds="deterministic", source="results/brand_probe.csv", script=SCRIPT))
    S.ledger("a9_probe", led)


# ------------------------------------------------------------ warm within-brand control
def warm():
    idx = np.flatnonzero(S.GE5)
    yt = df.youtube_id.to_numpy()
    models = {"Visual": [{"clip": 1.0}], "Text": [{"tfidf": 1.0}], "Text+Visual": [{"tfidf": 1.0, "clip": v} for v in C.WV]}
    out = {m: [] for m in models}
    rows = []
    for seed in C.SEEDS[:5]:
        rng = np.random.default_rng(seed)
        fold = np.full(len(df), -1)
        for g in S.brand_groups(5):  # folds spread within each brand; duplicates of a video stay together
            vids = rng.permutation(np.unique(yt[g]))
            start = rng.integers(5)
            for j, v in enumerate(vids):
                fold[g[yt[g] == v]] = (start + j) % 5
        preds = {m: np.full(len(df), np.nan) for m in models}
        for f in range(5):
            te, tr = idx[fold[idx] == f], idx[fold[idx] != f]

            def demeaned(a):
                m = df.iloc[a].groupby("bkey").y.mean()
                return df.bkey.map(m).to_numpy(), m

            inner = C.greedy_group_folds(yt[tr], 3, np.random.default_rng([seed, f]))
            score = {m: 0 for m in models}
            for k in range(3):
                itr, iva = tr[inner != k], tr[inner == k]
                bm, table = demeaned(itr)
                iva = iva[df.bkey.iloc[iva].isin(table.index).to_numpy()]
                ks = C.kernels(["tfidf", "clip"], itr, iva)
                for m, grid in models.items():
                    s = np.stack([np.nan_to_num(C.spear_cols(C.ridge_path(ks, w, Y[itr] - bm[itr]), Y[iva] - bm[iva]), nan=-1)
                                  for w in grid])
                    score[m] = score[m] + s / 3
            bm, _ = demeaned(tr)
            ks = C.kernels(["tfidf", "clip"], tr, te)
            for m, grid in models.items():
                i, j = np.unravel_index(np.argmax(score[m]), score[m].shape)
                preds[m][te] = C.ridge_path(ks, grid[i], Y[tr] - bm[tr], C.ALPHAS[j:j + 1])[:, 0]
        for m in models:
            out[m].append(preds[m])
            rows.append(pd.DataFrame({"video_id": vid[idx], "model": m, "seed": seed, "y_hat": preds[m][idx]}))
        print("warm seed", seed, flush=True)
    pd.concat(rows).to_parquet(C.PREDS / "warm_within.parquet", index=False)
    res, led = [], []
    for m in models:
        w = S.within(np.stack(out[m]))
        w.pop("boot")
        res.append({"model": m, **w})
        led.append(S.row(f"A9.warm_within.{m}", w["rho"], (w["lo"], w["hi"]), "brands>=5", "warm: 5-fold within brand",
                         "weighted within-brand Spearman (brand-demeaned target)",
                         f"perm p={w['p_perm_one_sided']:.4f}; null p97.5={w['null_p975']:.4f}", "1001-1005",
                         "results/warm_within.csv", SCRIPT))
    pd.DataFrame(res).to_csv(C.RES / "warm_within.csv", index=False)
    S.ledger("a9_warm", led)


# ------------------------------------------------------------ pairwise accuracy
def pairwise():
    res, led = [], []
    for exp in ["seven", "strong", "combined", "finetune"]:
        if not (C.PREDS / f"{exp}__plain__1001.parquet").exists():
            continue
        preds, seeds = C.load_preds(exp, "plain")
        for m, P in preds.items():
            acc, ci_, n, nb = S.pairwise_accuracy(P)
            res.append({"experiment": exp, "model": m, "accuracy": acc, "ci_low": ci_[0], "ci_high": ci_[1],
                        "pairs": n, "brands": nb, "n_seeds": len(seeds)})
            led.append(S.row(f"A9.pairwise.{exp}.{m}", acc, ci_, f"{n} within-brand pairs, {nb} brands, |dy|>=0.28",
                             "plain", "pairwise accuracy", "mean over seeds; brand bootstrap",
                             f"{seeds[0]}-{seeds[-1]}", "results/pairwise.csv", SCRIPT))
    pd.DataFrame(res).to_csv(C.RES / "pairwise.csv", index=False)
    S.ledger("a9_pairwise", led)


# ------------------------------------------------------------ industry prior
def industry():
    ind = pd.read_csv(C.ROOT / "results" / "new" / "e7_ad_industry_assignments.csv").set_index("video_id").industry
    lab = ind.loc[vid].to_numpy()
    P = []
    for s in C.SEEDS:
        fold = C.folds("plain", s)
        p = np.zeros(len(df))
        for f in range(5):
            tr, te = fold != f, fold == f
            m = pd.Series(Y[tr]).groupby(lab[tr]).mean()
            p[te] = pd.Series(lab[te]).map(m).fillna(Y[tr].mean()).to_numpy()
        P.append(p)
        pd.DataFrame({"video_id": vid, "model": "Industry prior", "seed": s, "fold": fold, "y_hat": p,
                      "protocol": "plain"}).to_parquet(C.PREDS / f"industry__plain__{s}.parquet", index=False)
    P = np.stack(P)
    W = S.brand_weights(ALL)
    rho = S.pooled(P, ALL)[0]
    ci_ = S.ci(S.pooled_boot(P, W, ALL))
    bp, bci, _ = S.between(P)
    wi = S.within(P)
    pd.DataFrame([{"rho": rho, "ci_low": ci_[0], "ci_high": ci_[1], "between": bp, "between_lo": bci[0],
                   "between_hi": bci[1], "within": wi["rho"], "within_brands_excluded": wi["brands_excluded"]}]).to_csv(
        C.RES / "industry_prior.csv", index=False)
    S.ledger("a9_industry", [
        S.row("A9.industry_prior.pooled", rho, ci_, source="results/industry_prior.csv", script=SCRIPT),
        S.row("A9.industry_prior.between", bp, bci, "128 brands", metric="Spearman of brand means",
              source="results/industry_prior.csv", script=SCRIPT)])


# ------------------------------------------------------------ near-duplicates
def duplicates():
    z = np.load(C.ROOT / "features" / "openclip_vit_b32_laion2b" / "frame_features_fp16.npz")
    order = np.lexsort((z["frame_number"], z["video_id"]))
    vids = z["video_id"][order][::8]
    X = z["features"][order].astype(np.float32).reshape(len(vids), 8, -1)
    pos = {int(v): i for i, v in enumerate(vids)}
    F = torch.as_tensor(X[[pos[int(v)] for v in vid]], device="cuda")
    F = torch.nn.functional.normalize(F, dim=2)
    n = len(df)
    flat = F.reshape(n * 8, -1)
    A = torch.zeros((n, n), device="cuda")
    for i in range(0, n, 64):
        sim = F[i:i + 64].reshape(-1, F.shape[2]) @ flat.T  # (b*8, n*8)
        A[i:i + 64] = sim.reshape(-1, 8, n, 8).amax(3).mean(1)
    A = ((A + A.T) / 2).cpu().numpy()
    np.fill_diagonal(A, 0)
    br, yt = df.bkey.to_numpy(), df.youtube_id.to_numpy()
    I, J = np.triu_indices(n, 1)
    sim = A[I, J]
    pairs = pd.DataFrame({"a": vid[I], "b": vid[J], "sim": sim, "same_brand": br[I] == br[J],
                          "same_youtube": yt[I] == yt[J]})
    pairs[(pairs.sim >= 0.90) | pairs.same_youtube].sort_values("sim", ascending=False).to_csv(
        C.RES / "near_duplicate_pairs.csv", index=False)
    rows, led = [], []
    groupings = {}
    for thr in (0.98, 0.95, 0.90):
        sel = (sim >= thr) | (yt[I] == yt[J])
        cross = sel & (br[I] != br[J])
        # union-find over brand, duplicated video and near-duplicate edges
        parent = {b: b for b in np.unique(br)}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for a, b in zip(br[I][cross], br[J][cross]):
            parent[find(a)] = find(b)
        groups = np.array([find(b) for b in br])
        sizes = pd.Series(groups).value_counts()
        frac = []
        for s in C.SEEDS:
            fold = C.folds("plain", s)
            leak = np.zeros(n, bool)
            np.logical_or.at(leak, I[sel], fold[I[sel]] != fold[J[sel]])
            np.logical_or.at(leak, J[sel], fold[I[sel]] != fold[J[sel]])
            frac.append(leak.mean())
        rows.append({"threshold": thr, "pairs": int(sel.sum()), "cross_brand_pairs": int(cross.sum()),
                     "ads_with_cross_fold_duplicate_plain": float(np.mean(frac)), "groups": int(len(sizes)),
                     "largest_group_ads": int(sizes.iloc[0])})
        groupings[thr] = groups
    pd.DataFrame(rows).to_csv(C.RES / "near_duplicates.csv", index=False)
    print(pd.DataFrame(rows), flush=True)
    for r in rows:
        for k in ("pairs", "cross_brand_pairs", "ads_with_cross_fold_duplicate_plain", "largest_group_ads"):
            led.append(S.row(f"A9.neardup.{r['threshold']}.{k}", r[k], split="plain", metric=k,
                             aggregation="CLIP frame similarity (symmetric mean of max) or identical youtube_id",
                             source="results/near_duplicates.csv", script=SCRIPT))
    # sensitivity: plain protocol with near-duplicate groups kept together (threshold 0.95)
    models = {k: C.SEVEN[k] for k in ("Visual", "Text", "Text+Visual")}
    C.run_cv("dedup95", models, "plain", C.SEEDS, groups=groupings[0.95])
    new, _ = C.load_preds("dedup95", "plain")
    old, _ = C.load_preds("seven", "plain")
    W = S.brand_weights(ALL)
    for m in models:
        d = S.pooled_boot(old[m], W, ALL) - S.pooled_boot(new[m], W, ALL)
        a, b = S.pooled(old[m], ALL)[0], S.pooled(new[m], ALL)[0]
        led.append(S.row(f"A9.dedup95.{m}.pooled", b, split="plain, near-duplicate groups", source="preds/dedup95", script=SCRIPT))
        led.append(S.row(f"A9.dedup95.{m}.plain_minus_dedup", a - b, S.ci(d), split="plain vs grouped-duplicates",
                         metric="Spearman difference", aggregation="paired brand bootstrap", source="preds/dedup95", script=SCRIPT))
    S.ledger("a9_neardup", led)


if __name__ == "__main__":
    for step in sys.argv[1:]:
        globals()[step]()
