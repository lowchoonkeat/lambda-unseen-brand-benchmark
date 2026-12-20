"""A8: non-linear heads with inner-CV tuning under the plain brand-disjoint protocol (seeds 1001-1005).

Inputs (dims): Text = TF-IDF -> TruncatedSVD(256) fitted on the training ads of each split;
Visual = CLIP mean (512); Concat8 = 8 frame embeddings (4096); Text+Visual = 256 + 512.
Heads: Ridge (alpha grid), LightGBM (num_leaves x min_child_samples, number of trees),
MLP with MSE and MLP with pairwise logistic (RankNet) loss (hidden x weight decay, number of epochs).
Every choice is made on three brand-grouped inner folds by mean Spearman."""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).parent))
import common as C

warnings.filterwarnings("ignore")
df = C.load_meta()
Y, vid = df.y.to_numpy(), df.video_id.to_numpy()
text = df.text_masked.to_numpy()
SEEDS = C.SEEDS[:5]
ROUNDS = list(range(50, 601, 50))
EVERY, EPOCHS = 5, 150
INPUTS = ["Text", "Visual", "Concat8", "Text+Visual"]


def inputs(tr, te):
    vec = TfidfVectorizer(min_df=2, max_df=0.98, ngram_range=(1, 2), max_features=30000, sublinear_tf=True)
    A, B = vec.fit_transform(text[tr]), vec.transform(text[te])
    svd = TruncatedSVD(256, random_state=0)
    Ta, Tb = svd.fit_transform(A).astype(np.float32), svd.transform(B).astype(np.float32)
    V, Q = C.feature("clip"), C.feature("concat8")
    return {"Text": (Ta, Tb), "Visual": (V[tr], V[te]), "Concat8": (Q[tr], Q[te]),
            "Text+Visual": (np.hstack([Ta, V[tr]]), np.hstack([Tb, V[te]]))}


def ridge(A, B, t, _=None):
    Kt = C.center(*C.linear_kernel(A, B))
    return C.ridge_path({"x": Kt}, {"x": 1.0}, t).T  # (configs, n_te)


def gbm(A, B, t, _=None):
    out = []
    for leaves in (7, 31):
        for mc in (10, 50):
            m = lgb.train({"objective": "regression", "learning_rate": 0.02, "num_leaves": leaves,
                           "min_child_samples": mc, "feature_fraction": 0.3, "bagging_fraction": 0.8,
                           "bagging_freq": 1, "lambda_l2": 1.0, "verbosity": -1, "seed": 0, "num_threads": 8},
                          lgb.Dataset(A, t), num_boost_round=ROUNDS[-1])
            out += [m.predict(B, num_iteration=r) for r in ROUNDS]
    return np.stack(out)


def mlp(A, B, t, rank):
    mu, sd = A.mean(0), A.std(0).mean() + 1e-8  # common scale factor, keeps L2 geometry
    a = torch.as_tensor((A - mu) / sd, device="cuda")
    b = torch.as_tensor((B - mu) / sd, device="cuda")
    tt = torch.as_tensor(t, dtype=torch.float32, device="cuda")
    out = []
    for hidden in (64, 256):
        for wd in (1e-2, 1e-1):
            torch.manual_seed(0)
            net = torch.nn.Sequential(torch.nn.Linear(a.shape[1], hidden), torch.nn.LayerNorm(hidden),
                                      torch.nn.GELU(), torch.nn.Dropout(0.3), torch.nn.Linear(hidden, 1)).cuda()
            with torch.no_grad():
                net[-1].bias.fill_(0.0 if rank else float(tt.mean()))
            opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=wd)
            for ep in range(1, EPOCHS + 1):
                net.train()
                if rank:
                    s = net(a)[:, 0]
                    diff = tt[:, None] - tt[None, :]
                    pos = diff > 1e-6
                    loss = torch.nn.functional.softplus(-(s[:, None] - s[None, :]))[pos].mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                else:
                    for idx in torch.randperm(len(a), device="cuda").split(128):
                        loss = torch.nn.functional.mse_loss(net(a[idx])[:, 0], tt[idx])
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                if ep % EVERY == 0:
                    net.eval()
                    with torch.no_grad():
                        out.append(net(b)[:, 0].cpu().numpy())
    return np.stack(out)


HEADS = {"Ridge": (ridge, False), "LightGBM": (gbm, False), "MLP": (mlp, False), "RankNet": (mlp, True)}

for seed in SEEDS:
    path = C.PREDS / f"nonlinear__plain__{seed}.parquet"
    if path.exists():
        continue
    fold = C.folds("plain", seed)
    rows, hp = [], []
    for f in range(5):
        te, tr = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
        inner = C.inner_folds(tr, seed, f)
        scores = {}
        for k in range(3):
            itr, iva = tr[inner != k], tr[inner == k]
            X = inputs(itr, iva)
            for name in INPUTS:
                for head, (fn, flag) in HEADS.items():
                    P = fn(X[name][0], X[name][1], Y[itr], flag)
                    s = np.nan_to_num(C.spear_cols(P.T, Y[iva]), nan=-1)
                    scores[name, head] = scores.get((name, head), 0) + s / 3
        X = inputs(tr, te)
        for name in INPUTS:
            for head, (fn, flag) in HEADS.items():
                best = int(np.argmax(scores[name, head]))
                P = fn(X[name][0], X[name][1], Y[tr], flag)
                rows.append(pd.DataFrame({"video_id": vid[te], "model": f"{head}|{name}", "fold": f, "y_hat": P[best]}))
                hp.append({"model": f"{head}|{name}", "fold": f, "input_dim": X[name][0].shape[1], "config_index": best,
                           "inner_score": float(scores[name, head][best])})
        print("seed", seed, "fold", f, flush=True)
    d = pd.concat(rows)
    d["protocol"], d["seed"] = "plain", seed
    pd.DataFrame(hp).assign(seed=seed).to_csv(path.with_suffix(".hp.csv"), index=False)
    d.to_parquet(path, index=False)
print("nonlinear complete")
