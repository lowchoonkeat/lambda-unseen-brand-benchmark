"""A7 (c): fine-tune the last transformer block(s) of the cached CLIP ViT-B/32 inside each training fold.

Frames are passed once through the frozen part; the input of the last two blocks is cached. The linear
head starts at the frozen-feature ridge solution fitted on the same training ads, so epoch 0 is the
frozen baseline. Configuration and number of epochs are chosen on three brand-grouped inner folds by
mean Spearman; the model is then refitted on the whole outer training fold."""
import copy
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import open_clip
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).parent))
import common as C

df = C.load_meta()
y = torch.as_tensor(df.y.to_numpy(), dtype=torch.float32, device="cuda")
vid = df.video_id.to_numpy()
SEEDS = C.SEEDS[:5]
EPOCHS = 8
BS = 32
CONFIGS = [(1, 1e-5), (2, 3e-6)]  # (number of unfrozen blocks, learning rate of blocks)

model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
vis = model.visual.cuda().eval()
del model


def load(v):
    d = C.ROOT / "data" / "keyframes_8" / str(v)
    frames = sorted(d.glob("frame_*.jpg"))
    assert len(frames) == 8, (v, len(frames))
    return torch.stack([preprocess(Image.open(f).convert("RGB")) for f in frames])


cache, captured = None, {}
hook = vis.transformer.resblocks[-2].register_forward_pre_hook(lambda m, a: captured.__setitem__("x", a[0]))
t0 = time.time()
with ThreadPoolExecutor(8) as ex, torch.inference_mode():
    for s in range(0, len(vid), 32):
        x = torch.stack(list(ex.map(load, vid[s:s + 32]))).flatten(0, 1).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            vis(x)
        h = captured["x"]
        if h.shape[0] != x.shape[0]:
            h = h.transpose(0, 1)
        if cache is None:
            cache = torch.empty((len(vid), 8) + h.shape[1:], dtype=torch.float16)
        cache[s:s + 32] = h.reshape(-1, 8, *h.shape[1:]).half().cpu()
hook.remove()
cache = cache.cuda()
# output of block -2 (frozen when only the last block is trained), so that block is not re-run
cache1 = torch.empty_like(cache)
_blk = copy.deepcopy(vis.transformer.resblocks[-2]).float()
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
    for s in range(0, len(vid), 32):
        cache1[s:s + 32] = _blk(cache[s:s + 32].flatten(0, 1).float()).reshape(-1, 8, *cache.shape[2:]).half()
del _blk
print("cached tokens", tuple(cache.shape), f"{time.time() - t0:.0f}s", flush=True)
batch_first = True


def block_call(blk, h):
    return blk(h)


class Net(torch.nn.Module):
    def __init__(self, n_blocks, w, b):
        super().__init__()
        self.n = n_blocks
        self.blocks = torch.nn.ModuleList([copy.deepcopy(vis.transformer.resblocks[i]).float() for i in (-2, -1)])
        self.ln = copy.deepcopy(vis.ln_post).float()
        self.proj = torch.nn.Parameter(vis.proj.detach().clone().float())
        self.head = torch.nn.Linear(512, 1).cuda()
        with torch.no_grad():
            self.head.weight[0] = w
            self.head.bias[0] = b
        for p in self.parameters():
            p.requires_grad_(False)
        for blk in self.blocks[2 - n_blocks:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for p in self.head.parameters():
            p.requires_grad_(True)

    def forward(self, idx):
        h = (cache1 if self.n == 1 else cache)[torch.as_tensor(idx, device="cuda")].flatten(0, 1).float()
        with torch.autocast("cuda", dtype=torch.float16):
            for blk in self.blocks[2 - self.n:]:
                h = blk(h)
            f = self.ln(h[:, 0]) @ self.proj
        f = torch.nn.functional.normalize(f.float(), dim=1).reshape(len(idx), 8, -1).mean(1)
        return self.head(torch.nn.functional.normalize(f, dim=1))[:, 0]


@torch.inference_mode()
def predict(net, idx):
    return torch.cat([net(idx[s:s + 64]) for s in range(0, len(idx), 64)]).cpu().numpy()


X = torch.as_tensor(C.feature("clip"), device="cuda")


def ridge_init(tr, inner):
    """Frozen ridge (alpha chosen on the same inner folds) -> head weights."""
    res = C.nested_ridge({"Visual": [{"clip": 1.0}]}, tr, tr[:2], inner)
    alpha = res["Visual"][1]["alpha"]
    A, t = X[tr].double(), y[tr].double()
    mx, mt = A.mean(0), t.mean()
    A = A - mx
    w = torch.linalg.solve(A.T @ A + alpha * torch.eye(512, device="cuda", dtype=torch.float64), A.T @ (t - mt))
    return w.float(), (mt - mx @ w).float(), alpha


def train(tr, ev, config, epochs, w, b, seed):
    """Return predictions on ev after 0..epochs epochs, shape (epochs+1, len(ev))."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_blocks, lr = config
    net = Net(n_blocks, w, b).train(False)
    opt = torch.optim.AdamW([{"params": [p for p in net.blocks.parameters() if p.requires_grad], "lr": lr},
                             {"params": net.head.parameters(), "lr": 1e-4}], weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda")
    out = [predict(net, ev)]
    for _ in range(epochs):
        order = rng.permutation(tr)
        for s in range(0, len(order), BS):
            idx = order[s:s + BS]
            loss = torch.nn.functional.mse_loss(net(idx), y[idx])
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        out.append(predict(net, ev))
    return np.stack(out)


yn = df.y.to_numpy()
for seed in SEEDS:
    path = C.PREDS / f"finetune__plain__{seed}.parquet"
    if path.exists():
        continue
    fold = C.folds("plain", seed)
    rows, hp = [], []
    for f in range(5):
        t0 = time.time()
        te, tr = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
        inner = C.inner_folds(tr, seed, f)
        scores = np.zeros((len(CONFIGS), EPOCHS + 1))
        for k in range(3):
            itr, iva = tr[inner != k], tr[inner == k]
            w, b, _ = ridge_init(itr, C.inner_folds(itr, seed, 10 + k))
            for c, config in enumerate(CONFIGS):
                P = train(itr, iva, config, EPOCHS, w, b, seed * 100 + f)
                scores[c] += np.array([C.spear(p, yn[iva]) for p in P]) / 3
        c, e = np.unravel_index(np.argmax(scores), scores.shape)
        w, b, alpha = ridge_init(tr, inner)
        P = train(tr, te, CONFIGS[c], int(e), w, b, seed * 100 + f)
        for name, pred in [("CLIP-finetuned", P[-1]), ("CLIP-frozen-init", P[0])]:
            rows.append(pd.DataFrame({"video_id": vid[te], "model": name, "fold": f, "y_hat": pred}))
        hp.append({"fold": f, "n_blocks": CONFIGS[c][0], "lr": CONFIGS[c][1], "epochs": int(e), "ridge_alpha": alpha,
                   "inner_score": scores[c, e], "inner_score_epoch0": scores[c, 0]})
        print(seed, f, hp[-1], f"{time.time() - t0:.0f}s", flush=True)
    d = pd.concat(rows)
    d["protocol"], d["seed"] = "plain", seed
    pd.DataFrame(hp).assign(seed=seed).to_csv(path.with_suffix(".hp.csv"), index=False)
    d.to_parquet(path, index=False)
print("finetune complete")
