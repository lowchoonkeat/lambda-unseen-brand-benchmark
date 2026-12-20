"""all-mpnet-base-v2 embeddings of the brand-masked text (and of the raw text, for the probe only).

Long descriptions are split into 382-token windows; token-mean embeddings are averaged over windows
weighted by window length, then L2-normalised. No fitting on the data."""
import sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from common import load_meta, FEAT

MODEL = "sentence-transformers/all-mpnet-base-v2"
tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModel.from_pretrained(MODEL, local_files_only=True).cuda().eval()
df = load_meta()


def embed(text):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    windows = [ids[i:i + 382] for i in range(0, max(len(ids), 1), 382)]
    seqs = [[tok.cls_token_id] + w + [tok.sep_token_id] for w in windows]
    out = []
    for i in range(0, len(seqs), 16):
        chunk = seqs[i:i + 16]
        L = max(map(len, chunk))
        x = torch.tensor([s + [tok.pad_token_id] * (L - len(s)) for s in chunk]).cuda()
        m = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in chunk]).cuda()
        with torch.inference_mode():
            h = model(input_ids=x, attention_mask=m).last_hidden_state
        out.append((h * m[..., None]).sum(1))
    total = torch.cat(out).sum(0) / sum(map(len, seqs))
    return torch.nn.functional.normalize(total, dim=0).cpu().numpy()


for col, name in [("text_masked", "mpnet_masked"), ("text_raw", "mpnet_raw")]:
    X = np.stack([embed(t) for t in df[col]]).astype(np.float32)
    np.savez_compressed(FEAT / f"{name}.npz", features=X, video_id=df.video_id.to_numpy())
    print(name, X.shape)
