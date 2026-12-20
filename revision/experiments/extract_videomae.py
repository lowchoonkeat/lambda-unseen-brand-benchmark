"""VideoMAE (Kinetics-finetuned backbone) features: 4 clips x 16 frames per ad.

Each clip: centre of one quarter of the video, 16 frames sampled at 8 fps (~2 s), decoded with ffmpeg.
Feature per clip = mean of patch tokens followed by the checkpoint's fc_norm (the classifier's
penultimate representation). Resumable: one .npy per video in results/features/vmae_cache.
"""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from transformers import VideoMAEForVideoClassification

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "revision" / "results" / "features"
CACHE = OUT / "vmae_cache"
CACHE.mkdir(parents=True, exist_ok=True)
MODEL = "MCG-NJU/videomae-base-finetuned-kinetics"
N_CLIPS, T, FPS, S = 4, 16, 8, 224


def duration(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                        "default=noprint_wrappers=1:nokey=1", str(p)], capture_output=True, text=True)
    return float(r.stdout.strip())


def clip(p, start):
    cmd = ["ffmpeg", "-v", "error", "-threads", "2", "-ss", f"{start:.3f}", "-i", str(p), "-t", "3", "-an",
           "-vf", f"fps={FPS},scale={S}:{S}:force_original_aspect_ratio=increase,crop={S}:{S}",
           "-frames:v", str(T), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    r = subprocess.run(cmd, capture_output=True, timeout=300)
    a = np.frombuffer(r.stdout, np.uint8)
    n = a.size // (S * S * 3)
    if n == 0:
        return None
    a = a[: n * S * S * 3].reshape(n, S, S, 3)
    if n < T:  # short tail: repeat last frame
        a = np.concatenate([a, np.repeat(a[-1:], T - n, 0)])
    return a.copy()


def decode(item):
    vid, p = item
    try:
        d = duration(p)
        length = T / FPS
        clips = []
        for i in range(N_CLIPS):
            start = max(0.0, min((i + 0.5) * d / N_CLIPS - length / 2, d - length))
            c = clip(p, start)
            if c is None:
                c = clip(p, 0.0)
            if c is None:
                return vid, None, "no frames"
            clips.append(c)
        return vid, np.stack(clips), ""
    except Exception as e:  # recorded and reported
        return vid, None, repr(e)


def main():
    sys.path.insert(0, str(Path(__file__).parent))
    from common import load_meta
    ids = load_meta().video_id.tolist()
    media = {}
    for p in (ROOT / "data" / "videos").glob("*.mp4"):
        head = p.name.split("_")[0]
        if head.isdigit() and p.stat().st_size > 0:
            media[int(head)] = p
    todo = [(v, media[v]) for v in ids if v in media and not (CACHE / f"{v}.npy").exists()]
    print("to do", len(todo), "missing media", len([v for v in ids if v not in media]), flush=True)
    model = VideoMAEForVideoClassification.from_pretrained(MODEL, local_files_only=True).cuda().eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 1, 3, 1, 1)
    failures = []
    with ThreadPoolExecutor(8) as ex:
        for start in range(0, len(todo), 32):
            for vid, clips, err in ex.map(decode, todo[start:start + 32]):
                if clips is None:
                    failures.append((vid, err))
                    continue
                x = torch.from_numpy(clips).cuda().permute(0, 1, 4, 2, 3).float() / 255.0
                x = (x - mean) / std
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                    h = model.videomae(pixel_values=x).last_hidden_state.mean(1)
                    h = model.fc_norm(h)
                np.save(CACHE / f"{vid}.npy", h.float().cpu().numpy().astype(np.float16))
            print(f"{min(start + 32, len(todo))}/{len(todo)} failures={len(failures)}", flush=True)
    print("failures", failures)
    have = [v for v in ids if (CACHE / f"{v}.npy").exists()]
    feats = np.stack([np.load(CACHE / f"{v}.npy") for v in have])
    np.savez_compressed(OUT / "videomae_clips.npz", features=feats, video_id=np.array(have))
    print("saved", feats.shape, "missing", sorted(set(ids) - set(have)))


if __name__ == "__main__":
    main()
