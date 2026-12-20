from pathlib import Path
import argparse, json, time
import numpy as np
import torch
import open_clip
from PIL import Image
from torch.utils.data import Dataset, DataLoader

class FrameDataset(Dataset):
    def __init__(self, root, preprocess):
        self.preprocess = preprocess
        self.items = []
        for folder in sorted(Path(root).iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 10**9):
            if folder.is_dir() and folder.name.isdigit():
                frames = sorted(folder.glob('frame_*.jpg'))
                if len(frames) == 8:
                    self.items.extend((int(folder.name), i + 1, p) for i, p in enumerate(frames))
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        video_id, frame_no, path = self.items[i]
        with Image.open(path) as im:
            image = self.preprocess(im.convert('RGB'))
        return image, video_id, frame_no, str(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', default='data/keyframes_8')
    ap.add_argument('--output', default='features/openclip_vit_b32_laion2b')
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--model', default='ViT-B-32')
    ap.add_argument('--pretrained', default='laion2b_s34b_b79k')
    args = ap.parse_args()

    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device != 'cuda': raise RuntimeError('CUDA GPU is required for this run.')
    torch.backends.cudnn.benchmark = True
    model, _, preprocess = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained, device=device)
    model.eval()
    ds = FrameDataset(args.frames, preprocess)
    if len(ds) != 17464: raise RuntimeError(f'Expected 17464 frames, found {len(ds)}')
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0)
    all_features=[]; all_ids=[]; all_frame=[]; all_paths=[]; start=time.time()
    with torch.inference_mode():
        for step, (images, vids, frame_no, paths) in enumerate(loader, 1):
            images=images.to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16):
                feat=model.encode_image(images)
                feat=feat/feat.norm(dim=-1, keepdim=True)
            all_features.append(feat.float().cpu().numpy())
            all_ids.append(vids.numpy()); all_frame.append(frame_no.numpy()); all_paths.extend(paths)
            if step % 20 == 0 or step == len(loader):
                print(f'[{step}/{len(loader)}] frames {min(step*args.batch_size,len(ds))}/{len(ds)} | {((time.time()-start)/60):.1f} min', flush=True)
    features=np.concatenate(all_features).astype(np.float16)
    video_ids=np.concatenate(all_ids).astype(np.int32)
    frame_numbers=np.concatenate(all_frame).astype(np.int8)
    # pooled video features, mean then L2-normalise
    unique=np.unique(video_ids); pooled=[]
    for v in unique:
        x=features[video_ids==v].astype(np.float32).mean(axis=0)
        x=x/(np.linalg.norm(x)+1e-12); pooled.append(x)
    pooled=np.stack(pooled).astype(np.float16)
    np.savez_compressed(out/'frame_features_fp16.npz', features=features, video_id=video_ids, frame_number=frame_numbers)
    np.savez_compressed(out/'video_mean_features_fp16.npz', features=pooled, video_id=unique.astype(np.int32))
    (out/'frame_paths.txt').write_text('\n'.join(all_paths), encoding='utf-8')
    meta={'model':args.model,'pretrained':args.pretrained,'device':device,'torch':torch.__version__,
          'open_clip':open_clip.__version__,'frames':len(ds),'videos':len(unique),'feature_dim':int(features.shape[1]),
          'batch_size':args.batch_size,'minutes':round((time.time()-start)/60,2)}
    (out/'feature_extraction_summary.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps(meta,indent=2))
if __name__=='__main__': main()
