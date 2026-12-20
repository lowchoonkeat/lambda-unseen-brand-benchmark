from pathlib import Path
import argparse, json, re, subprocess, time
import numpy as np
import pandas as pd
import torch
from transformers import ClapModel, ClapProcessor

SR = 48000
CLIP_SECONDS = 10.0
POSITIONS = [0.15, 0.50, 0.85]


def video_id(path):
    m = re.match(r'^(\d+)_', path.stem)
    return int(m.group(1)) if m else None


def labelled_ids(meta_dir):
    ids = set()
    for p in Path(meta_dir).glob('*.parquet'):
        ids.update(pd.read_parquet(p, columns=['video_id']).video_id.astype(int))
    return ids


def duration_seconds(path):
    cmd = ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
           '-of', 'default=noprint_wrappers=1:nokey=1', str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip())
    return float(result.stdout.strip())


def read_audio_segment(path, start, seconds=CLIP_SECONDS):
    cmd = ['ffmpeg', '-v', 'error', '-ss', f'{start:.3f}', '-i', str(path),
           '-t', f'{seconds:.3f}', '-vn', '-ac', '1', '-ar', str(SR),
           '-f', 'f32le', 'pipe:1']
    result = subprocess.run(cmd, capture_output=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode('utf-8', errors='replace')[:500])
    audio = np.frombuffer(result.stdout, dtype=np.float32).copy()
    target = int(seconds * SR)
    if len(audio) < target:
        audio = np.pad(audio, (0, target - len(audio)))
    return audio[:target]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video-dir', default='data/videos')
    ap.add_argument('--metadata-dir', default='data/metadata')
    ap.add_argument('--output-dir', default='features/clap_htsat_unfused')
    ap.add_argument('--model', default='laion/clap-htsat-unfused')
    ap.add_argument('--batch-size', type=int, default=16)
    args = ap.parse_args()

    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    ids = labelled_ids(args.metadata_dir)
    excluded_ids = {253, 1128}
    ids = ids - excluded_ids
    media = {video_id(p): p for p in Path(args.video_dir).glob('*.mp4')
             if p.stat().st_size > 0 and video_id(p) is not None}
    missing = sorted(ids - set(media))
    if missing:
        raise RuntimeError(f'Missing {len(missing)} labelled videos: {missing[:10]}')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ClapModel.from_pretrained(args.model).to(device).eval()
    processor = ClapProcessor.from_pretrained(args.model)

    all_features = []
    all_video_ids = []
    all_segment_numbers = []
    failures = []
    batch_audio, batch_meta = [], []
    start_time = time.time()

    def flush():
        nonlocal batch_audio, batch_meta
        if not batch_audio:
            return
        inputs = processor(audio=batch_audio, sampling_rate=SR, return_tensors='pt', padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            with torch.autocast('cuda', dtype=torch.float16, enabled=(device == 'cuda')):
                features = model.get_audio_features(**inputs).pooler_output
                features = features / features.norm(dim=-1, keepdim=True)
        features = features.float().cpu().numpy()
        all_features.append(features)
        all_video_ids.extend(m[0] for m in batch_meta)
        all_segment_numbers.extend(m[1] for m in batch_meta)
        batch_audio, batch_meta = [], []

    for n, vid in enumerate(sorted(ids), 1):
        path = media[vid]
        try:
            duration = duration_seconds(path)
            for segment_no, position in enumerate(POSITIONS, 1):
                center = duration * position
                segment_start = max(0.0, min(center - CLIP_SECONDS / 2, max(0.0, duration - CLIP_SECONDS)))
                audio = read_audio_segment(path, segment_start)
                batch_audio.append(audio)
                batch_meta.append((vid, segment_no))
                if len(batch_audio) >= args.batch_size:
                    flush()
        except Exception as exc:
            failures.append({'video_id': vid, 'video_file': path.name, 'error': str(exc)[:500]})
        if n % 100 == 0 or n == len(ids):
            flush()
            print(f'[{n}/{len(ids)}] failures={len(failures)} | {(time.time()-start_time)/60:.1f} min', flush=True)
    flush()

    features = np.concatenate(all_features).astype(np.float16)
    video_ids = np.asarray(all_video_ids, dtype=np.int32)
    segment_numbers = np.asarray(all_segment_numbers, dtype=np.int8)
    unique_ids = np.unique(video_ids)
    pooled = []
    for vid in unique_ids:
        x = features[video_ids == vid].astype(np.float32).mean(axis=0)
        x /= np.linalg.norm(x) + 1e-12
        pooled.append(x)
    pooled = np.stack(pooled).astype(np.float16)

    np.savez_compressed(out / 'audio_segment_features_fp16.npz', features=features,
                        video_id=video_ids, segment_number=segment_numbers)
    np.savez_compressed(out / 'audio_mean_features_fp16.npz', features=pooled,
                        video_id=unique_ids.astype(np.int32))
    pd.DataFrame(failures).to_csv(out / 'audio_feature_failures.csv', index=False)
    summary = {
        'model': args.model, 'device': device, 'torch': torch.__version__,
        'transformers': __import__('transformers').__version__, 'sample_rate': SR,
        'clip_seconds': CLIP_SECONDS, 'positions': POSITIONS, 'labelled_videos': len(ids),
        'videos_encoded': len(unique_ids), 'segments_encoded': len(features),
        'feature_dim': int(features.shape[1]), 'failures': len(failures),
        'batch_size': args.batch_size, 'minutes': round((time.time()-start_time)/60, 2)
    }
    (out / 'audio_feature_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
