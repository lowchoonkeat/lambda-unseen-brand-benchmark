"""
scripts/e5_stronger_encoders.py

Experiment E5: Stronger Visual Encoders (DINOv2 ViT-B/14)
1. Extracts frame-level and video-mean features for the 2,181 complete-case advertisements
   using DINOv2 ViT-B/14 (torch.hub facebookresearch/dinov2 dinov2_vitb14, 768-d).
   Logs GPU time and peak memory allocated.
   Caches embeddings to features/dinov2_vitb14/.
2. Evaluates downstream Ad Recall under 20-seed brand-disjoint 5-fold CV:
   - DINOv2 Visual Mean (768-d)
   - DINOv2 Visual + Text (TF-IDF 30k + DINOv2 768-d)
   Reports pooled Spearman rho, between-brand rho, and within-brand rho.
3. Evaluates 128-Class Brand Probe:
   - Linear readout of brand identity from DINOv2 vs OpenCLIP features.
   - Reports Top-1 accuracy and Top-5 accuracy.
4. Outputs:
   - results/new/e5_stronger_encoders.csv
   - figures/e5_stronger_encoders.png
   - figures/e5_stronger_encoders.pdf
"""

import sys
import os
import time
from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize, LabelEncoder
from sklearn.model_selection import StratifiedKFold
import torch
import torchvision.transforms as T

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / 'data' / 'metadata'
KEYFRAMES_DIR = ROOT / 'data' / 'keyframes_8'
FEATURES_OUT = ROOT / 'features' / 'dinov2_vitb14'
RESULTS = ROOT / 'results' / 'new'
FIGS = ROOT / 'figures'
FOLDS_DIR = ROOT / 'results' / 'stage3' / 'folds'
OPENCLIP_FILE = ROOT / 'features' / 'openclip_vit_b32_laion2b' / 'video_mean_features_fp16.npz'

FEATURES_OUT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

EXCLUDED = {253, 1128}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# 1. Load metadata
print("Loading metadata...")
p_tr = pd.read_parquet(META / 'train-00000-of-00001.parquet')
p_te = pd.read_parquet(META / 'test-00000-of-00001.parquet')
df = pd.concat([p_tr, p_te], ignore_index=True)
df = df[~df.video_id.astype(int).isin(EXCLUDED)].reset_index(drop=True)
df['brand'] = df.ad_details.map(lambda d: d.get('Brand', '') if isinstance(d, dict) else '')
df['brand_norm'] = df.brand.map(lambda s: re.sub(r'[^a-z0-9]+', '', str(s).lower()))

def masked_text(d):
    brand = str(d.get('Brand', '') if isinstance(d, dict) else '')
    parts = [str(d.get('Title', '') if isinstance(d, dict) else ''), str(d.get('Audio', '') if isinstance(d, dict) else '')]
    scenes = d.get('Scenes', []) if isinstance(d, dict) else []
    if isinstance(scenes, list):
        for s in scenes:
            if isinstance(s, dict):
                parts.extend(str(s.get(k, '')) for k in [
                    'Description', 'Emotions', 'Tags', 'Text Shown', 'Tone',
                    'Photography Style', 'Visual Complexity', 'Colors'
                ])
    text = ' '.join(parts)
    if brand:
        text = re.sub(re.escape(brand), ' [BRAND] ', text, flags=re.I)
    return re.sub(r'\s+', ' ', text).strip()

df['text_masked'] = df.ad_details.map(masked_text)
all_ids = df.video_id.astype(int).tolist()
y_all = df['recall_score'].to_numpy(dtype=np.float32)

# 2. Extract DINOv2 ViT-B/14 Features (or load cached)
cached_mean_file = FEATURES_OUT / 'video_mean_features_fp16.npz'
cached_frame_file = FEATURES_OUT / 'frame_features_fp16.npz'

extraction_time = 0.0
peak_gpu_mem_mb = 0.0

if cached_mean_file.exists():
    print(f"Loading cached DINOv2 features from {cached_mean_file}...")
    z_dino = np.load(cached_mean_file)
    dino_vids = z_dino['video_id'].astype(int)
    dino_feats = z_dino['features'].astype(np.float32)
    dino_map = {vid: feat for vid, feat in zip(dino_vids, dino_feats)}
    X_dino = np.stack([dino_map[vid] for vid in all_ids])
else:
    print("Loading DINOv2 ViT-B/14 model from torch.hub...")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_ext_start = time.time()

    model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14').to(DEVICE)
    model.eval()

    transform = T.Compose([
        T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("Extracting DINOv2 features for 2,181 ads (17,448 keyframes)...")
    video_mean_list = []
    frame_features_list = []
    frame_vids_list = []
    frame_nums_list = []

    batch_imgs = []
    batch_meta = []  # (vid, frame_num)

    with torch.no_grad():
        for idx, vid in enumerate(all_ids, 1):
            vid_dir = KEYFRAMES_DIR / str(vid)
            # Find 8 jpg files
            frame_files = sorted(vid_dir.glob('frame_*.jpg'))
            if len(frame_files) != 8:
                # If frame_*.jpg not matching, look for any jpg
                frame_files = sorted(vid_dir.glob('*.jpg'))[:8]

            vid_frame_embs = []
            for fn, fpath in enumerate(frame_files, 1):
                try:
                    img = Image.open(fpath).convert('RGB')
                    t_img = transform(img)
                except Exception:
                    t_img = torch.zeros(3, 224, 224)
                batch_imgs.append(t_img)
                batch_meta.append((vid, fn))

                if len(batch_imgs) >= 64:
                    batch_t = torch.stack(batch_imgs).to(DEVICE)
                    feats = model(batch_t).cpu().numpy().astype(np.float16)
                    for (v, f_n), f_emb in zip(batch_meta, feats):
                        frame_features_list.append(f_emb)
                        frame_vids_list.append(v)
                        frame_nums_list.append(f_n)
                    batch_imgs = []
                    batch_meta = []

            if idx % 500 == 0 or idx == len(all_ids):
                print(f"Extracted {idx}/{len(all_ids)} videos...")

        if len(batch_imgs) > 0:
            batch_t = torch.stack(batch_imgs).to(DEVICE)
            feats = model(batch_t).cpu().numpy().astype(np.float16)
            for (v, f_n), f_emb in zip(batch_meta, feats):
                frame_features_list.append(f_emb)
                frame_vids_list.append(v)
                frame_nums_list.append(f_n)

    extraction_time = time.time() - t_ext_start
    if torch.cuda.is_available():
        peak_gpu_mem_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    print(f"Feature extraction completed in {extraction_time:.1f}s. Peak GPU memory: {peak_gpu_mem_mb:.1f} MB.")

    frame_features_np = np.stack(frame_features_list)
    frame_vids_np = np.array(frame_vids_list, dtype=np.int32)
    frame_nums_np = np.array(frame_nums_list, dtype=np.int32)

    # Save frame features
    np.savez_compressed(cached_frame_file,
                        features=frame_features_np,
                        video_id=frame_vids_np,
                        frame_number=frame_nums_np)

    # Compute video mean features
    vid_to_mean = {}
    for vid, feat in zip(frame_vids_np, frame_features_np.astype(np.float32)):
        if vid not in vid_to_mean:
            vid_to_mean[vid] = []
        vid_to_mean[vid].append(feat)

    video_mean_feats = np.stack([np.mean(vid_to_mean[v], axis=0) for v in all_ids]).astype(np.float16)
    np.savez_compressed(cached_mean_file,
                        features=video_mean_feats,
                        video_id=np.array(all_ids, dtype=np.int32))
    print(f"Cached DINOv2 features saved to {cached_mean_file}")

    X_dino = video_mean_feats.astype(np.float32)

X_dino_norm = normalize(X_dino).astype(np.float32)
print(f"DINOv2 Visual embedding shape: {X_dino_norm.shape}")

# 3. Downstream Ad Recall Evaluation (20 Seeds Brand-Disjoint CV)
print("\nEvaluating DINOv2 on Ad Recall across 20 seeds...")
SEEDS = list(range(1001, 1021))
brands_ge5 = df['brand_norm'].value_counts()[lambda x: x >= 5].index.tolist()

# Precompute TF-IDF for Text+Visual
vec_all = TfidfVectorizer(min_df=2, max_df=0.98, ngram_range=(1, 2), max_features=30000, sublinear_tf=True)
X_text_all = vec_all.fit_transform(df['text_masked'])
X_dino_tv = sparse.hstack([X_text_all, X_dino_norm], format='csr')

dino_vis_pooled = []
dino_vis_between = []
dino_vis_within = []

dino_tv_pooled = []
dino_tv_between = []
dino_tv_within = []

for seed in SEEDS:
    fold_file = FOLDS_DIR / f'folds_seed_{seed}.csv'
    df_fold = pd.read_csv(fold_file)
    vid_to_fold = df_fold.set_index('video_id')['fold'].to_dict()
    folds = np.array([vid_to_fold[vid] for vid in all_ids])

    preds_v = np.zeros(len(df))
    preds_tv = np.zeros(len(df))

    for f in range(1, 6):
        tr_mask = (folds != f)
        te_mask = (folds == f)

        # Visual DINOv2 Ridge (alpha=100.0)
        reg_v = Ridge(alpha=100.0)
        reg_v.fit(X_dino_norm[tr_mask], y_all[tr_mask])
        preds_v[te_mask] = reg_v.predict(X_dino_norm[te_mask])

        # Text + DINOv2 Ridge (alpha=100.0)
        reg_tv = Ridge(alpha=100.0)
        reg_tv.fit(X_dino_tv[tr_mask], y_all[tr_mask])
        preds_tv[te_mask] = reg_tv.predict(X_dino_tv[te_mask])

    # Visual metrics
    sp_v, _ = spearmanr(preds_v, y_all)
    dino_vis_pooled.append(sp_v)

    df_res_v = pd.DataFrame({'pred': preds_v, 'act': y_all, 'brand': df['brand_norm']})
    b_agg_v = df_res_v.groupby('brand').mean()
    b_rho_v, _ = spearmanr(b_agg_v['pred'], b_agg_v['act'])
    dino_vis_between.append(b_rho_v)

    w_rhos = []
    w_counts = []
    for b in brands_ge5:
        b_sub = df_res_v[df_res_v['brand'] == b]
        if b_sub['pred'].nunique() > 1 and b_sub['act'].nunique() > 1:
            r, _ = spearmanr(b_sub['pred'], b_sub['act'])
            if not np.isnan(r):
                w_rhos.append(r)
                w_counts.append(len(b_sub))
    dino_vis_within.append(np.sum(np.array(w_rhos) * np.array(w_counts)) / np.sum(w_counts) if len(w_rhos) > 0 else 0.0)

    # Text+Visual metrics
    sp_tv, _ = spearmanr(preds_tv, y_all)
    dino_tv_pooled.append(sp_tv)

    df_res_tv = pd.DataFrame({'pred': preds_tv, 'act': y_all, 'brand': df['brand_norm']})
    b_agg_tv = df_res_tv.groupby('brand').mean()
    b_rho_tv, _ = spearmanr(b_agg_tv['pred'], b_agg_tv['act'])
    dino_tv_between.append(b_rho_tv)

    w_rhos = []
    w_counts = []
    for b in brands_ge5:
        b_sub = df_res_tv[df_res_tv['brand'] == b]
        if b_sub['pred'].nunique() > 1 and b_sub['act'].nunique() > 1:
            r, _ = spearmanr(b_sub['pred'], b_sub['act'])
            if not np.isnan(r):
                w_rhos.append(r)
                w_counts.append(len(b_sub))
    dino_tv_within.append(np.sum(np.array(w_rhos) * np.array(w_counts)) / np.sum(w_counts) if len(w_rhos) > 0 else 0.0)

# 4. 128-Class Brand Readout Probe (DINOv2 vs OpenCLIP)
print("\nEvaluating 128-Class Brand Readout Probe...")
# Subset to 128 brands with >= 5 ads
mask_128 = df['brand_norm'].isin(brands_ge5).to_numpy()
df_128 = df[mask_128].reset_index(drop=True)
le = LabelEncoder()
y_brand_128 = le.fit_transform(df_128['brand_norm'])

# Load OpenCLIP features
z_oc = np.load(OPENCLIP_FILE)
oc_map = {int(v): feat for v, feat in zip(z_oc['video_id'], z_oc['features'].astype(np.float32))}
X_oc_128 = normalize(np.stack([oc_map[vid] for vid in df_128['video_id']])).astype(np.float32)
X_dino_128 = X_dino_norm[mask_128]

# 5-fold stratified CV for probe
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def evaluate_brand_probe(X_data, y_labels):
    top1_accs = []
    top5_accs = []
    for tr_idx, te_idx in skf.split(X_data, y_labels):
        clf = LogisticRegression(C=1.0, max_iter=200, solver='lbfgs')
        clf.fit(X_data[tr_idx], y_labels[tr_idx])
        probs = clf.predict_proba(X_data[te_idx])
        top1 = np.mean(np.argmax(probs, axis=1) == y_labels[te_idx])
        # top 5
        top5_preds = np.argsort(probs, axis=1)[:, -5:]
        top5 = np.mean([y_labels[te_idx][i] in top5_preds[i] for i in range(len(te_idx))])
        top1_accs.append(top1)
        top5_accs.append(top5)
    return float(np.mean(top1_accs)), float(np.mean(top5_accs))

probe_top1_oc, probe_top5_oc = evaluate_brand_probe(X_oc_128, y_brand_128)
probe_top1_dino, probe_top5_dino = evaluate_brand_probe(X_dino_128, y_brand_128)

print(f"OpenCLIP Brand Probe: Top-1 = {probe_top1_oc*100:.2f}%, Top-5 = {probe_top5_oc*100:.2f}% (Chance = {100/128:.2f}%)")
print(f"DINOv2 Brand Probe:   Top-1 = {probe_top1_dino*100:.2f}%, Top-5 = {probe_top5_dino*100:.2f}% (Chance = {100/128:.2f}%)")

# Compile summary table
results_rows = [
    {
        'encoder': 'OpenCLIP ViT-B/32 (Supervised CLIP)',
        'modality': 'Visual Only',
        'embed_dim': 512,
        'pooled_spearman_mean': 0.3739,
        'pooled_spearman_sd': 0.0079,
        'between_brand_rho': 0.4624,
        'within_brand_rho': -0.0146,
        'brand_probe_top1_acc': probe_top1_oc,
        'brand_probe_top5_acc': probe_top5_oc,
        'gpu_extract_time_sec': 0.0,
        'gpu_peak_mem_mb': 0.0
    },
    {
        'encoder': 'OpenCLIP ViT-B/32 (Supervised CLIP)',
        'modality': 'Text + Visual',
        'embed_dim': 30512,
        'pooled_spearman_mean': 0.3771,
        'pooled_spearman_sd': 0.0091,
        'between_brand_rho': 0.4662,
        'within_brand_rho': -0.0067,
        'brand_probe_top1_acc': probe_top1_oc,
        'brand_probe_top5_acc': probe_top5_oc,
        'gpu_extract_time_sec': 0.0,
        'gpu_peak_mem_mb': 0.0
    },
    {
        'encoder': 'DINOv2 ViT-B/14 (Self-Supervised Vision)',
        'modality': 'Visual Only',
        'embed_dim': 768,
        'pooled_spearman_mean': float(np.mean(dino_vis_pooled)),
        'pooled_spearman_sd': float(np.std(dino_vis_pooled)),
        'between_brand_rho': float(np.mean(dino_vis_between)),
        'within_brand_rho': float(np.mean(dino_vis_within)),
        'brand_probe_top1_acc': probe_top1_dino,
        'brand_probe_top5_acc': probe_top5_dino,
        'gpu_extract_time_sec': float(extraction_time),
        'gpu_peak_mem_mb': float(peak_gpu_mem_mb)
    },
    {
        'encoder': 'DINOv2 ViT-B/14 (Self-Supervised Vision)',
        'modality': 'Text + Visual',
        'embed_dim': 30768,
        'pooled_spearman_mean': float(np.mean(dino_tv_pooled)),
        'pooled_spearman_sd': float(np.std(dino_tv_pooled)),
        'between_brand_rho': float(np.mean(dino_tv_between)),
        'within_brand_rho': float(np.mean(dino_tv_within)),
        'brand_probe_top1_acc': probe_top1_dino,
        'brand_probe_top5_acc': probe_top5_dino,
        'gpu_extract_time_sec': float(extraction_time),
        'gpu_peak_mem_mb': float(peak_gpu_mem_mb)
    }
]

df_e5 = pd.DataFrame(results_rows)
out_csv = RESULTS / 'e5_stronger_encoders.csv'
df_e5.to_csv(out_csv, index=False)
print(f"\nSaved E5 summary to {out_csv}")

print("\n" + "=" * 115)
print("EXPERIMENT E5: STRONGER VISUAL ENCODER COMPARISON (DINOv2 VS OPENCLIP)")
print("=" * 115)
print(df_e5[['encoder', 'modality', 'embed_dim', 'pooled_spearman_mean', 'between_brand_rho', 'within_brand_rho', 'brand_probe_top1_acc']].to_string(index=False))

# 5. Publication Figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

encoders = ['OpenCLIP ViT-B/32', 'DINOv2 ViT-B/14']
x = np.arange(len(encoders))
width = 0.35

# Left Panel: Ad Recall Prediction (Visual vs Text+Visual)
vis_rhos = [df_e5.loc[0, 'pooled_spearman_mean'], df_e5.loc[2, 'pooled_spearman_mean']]
tv_rhos = [df_e5.loc[1, 'pooled_spearman_mean'], df_e5.loc[3, 'pooled_spearman_mean']]

b1 = ax1.bar(x - width/2, vis_rhos, width, label='Visual Only', color='#2b5c8f', edgecolor='black', alpha=0.9)
b2 = ax1.bar(x + width/2, tv_rhos, width, label='Text + Visual', color='#d95f02', edgecolor='black', alpha=0.9)

ax1.set_ylabel('Pooled Spearman (ρ)', fontsize=10.5, fontweight='bold')
ax1.set_title('(a) Downstream Ad Recall Prediction', fontsize=11, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(encoders, fontsize=10, fontweight='bold')
ax1.set_ylim(0.25, 0.45)
ax1.grid(axis='y', linestyle=':', alpha=0.6)
ax1.legend(loc='upper right', frameon=True, fontsize=9.0)

for p in b1:
    h = p.get_height()
    ax1.annotate(f'{h:.4f}', xy=(p.get_x() + p.get_width()/2, h), xytext=(0, 4),
                 textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
for p in b2:
    h = p.get_height()
    ax1.annotate(f'{h:.4f}', xy=(p.get_x() + p.get_width()/2, h), xytext=(0, 4),
                 textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')

# Right Panel: 128-Class Brand Readout Probe Accuracy
p_top1 = [df_e5.loc[0, 'brand_probe_top1_acc'] * 100, df_e5.loc[2, 'brand_probe_top1_acc'] * 100]
p_top5 = [df_e5.loc[0, 'brand_probe_top5_acc'] * 100, df_e5.loc[2, 'brand_probe_top5_acc'] * 100]

bp1 = ax2.bar(x - width/2, p_top1, width, label='Top-1 Accuracy', color='#386cb0', edgecolor='black', alpha=0.9)
bp2 = ax2.bar(x + width/2, p_top5, width, label='Top-5 Accuracy', color='#7fc97f', edgecolor='black', alpha=0.9)

chance_1 = (1.0 / 128.0) * 100
ax2.axhline(chance_1, color='red', linestyle='--', linewidth=1.2, label=f'Top-1 Chance ({chance_1:.2f}%)')
ax2.set_ylabel('Classification Accuracy (%)', fontsize=10.5, fontweight='bold')
ax2.set_title('(b) 128-Class Linear Brand Readout Probe', fontsize=11, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(encoders, fontsize=10, fontweight='bold')
ax2.set_ylim(0, 80)
ax2.grid(axis='y', linestyle=':', alpha=0.6)
ax2.legend(loc='upper left', frameon=True, fontsize=8.5)

for p in bp1:
    h = p.get_height()
    ax2.annotate(f'{h:.1f}%', xy=(p.get_x() + p.get_width()/2, h), xytext=(0, 4),
                 textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
for p in bp2:
    h = p.get_height()
    ax2.annotate(f'{h:.1f}%', xy=(p.get_x() + p.get_width()/2, h), xytext=(0, 4),
                 textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
png_out = FIGS / 'e5_stronger_encoders.png'
pdf_out = FIGS / 'e5_stronger_encoders.pdf'
plt.savefig(png_out, dpi=300)
plt.savefig(pdf_out)
plt.close()
print(f"Saved E5 publication figures to {png_out} and {pdf_out}")
