# Brand Overlap in Video Advertisement Memorability Prediction: A Brand-Disjoint Audit of the LAMBDA Release

Replication code, result files and out-of-fold predictions for the article. Authors: Low Choon Keat, Phoon Gar Chi, Loo Bee Wah, Ng Yen Phing, Pua Bee Lian (TAR UMT).

These results supersede those of an earlier version of the manuscript, including its unseen-brand value of 0.3771, its rater count of 6 or 7, its brand-specific subspace claim and its ranking of ridge above the non-linear heads.

## Main results (all from `revision/results/LEDGER.md`)

| Quantity | Value |
|---|---|
| Analysed ads / brands | 2,181 / 263 |
| Official test ads sharing a brand with training | 217 of 219 |
| Brand lookup, official split | 0.637 [0.539, 0.706] |
| Text+Visual ridge, random 5-fold | 0.465 |
| Text+Visual ridge, brand-disjoint 5-fold (primary) | 0.358 [0.259, 0.429] |
| Random minus brand-disjoint | 0.107 [0.077, 0.137] |
| Stratified / leave-one-brand-out (sensitivity) | 0.373 / 0.379 |
| Between-brand / within-brand correlation (primary) | 0.562 / -0.004 [-0.051, 0.040] |
| Upper bound on latent within-brand correlation (headline; range) | 0.13; 0.05 to 0.17 |

The bound uses the prediction averaged over seeds (T+V correlation 0.002); the seed-averaged correlation (-0.004) gives 0.11 (0.05 to 0.15). Calibration checks are in `revision/results/bound_calibration.csv`: coverage is nominal under the assumed model but lower if raters are correlated or the true within-brand differences are smaller than the fitted model assumes (larger kappa). The upper bound is conditional on the Text+Visual representation, a hierarchical Beta-Binomial model and an assumed number of raters; it differs by model.

"Unseen brand" means unseen in supervised training. Pretrained encoders may already know the brands.

## Layout

```
revision/experiments/   all analysis code (common.py holds the shared pipeline)
revision/results/       result CSVs, LEDGER.md (every cited number), preds/ (out-of-fold predictions, fold column included)
results/stage3/folds/   stratified fold manifests (sensitivity protocol)
results/new/            zero-shot industry labels (video_id, industry)
revision/results/features/  fitted brand-level posteriors of the measurement model (posterior_*.npy, needed by verify_findings.py)
extract_*.py, scripts/  feature extraction from the videos
```

## Get the code

```
git clone https://github.com/lowchoonkeat/lambda-unseen-brand-benchmark.git
cd lambda-unseen-brand-benchmark
pip install -r requirements.txt transformers
```

## Data not included

Obtain the public LAMBDA release (Harini et al., WACV 2025) and place it as `data/metadata/{train,test}-00000-of-00001.parquet` and `data/videos/`. Videos, pretrained weights and frame-level features are not redistributed.

## Environment

Tested with Python 3.11, PyTorch 2.15.0 (CUDA), transformers 5.22.2, open_clip 4.2.2, LightGBM 4.7.0, scikit-learn 1.9.1, NumPy 2.4.6, pandas 3.1.1, SciPy 1.17.1. A CUDA GPU is required (`DEV = "cuda"`). `ffmpeg` and `ffprobe` must be on the path. See `requirements.txt` for packages (plus `transformers`).

## Run order

Tables and figures only (from the shipped result files, a few seconds):

```
python revision/experiments/make_figures.py
python revision/experiments/make_tables.py
python revision/experiments/make_ledger.py
```

Full rerun:

```
# features
python extract_keyframes_full.py
python extract_openclip_features.py
python extract_clap_audio_features.py
python scripts/e5_stronger_encoders.py        # DINOv2 features
python revision/experiments/download_models.py
python revision/experiments/extract_videomae.py
python revision/experiments/extract_mpnet.py

cd revision/experiments
# models (predictions already in results/preds are skipped; delete them to recompute)
python run_protocols.py
python run_strong.py
python finetune_clip.py
python nonlinear.py
python run_extra.py
python subspace.py
python diagnostics.py probe warm industry duplicates

# analysis
python sanity_checks.py
python analyze_protocols.py
python analyze_models.py strong finetune combined nonlinear extra
python diagnostics.py pairwise
python icc.py
python psychometrics.py fit
python psychometrics.py bounds
python bound_calibration.py
python within_multiplicity.py
python split_half.py
python facts.py
python appendix_data.py      # fold_summary.csv, software_versions.json
python make_ledger.py
python make_figures.py
python make_tables.py
python make_appendix.py     # appendix tables A-F
python verify_findings.py   # independent recomputation, writes results/verification.csv (about 5 minutes)
```

`verify_findings.py` uses only pandas, NumPy and SciPy and none of the analysis modules (`common.py`, `stats.py`). It rebuilds the sample from the raw metadata and recomputes 68 reported values (counts, pooled and within-brand correlations, bootstrap interval ends, permutation and Holm tests, the near-duplicate share, and the headline upper bound by its own simulation) from the saved out-of-fold predictions. All 68 are within the stated tolerances; the Holm-adjusted p of the masked sentence embeddings is 0.37 in the stored results and 0.43 in the check (permutation noise multiplied by 32 tests). The article's Appendix A maps every main finding to its table, result file, script and check.

Some scripts print or save tables used by later ones; keep the order. Bootstrap, permutation and simulation seeds are fixed in the code. GPU arithmetic may change late decimals.

## License

Code is released under the MIT License (see `LICENSE`). The LAMBDA data remain under their owners' terms.
