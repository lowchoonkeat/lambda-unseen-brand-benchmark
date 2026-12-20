"""Remaining tables of the submitted paper, re-run under the plain protocol: temporal pooling,
metadata-only baseline and brand-masking sensitivity (none / exact string / alias mask)."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common as C

df = C.load_meta()
C.run_cv("pooling", {"Mean": [{"clip": 1.0}], "Concat8": [{"concat8": 1.0}], "MeanSD": [{"meansd": 1.0}],
                     "Text+Concat8": [{"tfidf": 1.0, "concat8": v} for v in C.WV],
                     "Text+MeanSD": [{"tfidf": 1.0, "meansd": v} for v in C.WV],
                     "Metadata-only": [{"meta": 1.0}]}, "plain", C.SEEDS)
masks = {"mask_none": df.text_raw.to_numpy(),
         "mask_exact": [re.sub(re.escape(b), " [BRAND] ", t, flags=re.I) if b else t for t, b in zip(df.text_raw, df.brand)]}
import numpy as np
for name, text in masks.items():
    C.run_cv(name, {k: C.SEVEN[k] for k in ("Text", "Text+Visual")}, "plain", C.SEEDS, text=np.asarray(text, dtype=object))
print("extra complete")
