"""A7 (a, b): frozen VideoMAE / mpnet / DINOv2 representations and inner-CV-selected fusion, plain protocol."""
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common as C

blocks = ["tfidf", "mpnet", "clip", "dino", "vmae", "clap"]
models = {
    "VideoMAE": [{"vmae": 1.0}],
    "VideoMAE-4clip": [{"vmae4": 1.0}],
    "mpnet": [{"mpnet": 1.0}],
    "DINOv2": [{"dino": 1.0}],
    "CLIP-concat8": [{"concat8": 1.0}],
    # every non-empty subset of the six blocks; the subset is chosen on inner folds only
    "AllBlocks": [{b: 1.0 for b, on in zip(blocks, m) if on} for m in product([0, 1], repeat=6) if any(m)],
}
C.run_cv("strong", models, "plain", C.SEEDS)
print("strong complete")
