"""Download only the two user-approved models from huggingface.co."""
from huggingface_hub import snapshot_download, list_repo_files
for repo in ["MCG-NJU/videomae-base-finetuned-kinetics", "sentence-transformers/all-mpnet-base-v2"]:
    files = list_repo_files(repo)
    weights = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
    keep = [f for f in files if "/" not in f and (f.endswith(".json") or f.endswith(".txt") or f.endswith(".md") or f == weights)]
    print(repo, keep, flush=True)
    print(snapshot_download(repo, allow_patterns=keep), flush=True)
