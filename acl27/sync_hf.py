#!/usr/bin/env python3
"""Upload a run dir (or eval_results) to a private HF repo.

Approved by author 2026-12-05: checkpoints go to private HF repos after
each run so they survive pod deletion.
Usage: python acl27/sync_hf.py <dir>
  grpo_* dir  -> kirankumarmanku/<dirname> (private, created if needed)
  eval_results -> kirankumarmanku/sepo-acl27-eval-results (private)
"""
import os
import sys

from huggingface_hub import HfApi

USER = "kirankumarmanku"


def main() -> int:
    path = sys.argv[1].rstrip("/")
    if not os.path.isdir(path):
        print(f"sync_hf: {path} not a directory", flush=True)
        return 1
    name = os.path.basename(path)
    repo = f"{USER}/sepo-acl27-eval-results" if name == "eval_results" else f"{USER}/{name}"
    api = HfApi()
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=path,
        repo_id=repo,
        repo_type="model",
        commit_message=f"acl27 sync {name}",
        ignore_patterns=["*.log", "__pycache__/*"],
    )
    print(f"sync_hf: uploaded {path} -> {repo}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
