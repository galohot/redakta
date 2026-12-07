#!/usr/bin/env python3
"""Upload Redakta PDP 278M (safetensors + INT8 ONNX + Model Card + charts) to Hugging Face."""
from __future__ import annotations

import os
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd

REPO_ID = "nusaterra/redakta-pdp-278m"
PDP_ROOT = Path("/home/omarchy/dev/solo/pdp-redact")
REDAKTA_ROOT = Path("/home/omarchy/dev/solo/redakta")

token = os.environ.get("HF_TOKEN_NUSATERRA") or os.environ.get("HF_TOKEN")
if not token:
    raise SystemExit("Missing HF_TOKEN_NUSATERRA in environment")

api = HfApi(token=token)
url = api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True, private=False)
print(f"Repo ready: {url}", flush=True)

files_to_upload = [
    (REDAKTA_ROOT / "hf_card" / "README.md", "README.md"),
    (PDP_ROOT / "LICENSE", "LICENSE"),
    (PDP_ROOT / "models" / "xlmr_v2_1_joint" / "config.json", "config.json"),
    (PDP_ROOT / "models" / "xlmr_v2_1_joint" / "model.safetensors", "model.safetensors"),
    (PDP_ROOT / "models" / "xlmr_v2_1_joint" / "tokenizer.json", "tokenizer.json"),
    (PDP_ROOT / "models" / "xlmr_v2_1_joint" / "tokenizer_config.json", "tokenizer_config.json"),
    (PDP_ROOT / "models" / "pdp-redact-v2-onnx" / "model_int8.onnx", "onnx/model_int8.onnx"),
    (PDP_ROOT / "models" / "pdp-redact-v2-onnx" / "tokenizer.json", "onnx/tokenizer.json"),
    (PDP_ROOT / "models" / "pdp-redact-v2-onnx" / "tokenizer_config.json", "onnx/tokenizer_config.json"),
    (PDP_ROOT / "models" / "xlmr_v2_1_joint" / "config.json", "onnx/config.json"),
    (PDP_ROOT / "charts" / "05_v2_full_showdown.png", "charts/05_v2_full_showdown.png"),
    (PDP_ROOT / "charts" / "06_v2_calibration_and_onnx.png", "charts/06_v2_calibration_and_onnx.png"),
    (PDP_ROOT / "charts" / "08_real_indonesian_crossdomain.png", "charts/08_real_indonesian_crossdomain.png"),
    (PDP_ROOT / "charts" / "04_pdf_before_after.png", "charts/04_pdf_before_after.png"),
    (PDP_ROOT / "charts" / "07_scanned_pdf_before_after.png", "charts/07_scanned_pdf_before_after.png"),
]

ops = []
total_mb = 0.0
for local_path, repo_path in files_to_upload:
    assert local_path.exists(), f"Missing {local_path}"
    size_mb = local_path.stat().st_size / (1024 * 1024)
    total_mb += size_mb
    print(f"Staging {repo_path} ({size_mb:.1f} MB)...", flush=True)
    ops.append(CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(local_path)))

print(f"Committing {len(ops)} files ({total_mb:.1f} MB total) to {REPO_ID}...", flush=True)
info = api.create_commit(
    repo_id=REPO_ID,
    repo_type="model",
    operations=ops,
    commit_message="Release Redakta PDP 278M v2.1 (safetensors + INT8 ONNX + Model Card)",
)
print(f"ALL DONE: https://huggingface.co/{REPO_ID} (commit: {info.oid})", flush=True)
