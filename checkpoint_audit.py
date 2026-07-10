import os
import hashlib
import json
import time

# Optional: try to import torch; if unavailable, skip parameter count
try:
    import torch
except ImportError:
    torch = None

checkpoint_dir = os.path.abspath(os.path.dirname(__file__))
checkpoint_files = [
    "v3_v8_latest.pth",
    "v3_v8_best.pth",
    "v3_fusion_latest.pth",
    "v3_fusion_best.pth",
]

def sha256_checksum(path, chunk_size=8192):
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            sha256.update(chunk)
    return sha256.hexdigest()

def get_parameter_count(pth_path):
    if torch is None:
        return "torch_not_available"
    try:
        ckpt = torch.load(pth_path, map_location="cpu")
        # Expect state_dict under key 'state_dict' or directly a dict of tensors
        state = ckpt.get('state_dict', ckpt)
        total = sum(v.numel() for v in state.values() if isinstance(v, torch.Tensor))
        return total
    except Exception as e:
        return f"error:{e}"

def get_architecture_name(pth_path):
    if torch is None:
        return "unknown"
    try:
        ckpt = torch.load(pth_path, map_location="cpu")
        # Attempt common keys
        for key in ['architecture', 'arch', 'model_cfg', 'config']:
            if key in ckpt:
                return str(ckpt[key])
        return "unknown"
    except Exception:
        return "unknown"

rows = []
for fname in checkpoint_files:
    path = os.path.join(checkpoint_dir, fname)
    if not os.path.isfile(path):
        continue
    size = os.path.getsize(path)
    mtime = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.path.getmtime(path)))
    sha256 = sha256_checksum(path)
    param_count = get_parameter_count(path)
    arch_name = get_architecture_name(path)
    rows.append({
        "file_name": fname,
        "absolute_path": path,
        "file_size_bytes": size,
        "last_modified_utc": mtime,
        "sha256": sha256,
        "parameter_count": param_count,
        "architecture_name": arch_name,
    })

# Write CSV
import csv
csv_path = os.path.join(checkpoint_dir, "checkpoint_inventory_phase0a.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
    fieldnames = ["file_name", "absolute_path", "file_size_bytes", "last_modified_utc", "sha256", "parameter_count", "architecture_name"]
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)

print(f"Wrote {len(rows)} entries to {csv_path}")
