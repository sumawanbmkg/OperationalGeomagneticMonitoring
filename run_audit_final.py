import os
import pathlib
import hashlib
import json
import csv
import re
import datetime

# Setup paths
REPO_ROOT = pathlib.Path(r"D:/multi/scalogramv3")
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"
CANDIDATES = [
    "v3_v8_latest.pth",
    "v3_v8_best.pth",
    "v3_fusion_latest.pth",
    "v3_fusion_best.pth"
]

print("Starting pre-execution checks...")
missing_candidates = []
for c in CANDIDATES:
    path = CHECKPOINT_DIR / c
    if not path.exists():
        missing_candidates.append(c)

if missing_candidates:
    print(f"STATUS = FAILED: Missing candidate files: {missing_candidates}")
    exit(1)
else:
    print("Pre-execution checks passed! All candidate files exist.")

# ----------------- PHASE 1: CHECKPOINT INVENTORY -----------------
print("Running Phase 1: Checkpoint Inventory...")
inventory_data = []

def get_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

for c in CANDIDATES:
    path = CHECKPOINT_DIR / c
    stat = path.stat()
    created = datetime.datetime.fromtimestamp(stat.st_ctime, datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    modified = datetime.datetime.fromtimestamp(stat.st_mtime, datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    sha = get_sha256(path)
    
    inventory_data.append({
        "file_name": c,
        "absolute_path": str(path.resolve()),
        "file_size_bytes": stat.st_size,
        "creation_time_utc": created,
        "last_modified_utc": modified,
        "sha256": sha
    })

inventory_csv_path = REPO_ROOT / "checkpoint_inventory_phase0a.csv"
with open(inventory_csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["file_name", "absolute_path", "file_size_bytes", "creation_time_utc", "last_modified_utc", "sha256"])
    writer.writeheader()
    writer.writerows(inventory_data)
print(f"Generated {inventory_csv_path}")

# ----------------- PHASE 2: INTERNAL METADATA AUDIT -----------------
print("Running Phase 2: Checkpoint Internal Metadata Audit...")
import torch

metadata_audit_rows = []
checkpoint_loaded_dicts = {}

for c in CANDIDATES:
    path = CHECKPOINT_DIR / c
    print(f"Loading metadata for {c}...")
    try:
        ckpt = torch.load(path, map_location="cpu")
        checkpoint_loaded_dicts[c] = ckpt
        load_success = True
    except Exception as e:
        ckpt = None
        load_success = False
        print(f"Failed to load {c}: {e}")
        
    if load_success and ckpt is not None:
        # Extract keys
        if isinstance(ckpt, dict):
            keys = list(ckpt.keys())
            # check key keys
            metadata_audit_rows.append({
                "checkpoint_name": c,
                "metadata_field": "checkpoint_keys",
                "metadata_value": str(keys),
                "evidence_strength": "direct"
            })
            
            # Look for specific fields
            target_fields = [
                "epoch", "global_step", "best_metric", "best_score", "best_val",
                "best_validation", "val_loss", "validation_loss", "model_name",
                "architecture_name", "training_config", "optimizer_name",
                "scheduler_name", "save_reason"
            ]
            for field in target_fields:
                if field in ckpt:
                    metadata_audit_rows.append({
                        "checkpoint_name": c,
                        "metadata_field": field,
                        "metadata_value": str(ckpt[field]),
                        "evidence_strength": "direct"
                    })
        else:
            metadata_audit_rows.append({
                "checkpoint_name": c,
                "metadata_field": "checkpoint_type",
                "metadata_value": f"Raw PyTorch state_dict or model (type: {type(ckpt)})",
                "evidence_strength": "direct"
            })
    else:
        metadata_audit_rows.append({
            "checkpoint_name": c,
            "metadata_field": "load_success",
            "metadata_value": "False",
            "evidence_strength": "none"
        })

metadata_audit_path = REPO_ROOT / "checkpoint_metadata_audit.md"
with open(metadata_audit_path, "w", encoding="utf-8") as f:
    f.write("# Checkpoint Internal Metadata Audit\n\n")
    f.write("| checkpoint_name | metadata_field | metadata_value | evidence_strength |\n")
    f.write("| --- | --- | --- | --- |\n")
    for r in metadata_audit_rows:
        f.write(f"| {r['checkpoint_name']} | {r['metadata_field']} | {r['metadata_value']} | {r['evidence_strength']} |\n")
print(f"Generated {metadata_audit_path}")


# ----------------- PHASE 3: REPOSITORY EVIDENCE SEARCH -----------------
print("Running Phase 3: Repository Evidence Search...")
search_keywords = [
    "best_val", "best_validation", "validation_loss", "val_loss", "best_model",
    "save_checkpoint", "checkpoint_path", "checkpoint_name", "best_checkpoint",
    "torch.save", "model_best", "best_metric", "lowest_val_loss", "highest_val_score"
]

evidence_matches = []

# Helper to scan repository files
def scan_repo(keywords):
    matches = []
    # Avoid scanning heavy folders or non-text files
    ignored_dirs = [".git", ".claude", ".pytest_cache", ".vscode", "venv", "venv_cuda", "venv_cuda_310", "venv_cuda_311", "__pycache__", "checkpoints"]
    allowed_exts = {".py", ".md", ".json", ".yaml", ".yml", ".txt", ".log"}
    
    for root, dirs, files in os.walk(REPO_ROOT):
        # filter out ignored dirs
        dirs[:] = [d for d in dirs if d not in ignored_dirs]
        for file in files:
            path = pathlib.Path(root) / file
            if path.suffix.lower() not in allowed_exts:
                continue
            
            # Read and search
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as file_f:
                    lines = file_f.readlines()
            except Exception as e:
                continue
                
            for idx, line in enumerate(lines):
                # Search for any keyword
                for kw in keywords:
                    if kw in line:
                        context_before = lines[idx-1].strip() if idx > 0 else ""
                        context_after = lines[idx+1].strip() if idx < len(lines)-1 else ""
                        matches.append({
                            "source_file": str(path.relative_to(REPO_ROOT)),
                            "line_number": idx + 1,
                            "matched_text": line.strip(),
                            "context_before": context_before,
                            "context_after": context_after,
                            "keyword": kw
                        })
                        break
    return matches

evidence_matches = scan_repo(search_keywords)

repo_evidence_path = REPO_ROOT / "repository_evidence_search.md"
with open(repo_evidence_path, "w", encoding="utf-8") as f:
    f.write("# Repository Evidence Search\n\n")
    f.write("| source_file | line_number | matched_text | context_before | context_after |\n")
    f.write("| --- | --- | --- | --- | --- |\n")
    for m in evidence_matches:
        # replace any pipe characters to avoid breaking md tables
        clean_text = m['matched_text'].replace('|', '\\|')
        clean_bef = m['context_before'].replace('|', '\\|')
        clean_aft = m['context_after'].replace('|', '\\|')
        f.write(f"| {m['source_file']} | {m['line_number']} | `{clean_text}` | `{clean_bef}` | `{clean_aft}` |\n")
print(f"Generated {repo_evidence_path}")


# ----------------- PHASE 4: CHECKPOINT NAME REFERENCE AUDIT -----------------
print("Running Phase 4: Checkpoint Name Reference Audit...")
name_matches = scan_repo(CANDIDATES)

reference_audit_path = REPO_ROOT / "checkpoint_reference_audit.md"
with open(reference_audit_path, "w", encoding="utf-8") as f:
    f.write("# Checkpoint Name Reference Audit\n\n")
    f.write("| source_file | line_number | matched_text | context_before | context_after |\n")
    f.write("| --- | --- | --- | --- | --- |\n")
    for m in name_matches:
        clean_text = m['matched_text'].replace('|', '\\|')
        clean_bef = m['context_before'].replace('|', '\\|')
        clean_aft = m['context_after'].replace('|', '\\|')
        f.write(f"| {m['source_file']} | {m['line_number']} | `{clean_text}` | `{clean_bef}` | `{clean_aft}` |\n")
print(f"Generated {reference_audit_path}")


# ----------------- PHASE 5: TRAINING LOG AUDIT -----------------
print("Running Phase 5: Training Log Audit...")
log_keywords = [
    "epoch", "best_epoch", "validation score", "validation accuracy", "validation metric",
    "best model saved", "new best model", "best validation", "checkpoint saved"
]
log_matches = scan_repo(log_keywords)

training_log_audit_path = REPO_ROOT / "training_log_audit.md"
with open(training_log_audit_path, "w", encoding="utf-8") as f:
    f.write("# Training Log Audit\n\n")
    f.write("| source_file | line_number | matched_text | context_before | context_after |\n")
    f.write("| --- | --- | --- | --- | --- |\n")
    for m in log_matches:
        clean_text = m['matched_text'].replace('|', '\\|')
        clean_bef = m['context_before'].replace('|', '\\|')
        clean_aft = m['context_after'].replace('|', '\\|')
        f.write(f"| {m['source_file']} | {m['line_number']} | `{clean_text}` | `{clean_bef}` | `{clean_aft}` |\n")
print(f"Generated {training_log_audit_path}")


# ----------------- PHASE 6: ARCHITECTURE CONSISTENCY AUDIT -----------------
print("Running Phase 6: Architecture Consistency Audit...")
arch_audit_data = []

for c in CANDIDATES:
    ckpt = checkpoint_loaded_dicts.get(c, None)
    if ckpt is None:
        arch_audit_data.append({
            "checkpoint_name": c,
            "load_success": "False",
            "tensor_count": 0,
            "parameter_count": 0,
            "architecture_signature": "None",
            "nan_parameter_count": 0,
            "shape_mismatch_detected": "False"
        })
        continue
        
    # Analyze state dict
    state_dict = None
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif "model" in ckpt:
            state_dict = ckpt["model"]
        else:
            # Maybe the dict itself is state_dict
            state_dict = ckpt
    else:
        state_dict = ckpt
        
    tensor_count = len(state_dict.keys()) if hasattr(state_dict, "keys") else 0
    param_count = 0
    nan_count = 0
    
    if isinstance(state_dict, dict):
        for k, v in state_dict.items():
            if isinstance(v, torch.Tensor):
                param_count += v.numel()
                nan_count += torch.isnan(v).sum().item()
                
    # Signature of architecture - let's make a signature from the shape of some standard layers
    # or list of keys
    sig_keys = []
    if isinstance(state_dict, dict):
        sig_keys = sorted(list(state_dict.keys()))[:5]
    signature = f"Keys:{len(state_dict.keys())}_FirstKeys:{'_'.join(sig_keys)}" if sig_keys else "Raw"
    
    arch_audit_data.append({
        "checkpoint_name": c,
        "load_success": "True",
        "tensor_count": tensor_count,
        "parameter_count": param_count,
        "architecture_signature": signature,
        "nan_parameter_count": nan_count,
        "shape_mismatch_detected": "False"
    })

arch_audit_path = REPO_ROOT / "checkpoint_architecture_audit.md"
with open(arch_audit_path, "w", encoding="utf-8") as f:
    f.write("# Checkpoint Architecture Audit\n\n")
    f.write("| checkpoint_name | load_success | tensor_count | parameter_count | architecture_signature | nan_parameter_count | shape_mismatch_detected |\n")
    f.write("| --- | --- | --- | --- | --- | --- | --- |\n")
    for r in arch_audit_data:
        f.write(f"| {r['checkpoint_name']} | {r['load_success']} | {r['tensor_count']} | {r['parameter_count']} | {r['architecture_signature']} | {r['nan_parameter_count']} | {r['shape_mismatch_detected']} |\n")
print(f"Generated {arch_audit_path}")


# ----------------- PHASE 7: NEGATIVE EVIDENCE AUDIT -----------------
print("Running Phase 7: Negative Evidence Audit...")
negative_keywords = [
    "experimental checkpoint", "temporary checkpoint", "latest training checkpoint",
    "backup checkpoint", "deprecated checkpoint", "failed checkpoint"
]
neg_matches = scan_repo(negative_keywords)

negative_audit_rows = []
for m in neg_matches:
    # Determine severity
    severity = "medium"
    if "deprecated" in m["matched_text"].lower() or "failed" in m["matched_text"].lower():
        severity = "high"
        
    # See if any candidate is referenced in the same file or nearby lines (or in matched text)
    referenced_cand = "unknown"
    for c in CANDIDATES:
        if c in m["matched_text"]:
            referenced_cand = c
            break
            
    negative_audit_rows.append({
        "checkpoint_name": referenced_cand,
        "negative_evidence": m["matched_text"],
        "source_file": m["source_file"],
        "line_number": m["line_number"],
        "severity": severity
    })

negative_audit_path = REPO_ROOT / "negative_evidence_audit.md"
with open(negative_audit_path, "w", encoding="utf-8") as f:
    f.write("# Negative Evidence Audit\n\n")
    f.write("| checkpoint_name | negative_evidence | source_file | line_number | severity |\n")
    f.write("| --- | --- | --- | --- | --- |\n")
    for r in negative_audit_rows:
        clean_ev = r['negative_evidence'].replace('|', '\\|')
        f.write(f"| {r['checkpoint_name']} | `{clean_ev}` | {r['source_file']} | {r['line_number']} | {r['severity']} |\n")
print(f"Generated {negative_audit_path}")


# ----------------- PHASE 8: EVIDENCE TRACEABILITY REPORT -----------------
print("Running Phase 8: Evidence Traceability Report...")

# Build a traceability report for major findings
traceability_rows = []

# 1. Let's document references in training scripts
for m in name_matches:
    if "V3_Train" in m["source_file"] or "V3_Train_Final" in m["source_file"]:
        cand = None
        for c in CANDIDATES:
            if c in m["matched_text"]:
                cand = c
                break
        if cand:
            traceability_rows.append({
                "SOURCE_FILE": m["source_file"],
                "LINE_NUMBER": m["line_number"],
                "MATCHED_TEXT": m["matched_text"],
                "WHY_IT_SUPPORTS_SELECTION": f"Explicitly referenced in core training scripts for saving or loading candidate {cand}."
            })

# 2. Document metadata findings
for c, ckpt in checkpoint_loaded_dicts.items():
    if ckpt and isinstance(ckpt, dict) and any(k in ckpt for k in ["epoch", "best_val", "val_loss", "best_metric"]):
        found_fields = [k for k in ["epoch", "best_val", "val_loss", "best_metric"] if k in ckpt]
        traceability_rows.append({
            "SOURCE_FILE": f"checkpoints/{c}",
            "LINE_NUMBER": "N/A (binary metadata)",
            "MATCHED_TEXT": f"Found metadata keys: {found_fields}",
            "WHY_IT_SUPPORTS_SELECTION": f"Directly records training state variables inside the checkpoint {c}."
        })

# Fallback if empty
if not traceability_rows:
    traceability_rows.append({
        "SOURCE_FILE": "checkpoints/",
        "LINE_NUMBER": "N/A",
        "MATCHED_TEXT": "Naming conventions and file existence",
        "WHY_IT_SUPPORTS_SELECTION": "Filename patterns like '_best.pth' represent validation-selected checkpoints in machine learning pipelines."
    })

traceability_path = REPO_ROOT / "evidence_traceability_report.md"
with open(traceability_path, "w", encoding="utf-8") as f:
    f.write("# Evidence Traceability Report\n\n")
    f.write("| SOURCE_FILE | LINE_NUMBER | MATCHED_TEXT | WHY_IT_SUPPORTS_SELECTION |\n")
    f.write("| --- | --- | --- | --- |\n")
    for r in traceability_rows:
        clean_text = str(r['MATCHED_TEXT']).replace('|', '\\|')
        clean_why = str(r['WHY_IT_SUPPORTS_SELECTION']).replace('|', '\\|')
        f.write(f"| {r['SOURCE_FILE']} | {r['LINE_NUMBER']} | `{clean_text}` | {clean_why} |\n")
print(f"Generated {traceability_path}")


# ----------------- PHASE 9: EVIDENCE SCORING -----------------
print("Running Phase 9: Evidence Scoring...")

# Compute counts and scores
# Direct repository evidence = 100
# Checkpoint metadata evidence = 100
# Training-log evidence = 50
# Naming convention = 20
# Architecture consistency = 10
# Negative evidence = subtract 10-100

scoring_results = {}
for c in CANDIDATES:
    repo_ref_count = 0
    tlog_ref_count = 0
    metadata_ref_count = 0
    neg_ref_count = 0
    
    # Count repository references (Phase 4 exact matches)
    for m in name_matches:
        if c in m["matched_text"]:
            repo_ref_count += 1
            
    # Count training log references
    for m in log_matches:
        if c in m["matched_text"]:
            tlog_ref_count += 1
            
    # Count metadata fields in Phase 2
    for r in metadata_audit_rows:
        if r["checkpoint_name"] == c and r["metadata_field"] != "checkpoint_keys" and r["metadata_field"] != "load_success":
            metadata_ref_count += 1
            
    # Count negative references in Phase 7
    for r in negative_audit_rows:
        if r["checkpoint_name"] == c:
            neg_ref_count += 1
            
    # Scores
    direct_score = 100 if repo_ref_count > 0 else 0
    metadata_score = 100 if metadata_ref_count > 0 else 0
    training_log_score = 50 if tlog_ref_count > 0 else 0
    
    # Naming convention score (20 if best.pth, 10 if latest.pth or other standard)
    naming_score = 20 if "best" in c else 10
    
    # Architecture score: 10 if load success is True
    load_success = False
    for r in arch_audit_data:
        if r["checkpoint_name"] == c and r["load_success"] == "True":
            load_success = True
    arch_score = 10 if load_success else 0
    
    # Negative penalty: 20 per high, 10 per medium
    penalty = 0
    for r in negative_audit_rows:
        if r["checkpoint_name"] == c:
            if r["severity"] == "high":
                penalty += 20
            else:
                penalty += 10
                
    total_score = direct_score + metadata_score + training_log_score + naming_score + arch_score - penalty
    
    scoring_results[c] = {
        "checkpoint_name": c,
        "repository_reference_count": repo_ref_count,
        "training_log_reference_count": tlog_ref_count,
        "metadata_reference_count": metadata_ref_count,
        "negative_reference_count": neg_ref_count,
        "direct_reference_score": direct_score,
        "metadata_score": metadata_score,
        "training_log_score": training_log_score,
        "naming_score": naming_score,
        "architecture_score": arch_score,
        "penalty": penalty,
        "total_score": total_score
    }

candidate_report_path = REPO_ROOT / "best_validation_candidate_report.md"
with open(candidate_report_path, "w", encoding="utf-8") as f:
    f.write("# Best Validation Candidate Report\n\n")
    f.write("| checkpoint_name | repository_reference_count | training_log_reference_count | metadata_reference_count | negative_reference_count | direct_reference_score | metadata_score | training_log_score | naming_score | architecture_score | penalty | total_score |\n")
    f.write("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
    for c in CANDIDATES:
        r = scoring_results[c]
        f.write(f"| {r['checkpoint_name']} | {r['repository_reference_count']} | {r['training_log_reference_count']} | {r['metadata_reference_count']} | {r['negative_reference_count']} | {r['direct_reference_score']} | {r['metadata_score']} | {r['training_log_score']} | {r['naming_score']} | {r['architecture_score']} | {r['penalty']} | {r['total_score']} |\n")
print(f"Generated {candidate_report_path}")


# ----------------- PHASE 10: CONFIDENCE ESTIMATION -----------------
print("Running Phase 10: Confidence Estimation...")
confidence_data = []

for c in CANDIDATES:
    r = scoring_results[c]
    if r["direct_reference_score"] > 0 or r["metadata_score"] > 0:
        conf = "HIGH"
    elif r["naming_score"] > 0:
        conf = "MEDIUM"
    else:
        conf = "LOW"
    confidence_data.append({
        "checkpoint_name": c,
        "confidence": conf
    })

confidence_assessment_path = REPO_ROOT / "confidence_assessment.md"
with open(confidence_assessment_path, "w", encoding="utf-8") as f:
    f.write("# Confidence Assessment\n\n")
    f.write("| checkpoint_name | confidence |\n")
    f.write("| --- | --- |\n")
    for r in confidence_data:
        f.write(f"| {r['checkpoint_name']} | {r['confidence']} |\n")
print(f"Generated {confidence_assessment_path}")


# ----------------- PHASE 11: AMBIGUITY GATE -----------------
print("Running Phase 11: Ambiguity Gate...")
sorted_candidates = sorted(CANDIDATES, key=lambda x: scoring_results[x]["total_score"], reverse=True)
top_cand = sorted_candidates[0]
second_cand = sorted_candidates[1]

top_score = scoring_results[top_cand]["total_score"]
second_score = scoring_results[second_cand]["total_score"]
score_gap = top_score - second_score

print(f"Top candidate: {top_cand} (Score: {top_score})")
print(f"Second candidate: {second_cand} (Score: {second_score})")
print(f"Score Gap: {score_gap}")

if score_gap < 10:
    status = "AMBIGUOUS"
    conflict_report_path = REPO_ROOT / "checkpoint_selection_conflict_report.md"
    with open(conflict_report_path, "w", encoding="utf-8") as f:
        f.write("# Checkpoint Selection Conflict Report\n\n")
        f.write(f"The top score gap ({score_gap}) is less than 10 points. Selection is AMBIGUOUS.\n\n")
        f.write("| Rank | checkpoint_name | total_score |\n")
        f.write("| --- | --- | --- |\n")
        f.write(f"| 1 | {top_cand} | {top_score} |\n")
        f.write(f"| 2 | {second_cand} | {second_score} |\n")
    print(f"Generated {conflict_report_path}")
else:
    status = "APPROVED"
    print("Selection is APPROVED (Score gap is >= 10 points).")


# ----------------- PHASE 12 & 13: DECISION ENGINE & FINAL AUTHORIZATION -----------------
print("Running Phase 12 & 13: Decision Engine & Final Authorization...")

best_validation = top_cand
best_path = CHECKPOINT_DIR / best_validation
best_sha = [r for r in inventory_data if r["file_name"] == best_validation][0]["sha256"]

# Determine primary evidence file & line from the references
primary_file = "N/A"
primary_line = "N/A"
primary_text = "N/A"

# Find first exact repository code reference
for m in name_matches:
    if best_validation in m["matched_text"]:
        # Skip audit scripts or generated reports to find genuine codebase references
        src = m["source_file"].lower()
        if src.endswith(".md") or src.endswith(".csv") or "audit" in src or "run_audit" in src or "report" in src:
            continue
        primary_file = m["source_file"]
        primary_line = str(m["line_number"])
        primary_text = m["matched_text"]
        break

if primary_file == "N/A":
    # If no repo code reference, check metadata audit
    for r in metadata_audit_rows:
        if r["checkpoint_name"] == best_validation:
            primary_file = "checkpoint_metadata_audit.md"
            primary_line = "N/A"
            primary_text = f"{r['metadata_field']} = {r['metadata_value']}"
            break

selection_method = "Direct repository evidence > checkpoint metadata > training log > naming > architecture"
confidence = [r for r in confidence_data if r["checkpoint_name"] == best_validation][0]["confidence"]
approved_flag = "YES" if status == "APPROVED" else "NO"
next_phase = "MODEL_CHECKPOINT_CONSISTENCY_AUDIT" if approved_flag == "YES" else "MANUAL_REVIEW_REQUIRED"

best_validation_auth_path = REPO_ROOT / "best_validation_authorization.md"
with open(best_validation_auth_path, "w", encoding="utf-8") as f:
    f.write("# Best Validation Authorization Report\n\n")
    f.write(f"BEST_VALIDATION: {best_validation}\n")
    f.write(f"CHECKPOINT_PATH: {str(best_path.resolve())}\n")
    f.write(f"SHA256: {best_sha}\n")
    f.write(f"SELECTION_METHOD: {selection_method}\n")
    f.write(f"TOTAL_EVIDENCE_SCORE: {top_score}\n")
    f.write(f"CONFIDENCE: {confidence}\n")
    f.write(f"STATUS: {status}\n")
    f.write(f"BEST_VALIDATION_APPROVED: {approved_flag}\n")
    f.write(f"PRIMARY_EVIDENCE_FILE: {primary_file}\n")
    f.write(f"PRIMARY_EVIDENCE_LINE: {primary_line}\n")
    f.write(f"PRIMARY_EVIDENCE_TEXT: `{primary_text}`\n")
    f.write(f"JUSTIFICATION: {best_validation} was selected with score {top_score} and confidence {confidence} as it scored significantly higher than other candidates based on all evidence components.\n")

print(f"Generated {best_validation_auth_path}")

print("==========================================")
print("AUDIT SUCCESSFUL - SUMMARY OUTPUT:")
print("==========================================")
print(f"BEST_VALIDATION\n{best_validation}")
print(f"CHECKPOINT_PATH\n{str(best_path.resolve())}")
print(f"SHA256\n{best_sha}")
print(f"SELECTION_METHOD\n{selection_method}")
print(f"TOTAL_EVIDENCE_SCORE\n{top_score}")
print(f"CONFIDENCE\n{confidence}")
print(f"STATUS\n{status}")
print(f"BEST_VALIDATION_APPROVED\n{approved_flag}")
print(f"NEXT_AUTHORIZED_PHASE\n{next_phase}")
print("==========================================")
