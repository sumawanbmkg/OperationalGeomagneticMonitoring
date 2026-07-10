import os
import sys
import json
import shutil
import platform
import socket
from datetime import datetime

def abort(message, run_dir, timeline_path, state_path):
    timestamp = datetime.utcnow().isoformat(timespec='seconds') + 'Z'
    # Log failure
    with open(timeline_path, 'a', encoding='utf-8') as log_file:
        log_file.write(f"{timestamp} environment validation FAILED: {message}\n")
    # Update pipeline state
    try:
        with open(state_path, 'r', encoding='utf-8') as f:
            state = json.load(f)
    except Exception:
        state = {}
    state["environment_validation"] = "failed"
    state["failure_reason"] = message
    with open(state_path, 'w', encoding='utf-8') as f:
        json.dump(state, f, indent=2)
    sys.exit(1)

def main():
    # Base paths
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    blind_test_root = os.path.join(project_root, 'Blind_Test_2026')
    # 1. Create immutable run directory
    timestamp_dir = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(blind_test_root, f'run_{timestamp_dir}')
    if os.path.exists(run_dir):
        print(f"Run directory {run_dir} already exists, aborting to avoid reuse.")
        sys.exit(1)
    subdirs = [
        'logs', 'reports', 'telemetry', 'raw_predictions', 'figures',
        'heatmaps', 'event_cases', 'telemetry_snapshots', 'submission_package'
    ]
    try:
        os.makedirs(run_dir)
        for sub in subdirs:
            os.makedirs(os.path.join(run_dir, sub))
    except Exception as e:
        print(f"Failed to create run directory structure: {e}")
        sys.exit(1)
    # 2. Generate immutable run ID
    run_id = datetime.utcnow().strftime('RUN_%Y_%m_%d_%H%M%S_BESTENTROPY')
    # 3. Create run_metadata.json
    metadata = {
        "run_id": run_id,
        "timestamp_utc": datetime.utcnow().isoformat(timespec='seconds') + 'Z',
        "checkpoint": "best_entropy.pth",
        "execution_mode": "STRICT",
        "chronology_mode": "DETERMINISTIC",
        "user": os.getenv('USERNAME') or os.getenv('USER') or 'Admin',
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "description": "Ultra-rigid 2026 blind-test validation"
    }
    metadata_path = os.path.join(run_dir, 'run_metadata.json')
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    # 4. Copy config snapshot
    config_src = os.path.join(project_root, 'config_2026_blindtest.json')
    config_dst = os.path.join(run_dir, 'config_snapshot.json')
    if not os.path.isfile(config_src):
        abort('Config file config_2026_blindtest.json not found.', run_dir,
              os.path.join(run_dir, 'logs', 'execution_timeline.log'),
              os.path.join(run_dir, 'pipeline_state.json'))
    try:
        shutil.copy2(config_src, config_dst)
    except Exception as e:
        abort(f'Failed to copy config snapshot: {e}', run_dir,
              os.path.join(run_dir, 'logs', 'execution_timeline.log'),
              os.path.join(run_dir, 'pipeline_state.json'))
    # 5. Initialize execution_timeline.log
    timeline_path = os.path.join(run_dir, 'logs', 'execution_timeline.log')
    start_ts = datetime.utcnow().isoformat(timespec='seconds') + 'Z'
    with open(timeline_path, 'w', encoding='utf-8') as log_file:
        log_file.write(f"{start_ts} environment validation started\n")
    # 6. Initialize pipeline_state.json
    state = {
        "environment_validation": "started",
        "dataset_manifest": "pending",
        "fingerprint_generation": "pending",
        "leakage_detection": "pending",
        "blindtest_runner": "pending",
        "schema_validation": "pending",
        "telemetry_validation": "pending",
        "scientific_analyses": "pending",
        "local_manifold_validation": "pending",
        "false_recovery_detection": "pending",
        "event_case_generation": "pending",
        "reproducibility_verification": "pending",
        "multi_checkpoint_evaluation": "pending",
        "publication_packaging": "pending"
    }
    state_path = os.path.join(run_dir, 'pipeline_state.json')
    with open(state_path, 'w', encoding='utf-8') as f:
        json.dump(state, f, indent=2)
    # ---------------------------------------------------
    # Validation checks
    # ---------------------------------------------------
    # Helper for logging pass/fail
    def log_status(step, passed, message=''):
        ts = datetime.utcnow().isoformat(timespec='seconds') + 'Z'
        status = 'PASS' if passed else 'FAIL'
        with open(timeline_path, 'a', encoding='utf-8') as log_file:
            log_file.write(f"{ts} {step} {status}: {message}\n")
        # update state if fail
        if not passed:
            state[step] = "failed"
            with open(state_path, 'w', encoding='utf-8') as f:
                json.dump(state, f, indent=2)
            sys.exit(1)
    # DATASET validation
    dataset_path = os.path.join(project_root, 'Blind_Test_Evaluation', 'dataset', '2026.csv')
    if not os.path.isfile(dataset_path):
        abort('Dataset 2026.csv not found.', run_dir, timeline_path, state_path)
    try:
        import pandas as pd
        df = pd.read_csv(dataset_path)
        if df.empty:
            abort('Dataset 2026.csv is empty.', run_dir, timeline_path, state_path)
        if 'timestamp' not in df.columns:
            abort('Dataset 2026.csv missing required timestamp column.', run_dir, timeline_path, state_path)
    except Exception as e:
        abort(f'Dataset validation error: {e}', run_dir, timeline_path, state_path)
    log_status('dataset_validation', True, 'Dataset present and valid')
    # CHECKPOINT validation
    checkpoints = ['best_entropy.pth', 'best_val.pth', 'final.pth']
    ckpt_dir = os.path.join(project_root, 'models')
    for ck in checkpoints:
        ck_path = os.path.join(ckpt_dir, ck)
        if not os.path.isfile(ck_path) or os.path.getsize(ck_path) == 0:
            abort(f'Checkpoint {ck} missing or empty.', run_dir, timeline_path, state_path)
    log_status('checkpoint_validation', True, 'All checkpoints exist')
    # CONFIG validation
    try:
        with open(config_src, 'r', encoding='utf-8') as f:
            cfg = json.load(f)
        # basic required fields example
        required_fields = ['thresholds', 'chronology']
        missing = [field for field in required_fields if field not in cfg]
        if missing:
            abort(f'Config missing required fields: {missing}', run_dir, timeline_path, state_path)
        if not cfg.get('chronology', {}).get('strict', False):
            abort('Config chronology.strict must be true.', run_dir, timeline_path, state_path)
    except Exception as e:
        abort(f'Config validation error: {e}', run_dir, timeline_path, state_path)
    log_status('config_validation', True, 'Config JSON valid')
    # SCRIPT validation
    required_scripts = [
        'validate_environment.py', 'create_dataset_manifest.py', 'generate_fingerprint.py',
        'leakage_detector.py', 'blindtest_runner_2026.py', 'schema_validator.py',
        'telemetry_integrity_validator.py', 'entropy_analysis_2026.py', 'occupancy_analysis_2026.py',
        'suppression_analysis_2026.py', 'adjacent_confusion_analysis_2026.py',
        'local_manifold_validator.py', 'false_recovery_detector.py', 'event_case_generator.py',
        'reproducibility_verification.py', 'generate_publication_figures.py',
        'generate_summary_and_faq.py', 'package_submission.py', 'archive_submission.py'
    ]
    missing_scripts = []
    for s in required_scripts:
        if not os.path.isfile(os.path.join(project_root, 'visualizations', s)):
            missing_scripts.append(s)
    if missing_scripts:
        abort(f'Missing required scripts: {missing_scripts}', run_dir, timeline_path, state_path)
    log_status('script_validation', True, 'All required scripts present')
    # SCHEMA validation
    schema_dir = os.path.join(project_root, 'schemas')
    if not os.path.isdir(schema_dir):
        abort('Schemas directory not found.', run_dir, timeline_path, state_path)
    schema_files = [f for f in os.listdir(schema_dir) if f.endswith('.json')]
    if not schema_files:
        abort('No JSON schema files in schemas directory.', run_dir, timeline_path, state_path)
    # Validate each schema JSON syntax
    for sf in schema_files:
        try:
            with open(os.path.join(schema_dir, sf), 'r', encoding='utf-8') as f:
                json.load(f)
        except Exception as e:
            abort(f'Schema file {sf} invalid JSON: {e}', run_dir, timeline_path, state_path)
    log_status('schema_validation', True, 'Schema directory and files valid')
    # All validations passed – update pipeline state
    state["environment_validation"] = "completed"
    with open(state_path, 'w', encoding='utf-8') as f:
        json.dump(state, f, indent=2)
    # Final log entry
    ts_end = datetime.utcnow().isoformat(timespec='seconds') + 'Z'
    with open(timeline_path, 'a', encoding='utf-8') as log_file:
        log_file.write(f"{ts_end} environment validation completed\n")
    print('STEP 1 – Environment validation completed successfully.')

if __name__ == '__main__':
    main()
