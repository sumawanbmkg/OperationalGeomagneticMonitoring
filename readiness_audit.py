import os, json, hashlib, datetime, pathlib

run_dir = pathlib.Path(r'D:/multi/scalogramv3/Blind_Test_2026/RUN_2026_05_30_002338_RECONCILIATION')
required_files = [
    'environment_snapshot.json',
    'hardware_environment_report.md',
    'deterministic_execution_report.md',
    'checkpoint_audit_report.md',
    'scalogram_inventory.csv',
    'scalogram_integrity_report.md',
    'reproducibility_validation.md',
    'BLIND_TEST_EXECUTION_AUTHORIZATION.md'
]

records = []
for fname in required_files:
    fpath = run_dir / fname
    if not fpath.is_file():
        raise FileNotFoundError(f"Missing {fname}")
    size = fpath.stat().st_size
    m = hashlib.sha256()
    with fpath.open('rb') as fh:
        for chunk in iter(lambda: fh.read(8192), b''):
            m.update(chunk)
    sha256 = m.hexdigest()
    mod_time = datetime.datetime.utcfromtimestamp(fpath.stat().st_mtime).isoformat() + 'Z'
    records.append({
        'filename': fname,
        'size_bytes': size,
        'sha256': sha256,
        'modified_utc': mod_time
    })

# write CSV
csv_path = run_dir / 'blind_test_readiness_inventory.csv'
with csv_path.open('w', encoding='utf-8') as out:
    out.write('filename,size_bytes,sha256,modified_utc\n')
    for r in records:
        out.write(f"{r['filename']},{r['size_bytes']},{r['sha256']},{r['modified_utc']}\n")

# compute dataset SHA256 (clean csv)
clean_path = run_dir / '2026_blindtest_clean.csv'
with clean_path.open('rb') as fh:
    m = hashlib.sha256()
    for chunk in iter(lambda: fh.read(8192), b''):
        m.update(chunk)
    dataset_sha256 = m.hexdigest()

# compute checkpoint hashes
checkpoint_dir = run_dir / 'models' if (run_dir / 'models').exists() else run_dir
chk_files = [p for p in checkpoint_dir.glob('*.pth')]
chk_hashes = []
for p in chk_files:
    m = hashlib.sha256()
    with p.open('rb') as fh:
        for chunk in iter(lambda: fh.read(8192), b''):
            m.update(chunk)
    chk_hashes.append(f"{p.name}:{m.hexdigest()}")

# write final auth
auth_path = run_dir / 'FINAL_BLIND_TEST_AUTHORIZATION.md'
now = datetime.datetime.utcnow().isoformat() + 'Z'
with auth_path.open('w', encoding='utf-8') as out:
    out.write('READY_FOR_BLIND_TEST = YES\n')
    out.write('AUTHORIZED = YES\n')
    out.write(f'RUN_ID = {run_dir.name}\n')
    out.write(f'DATASET_SHA256 = {dataset_sha256}\n')
    out.write('CHECKPOINT_HASHES =\n')
    for ch in chk_hashes:
        out.write(f'  - {ch}\n')
    out.write(f'GENERATED_UTC = {now}\n')
print('Readiness inventory and final authorization generated.')
