import os, time
recovered_dir = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1_recovered'
files = ['ulf1_feature_matrix.csv', 'ulf1_features.h5', 'ulf1_feature_metadata.json']
for f in files:
    path = os.path.join(recovered_dir, f)
    if os.path.exists(path):
        sz = os.path.getsize(path)
        mtime = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(path)))
        print(f'  {f}: {sz/1e6:.1f} MB, modified {mtime}')
    else:
        print(f'  {f}: NOT EXISTS')

# Check checkpoint file size
ckpt = os.path.join(recovered_dir, 'ulf1_features_checkpoint.pkl')
if os.path.exists(ckpt):
    sz = os.path.getsize(ckpt)
    mtime = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(ckpt)))
    print(f'  checkpoint.pkl: {sz/1e6:.1f} MB, modified {mtime}')
    # Estimate progress: ~30MB for 50k features, so size * 50000 / 30MB
    import math
    estimated_idx = int(sz / 30554809 * 50000)
    print(f'  estimated windows: ~{estimated_idx}')
