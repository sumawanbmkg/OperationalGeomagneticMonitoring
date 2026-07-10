def run_feature_extraction(h5_path, meta_path):
    """Run feature extraction on the windowed data."""
    print('\n' + '=' * 70)
    print('  FEATURE EXTRACTION')
    print('=' * 70)

    if not h5_path.exists():
        print(f'  [ERROR] {h5_path} not found')
        return None, None, None
    if not meta_path.exists():
        print(f'  [ERROR] {meta_path} not found')
        return None, None, None

    meta_df = pd.read_csv(meta_path)
    n_windows = len(meta_df)
    print(f'  Input: {n_windows} windows from {h5_path}')

    t0 = time.time()
    all_features = []

    with h5py.File(h5_path, 'r') as f:
        H_raw = f['H_raw']
        D_raw = f['D_raw']
        Z_raw = f['Z_raw']
        H_det = f['H_det']
        D_det = f['D_det']
        Z_det = f['Z_det']

        for i in range(n_windows):
            if (i + 1) % 2000 == 0 or i == 0 or i == n_windows - 1:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                eta = (n_windows - i - 1) / rate if rate > 0 else 0
                print(f'  [{i+1}/{n_windows}] {elapsed:.1f}s elapsed, ETA {eta:.0f}s')

            h_r = np.array(H_raw[i], dtype=np.float32)
            d_r = np.array(D_raw[i], dtype=np.float32)
            z_r = np.array(Z_raw[i], dtype=np.float32)
            h_d = np.array(H_det[i], dtype=np.float32)
            d_d = np.array(D_det[i], dtype=np.float32)
            z_d = np.array(Z_det[i], dtype=np.float32)

            feats = extract_all_features(h_d, d_d, z_d, h_r, d_r)
            all_features.append(feats)

    elapsed = time.time() - t0
    print(f'  Feature extraction: {n_windows} windows in {elapsed:.1f}s '
          f'({n_windows / elapsed:.1f} windows/s)')

    feat_df = pd.DataFrame(all_features)

    # Build output with meta
    index_cols = ['station', 'date', 'window_idx', 't_start', 't_end', 'frac_valid',
                  'h_rms', 'd_rms', 'z_rms']
    meta_index = meta_df[index_cols].copy()
    result = pd.concat([meta_index.reset_index(drop=True),
                        feat_df.reset_index(drop=True)], axis=1)

    out_csv = OUT / 'ulf1_feature_matrix.csv'
    result.to_csv(out_csv, index=False)
    print(f'  Feature matrix: {out_csv} ({len(result)} rows, {len(result.columns)} cols)')

    out_h5 = OUT / 'ulf1_features.h5'
    with h5py.File(out_h5, 'w') as f:
        for col in feat_df.columns:
            f.create_dataset(col, data=feat_df[col].values.astype(np.float32))
        f.attrs['n_windows'] = n_windows
        f.attrs['n_features'] = len(feat_df.columns)
        f.attrs['created'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    print(f'  Features HDF5: {out_h5}')

    # Feature metadata
    feat_meta = {}
    for col in feat_df.columns:
        if col.startswith('td_'):
            cat = 'time_domain'
        elif col.startswith('sp_'):
            cat = 'spectral'
        elif col.startswith('dyn_'):
            cat = 'dynamical'
        elif col.startswith('cx_'):
            cat = 'complexity'
        elif col.startswith('pol_'):
            cat = 'polarization'
        elif col.startswith('d_') or col.startswith('z_'):
            cat = 'time_domain_multi_comp'
        else:
            cat = 'other'
        feat_meta[col] = {
            'category': cat,
            'mean': float(feat_df[col].mean()),
            'std': float(feat_df[col].std()),
            'nan_frac': float(feat_df[col].isna().mean()),
        }

    out_json = OUT / 'ulf1_feature_metadata.json'
    with open(out_json, 'w') as f:
        json.dump({
            'n_features': len(feat_df.columns),
            'n_windows': n_windows,
            'win_len': WIN_LEN,
            'fs_hz': FS,
            'feature_categories': {
                'time_domain': [c for c in feat_df.columns if c.startswith('td_')],
                'spectral': [c for c in feat_df.columns if c.startswith('sp_')],
                'dynamical': [c for c in feat_df.columns if c.startswith('dyn_')],
                'complexity': [c for c in feat_df.columns if c.startswith('cx_')],
                'polarization': [c for c in feat_df.columns if c.startswith('pol_')],
            },
            'feature_stats': feat_meta,
        }, f, indent=2)
    print(f'  Feature metadata: {out_json}')

    # Summary
    print(f'\n  ── Feature Summary ──')
    print(f'  Total features: {len(feat_df.columns)}')
    for cat, cols in [('time_domain', [c for c in feat_df.columns if c.startswith('td_')]),
                       ('spectral', [c for c in feat_df.columns if c.startswith('sp_')]),
                       ('dynamical', [c for c in feat_df.columns if c.startswith('dyn_')]),
                       ('complexity', [c for c in feat_df.columns if c.startswith('cx_')]),
                       ('polarization', [c for c in feat_df.columns if c.startswith('pol_')])]:
        print(f'    {cat}: {len(cols)} features')
    nan_frac = feat_df.isna().mean().mean()
    print(f'  Overall NaN fraction: {nan_frac:.4f}')

    print('\n  FEATURE EXTRACTION DONE')
    print('=' * 70)

    return result, feat_df, feat_meta
