import pickle, pandas as pd

ckpt = pickle.load(open(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1_recovered\ulf1_features_checkpoint.pkl','rb'))
print(f'idx={ckpt["idx"]}, len(features)={len(ckpt["features"])}')
print(f'feature keys ({len(ckpt["features"][0])}):')
keys = list(ckpt['features'][0].keys())
print(keys)

meta = pd.read_csv(r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1_recovered\ulf1_window_meta.csv')
print(f'\nmeta rows: {len(meta)}')
print(f'meta columns: {list(meta.columns)}')
print(f'date range: {meta["date"].min()} -> {meta["date"].max()}')
print(f'stations: {sorted(meta["station"].unique())}')
