import pandas as pd, numpy as np
from pathlib import Path
from scipy import stats

DEBUG = Path('D:/multi/scalogramv3/debug')
p = DEBUG / 'consensus_temporal_validation.csv'
if not p.exists():
    print('File not saved yet - inference still running')
else:
    df = pd.read_csv(p)
    n_ev = df['event_id'].nunique()
    n_obs = len(df)
    print(f'Events: {n_ev}, Observations: {n_obs}')
    agg = df.groupby('days_before').agg(
        mean_R=('R','mean'), std_R=('R','std'), n=('R','count')).reset_index()
    print('\nLead-time consensus table:')
    print(agg.sort_values('days_before', ascending=False).to_string(index=False))
    rho, pv = stats.spearmanr(agg['days_before'], -agg['mean_R'])
    print(f'\nSpearman rho={rho:.4f} p={pv:.4f}')
    print(f'R range: {agg["mean_R"].min():.5f} to {agg["mean_R"].max():.5f}')
    print(f'R at T0: {agg[agg["days_before"]==0]["mean_R"].values}')
    print(f'R at T-14: {agg[agg["days_before"]==14]["mean_R"].values}')
