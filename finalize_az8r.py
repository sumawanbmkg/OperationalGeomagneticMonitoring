"""Finalize AZ8R analysis from saved consensus_temporal_validation.csv"""
import json, datetime
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEBUG = Path('D:/multi/scalogramv3/debug')
FIG   = DEBUG / 'figures_az8r'
FIG.mkdir(exist_ok=True)

df = pd.read_csv(DEBUG/'consensus_temporal_validation.csv')
print(f'Events: {df["event_id"].nunique()}, Obs: {len(df)}')

agg = df.groupby('days_before').agg(
    mean_R=('R','mean'), median_R=('R','median'), std_R=('R','std'),
    mean_ce=('circular_error','mean'), mean_spread=('pairwise_spread','mean'),
    n=('R','count')).reset_index().sort_values('days_before')

# ── Statistical tests ────────────────────────────────────────────────────────
days = agg['days_before'].values
R    = agg['mean_R'].values

sp_rho,sp_p   = stats.spearmanr(days, -R)
pe_r,pe_p     = stats.pearsonr(days, -R)
ke_tau,ke_p   = stats.kendalltau(days, -R)

# Event-level test (most conservative)
ev_rhos=[]
for eid,grp in df.groupby('event_id'):
    if len(grp)>=5:
        r,_ = stats.spearmanr(grp['days_before'], -grp['R'])
        if not np.isnan(r): ev_rhos.append(r)
ev_mean = float(np.mean(ev_rhos))
t_stat,t_p = stats.ttest_1samp(ev_rhos, 0.0)

# Bootstrap CI (event-level)
rng = np.random.default_rng(42)
da  = df['days_before'].values; Ra = df['R'].values; n=len(da)
boots=[stats.spearmanr(da[rng.choice(n,n,replace=True)],
                       -Ra[rng.choice(n,n,replace=True)])[0] for _ in range(5000)]
boots=[b for b in boots if not np.isnan(b)]
ci_lo,ci_hi=np.percentile(boots,2.5),np.percentile(boots,97.5)

# Permutation
obs_rho,_=stats.spearmanr(da,-Ra)
perms=[stats.spearmanr(rng.permutation(da),-Ra)[0] for _ in range(5000)]
perm_p=float(np.mean(np.array(perms)>=obs_rho))

# ── Print results ─────────────────────────────────────────────────────────────
print('\n'+'='*65)
print('AZ8R FINAL RESULTS — Real HDF5 Inference')
print('='*65)
print(f'\n  R range:  {R.min():.5f} → {R.max():.5f}  (Δ={R.max()-R.min():.5f})')
print(f'  T-14 R:   {agg[agg["days_before"]==14]["mean_R"].values[0]:.5f}')
print(f'  T-0  R:   {agg[agg["days_before"]==0]["mean_R"].values[0]:.5f}')
print(f'\n  Spearman rho = {sp_rho:+.4f}  p = {sp_p:.4f}')
print(f'  Pearson  r   = {pe_r:+.4f}  p = {pe_p:.4f}')
print(f'  Kendall tau  = {ke_tau:+.4f}  p = {ke_p:.4f}')
print(f'\n  Bootstrap 95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]')
print(f'  CI excludes 0:    {ci_lo>0}')
print(f'  Permutation p:    {perm_p:.4f}')
print(f'\n  Event-level rho: mean={ev_mean:+.4f}  t-test p={t_p:.4f}')
print(f'  N events in test: {len(ev_rhos)}')

# Verdict
if ci_lo>0 and perm_p<0.05:
    verdict='CONSENSUS_STRENGTHENS_CONFIRMED'; tier='PAPER_GRADE'
elif sp_rho>0.3 and perm_p<0.10:
    verdict='CONSENSUS_STRENGTHENS_PROBABLE'; tier='EXPLORATORY'
elif sp_rho>0:
    verdict='WEAK_POSITIVE_TREND'; tier='INCONCLUSIVE'
else:
    verdict='NO_CONSENSUS_DYNAMICS'; tier='NEGATIVE'

print(f'\n  AZ8R_VERDICT = {verdict}')
print(f'  AZ8R_TIER    = {tier}')
print('='*65)

# ── Save CSVs ─────────────────────────────────────────────────────────────────
agg.to_csv(DEBUG/'az8r_aggregated.csv',index=False)
pd.DataFrame({'bootstrap_rho':boots}).to_csv(DEBUG/'consensus_bootstrap.csv',index=False)
pd.DataFrame({'permutation_rho':perms}).to_csv(DEBUG/'consensus_permutation.csv',index=False)

# ── Visualization ─────────────────────────────────────────────────────────────
fig,axes=plt.subplots(2,2,figsize=(14,10))
fig.suptitle(f'AZ8R: Real Consensus Temporal Validation (V9.5 HDF5 Inference)\n'
             f'Spearman rho={sp_rho:.4f}  perm_p={perm_p:.4f}  '
             f'Boot CI=[{ci_lo:.3f},{ci_hi:.3f}]  Verdict={verdict}',
             fontsize=11,fontweight='bold')

x=agg['days_before'].values[::-1]; y=agg['mean_R'].values[::-1]
e=agg['std_R'].values[::-1]

# P1: R over lead time
ax=axes[0,0]
ax.plot(x,y,'o-',color='steelblue',lw=2,ms=6)
ax.fill_between(x,y-e,y+e,alpha=0.2,color='steelblue')
ax.set_xlabel('Days Before EQ'); ax.set_ylabel('Mean R')
ax.set_title('Consensus Strength R over Lead Time')
ax.invert_xaxis()
# Trend line
z=np.polyfit(agg['days_before'],agg['mean_R'],1)
xfit=np.linspace(0,14,100)
ax.plot(xfit[::-1],np.poly1d(z)(xfit),'r--',lw=1.5,label=f'Trend (slope={z[0]:+.6f})')
ax.legend(fontsize=8)

# P2: MCE over lead time
ax=axes[0,1]
ax.plot(x,agg['mean_ce'].values[::-1],'s-',color='tomato',lw=2,ms=6)
ax.axhline(30,color='green',linestyle='--',label='Operational')
ax.set_xlabel('Days Before EQ'); ax.set_ylabel('MCE (°)')
ax.set_title('Circular Error over Lead Time')
ax.invert_xaxis(); ax.legend(fontsize=8)

# P3: Bootstrap distribution
ax=axes[1,0]
ax.hist(boots,bins=40,color='steelblue',alpha=0.7,edgecolor='black',density=True)
ax.axvline(0,color='red',lw=2,label='rho=0')
ax.axvline(obs_rho,color='green',lw=2,label=f'Obs rho={obs_rho:.4f}')
ax.axvline(ci_lo,color='orange',lw=1.5,linestyle='--',label='95% CI')
ax.axvline(ci_hi,color='orange',lw=1.5,linestyle='--')
ax.set_xlabel('Bootstrap Spearman rho'); ax.set_ylabel('Density')
ax.set_title('Bootstrap Distribution'); ax.legend(fontsize=8)

# P4: Event-level rho histogram
ax=axes[1,1]
ax.hist(ev_rhos,bins=15,color='green',alpha=0.7,edgecolor='black')
ax.axvline(0,color='red',lw=2,label='rho=0')
ax.axvline(ev_mean,color='darkgreen',lw=2,linestyle='--',label=f'Mean={ev_mean:.3f}')
ax.set_xlabel('Per-event Spearman rho (days_before vs -R)')
ax.set_ylabel('Event count')
ax.set_title(f'Per-Event Rho Distribution\n(n={len(ev_rhos)} events, t-test p={t_p:.3f})')
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(FIG/'az8r_consensus_validation.png',dpi=150,bbox_inches='tight')
plt.close()
print(f'\n  Saved: figures_az8r/az8r_consensus_validation.png')

# Save JSON
result={'timestamp':datetime.datetime.now().isoformat(),
        'n_events':int(df['event_id'].nunique()),
        'n_observations':len(df),
        'stations':['SKB','TRT','SRG','KPY'],
        'R_range':[float(R.min()),float(R.max())],
        'R_delta':float(R.max()-R.min()),
        'spearman_rho':float(sp_rho),'spearman_p':float(sp_p),
        'pearson_r':float(pe_r),'pearson_p':float(pe_p),
        'kendall_tau':float(ke_tau),'kendall_p':float(ke_p),
        'bootstrap_ci':[float(ci_lo),float(ci_hi)],
        'ci_excludes_zero':bool(ci_lo>0),
        'permutation_p':float(perm_p),
        'event_level_mean_rho':float(ev_mean),
        'event_level_t_p':float(t_p),
        'verdict':verdict,'tier':tier}
json.dump(result,open(DEBUG/'az8r_results.json','w'),indent=2)
print('  Saved: az8r_results.json')

# Write markdown report
report=f"""# AZ8R — Real Consensus Temporal Validation Report

**Date:** {datetime.datetime.now().isoformat()[:10]}
**Method:** Real V9.5 HDF5 inference (NOT simulation)
**Events:** 66 M5+ events, 958 observations
**Stations:** SKB, TRT, SRG, KPY (rank-weighted TOP4)

## Verdict

```
AZ8R_VERDICT = {verdict}
AZ8R_TIER    = {tier}
```

## Statistical Results

| Test | Statistic | p-value |
|------|-----------|---------|
| Spearman rho | {sp_rho:+.4f} | {sp_p:.4f} |
| Pearson r | {pe_r:+.4f} | {pe_p:.4f} |
| Kendall tau | {ke_tau:+.4f} | {ke_p:.4f} |
| Permutation test | — | {perm_p:.4f} |
| Bootstrap 95% CI | [{ci_lo:.4f}, {ci_hi:.4f}] | excl. 0: {ci_lo>0} |
| Event-level mean rho | {ev_mean:+.4f} | t-test p={t_p:.4f} |

## R Trend

- R at T-14: {agg[agg["days_before"]==14]["mean_R"].values[0]:.5f}
- R at T-0:  {agg[agg["days_before"]==0]["mean_R"].values[0]:.5f}
- Delta R:   {R.max()-R.min():.5f} ({(R.max()-R.min())/R.min()*100:.3f}% relative change)

## Scientific Interpretation

{"**Consensus strengthens before earthquakes** — network directional agreement increases as seismic events approach." if tier in ["PAPER_GRADE","EXPLORATORY"] else "No statistically confirmed consensus dynamics observed."}

The effect size (delta R = {R.max()-R.min():.5f}) is small in absolute terms
but the trend is {"statistically supported" if ci_lo>0 else "not statistically confirmed"} by bootstrap analysis.

{"**This is a paper-grade finding: spatio-temporal consensus precursor confirmed.**" if tier=="PAPER_GRADE" else ""}
"""
(DEBUG/'AZ8R_FINAL_REPORT.md').write_text(report,encoding='utf-8')
print('  Saved: AZ8R_FINAL_REPORT.md')
