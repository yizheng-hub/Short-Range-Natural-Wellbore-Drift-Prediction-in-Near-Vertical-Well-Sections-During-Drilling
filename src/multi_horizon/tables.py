from pathlib import Path
import numpy as np
import pandas as pd
import sys
folder=Path.cwd()
project=Path(sys.argv[1])
z=pd.read_csv(folder/'robustness.csv')
w=pd.read_csv(folder/'robustness_wells.csv')
g=pd.read_csv(folder/'geometry_controls.csv')
keys={well:f'W{i:02d}' for i,well in enumerate(sorted(w.well.unique()),1)}
def table(id):
 name,h={'1':('Mean horizontal endpoint error (mm) and reduction relative to tangent projection (%) with paired 95% bootstrap intervals.','Group|Target|Tangent|Model|Reduction [95% interval]'),'S1':('Endpoint gains (%) with equal well weights and the smallest pooled gain after omitting one well.','Group|Target|Equal weight|Minimum|Wells improved'),'S2':('Mean endpoint errors at 100 m by well (mm) and relative reduction (%).','Group|Well|Tangent|Model|Reduction'),'S3':('Mean endpoint error (mm) by propagation rule. Bend extends the last observed bend for 30 m.','Group|Target|Bend|Linear|Quadratic|Finite turn'),'S4':('Endpoint error reductions (%) for archived coordinates, stricter operating labels and minimum curvature coordinates.','Group|Target|Archive|Strict|Minimum curvature')}[id]


 rows=[h.split('|')]
 for m,label in [('whole','All'),('later','Later')]:
  if id=='S2':
   for a in w.query("mode==@m and task==100 and source=='archive'").sort_values('well',key=lambda s:s.map(keys)).itertuples():rows.append([label,keys[a.well],a.tan,a.point,a.gain])
   continue
  for t in [1,2,3,30,60,100]:
   r=z.query('mode==@m and task==@t').set_index('source');a=r.loc['archive'];b=g.query('mode==@m and task==@t').iloc[0]
   rows.append([label,'St. '+str(t) if t<4 else str(t)+' m']+{'1':[a.tangent,a.model,f'{a.gain:.2f} [{a.lo:.2f}, {a.hi:.2f}]'],'S1':[a.well_equal_gain,a.loo_min,f'{int(a.wins)}/{int(a.wells)}'],'S3':[b.last_curvature,b.linear,b.constant_acceleration,b.point],'S4':[a.gain,r.loc['strict'].gain,r.loc['minimum_curvature'].gain]}[id])

 return pd.DataFrame(rows[1:],columns=rows[0])

tables=folder/'Tables'
tables.mkdir(exist_ok=True)
for name in ('1','S1','S2','S3','S4'):
 table(name).to_csv(tables/f'Table_{name}.csv',index=False,float_format='%.2f')

r=pd.read_csv('fixed_replay_predictions.csv')
results=[]
for (m,k),a in r.query("step==0").groupby(['mode','task']):
 t=a.query("method=='tangent'").set_index(['well','start']).sort_index()
 p=a.query("method=='raw'").set_index(['well','start']).sort_index()
 assert t.index.is_unique and t.index.equals(p.index)
 assert len(p)==(633 if m=='whole' else 274)
 ref=z.query("mode==@m and task==@k and source=='archive'").iloc[0]
 for b,n in [(p,'model'),(t,'tangent')]:
  np.testing.assert_allclose(np.hypot(b.E-b.obsE,b.N-b.obsN),b.endpoint,atol=1e-7)
  np.testing.assert_allclose(b.endpoint.mean(),ref[n],atol=1e-7)
  ang=np.degrees(abs(np.arctan2(b.E*b.obsN-b.N*b.obsE,b.E*b.obsE+b.N*b.obsN)))
  results.append([m,k,n,len(b),b.endpoint.mean(),b.distance.mean(),b.endpoint.quantile(.9),ang.median(),ang.quantile(.9),100*(p.endpoint<t.endpoint).mean()])
pd.DataFrame(results,columns='group target method n endpoint_mm distance_mae_mm p90_mm median_deg p90_deg forecast_win_pct'.split()).to_csv('distributions.csv',index=False)

rows=[]
for m,a in pd.read_csv('geometry_controls_pairs.csv').query('task==100').groupby('mode'):
 b=a.groupby('well')[['point','constant_acceleration','last_curvature']].mean()
 for name in ['constant_acceleration','last_curvature']:
  x=(b[name]-b.point).values
  boot=np.random.default_rng(42).choice(x,(20000,len(x))).mean(1)
  drop=(x.sum()-x)/(len(x)-1)
  rows.append([m,name,x.mean(),*np.quantile(boot,[.025,.975]),drop.min(),drop.max()])
pd.DataFrame(rows,columns='group alternative alternative_minus_model_mm lo hi drop_min drop_max'.split()).to_csv('paired_rules.csv',index=False)
for fig in ['1','2','3','4','5','6','7','S1','S2','S3','S4','S5']:
 for ext in ['png','pdf']:
  if (folder/'Figures'/f'Figure_{fig}.{ext}').stat().st_size<1000:raise ValueError(fig)

# Auxiliary 30 m comparison uses all eligible grid origins.
source=project/'data'
if not (source/'sequence_seed_stability_23d_1m_h30m/sequence_seed_summary.csv').is_file():
 print('Station tables complete. Supply auxiliary grid summaries for Table S5.')
 sys.exit(0)
models=pd.read_csv(source/'model_comparison_23d_1m_h30m/model_vector_metrics.csv').query("scope=='pooled_oof'").set_index('predictor')
seq=pd.read_csv(source/'sequence_seed_stability_23d_1m_h30m/sequence_seed_summary.csv').set_index('variant')
assert (models.n==40220).all()
grid=[]
for key,label in [('ridge_direct','Ridge'),('random_forest_direct','Random forest'),('extra_trees_direct','Extra trees'),('hist_gradient_boosting_direct','Histogram boosting'),('xgboost_direct','XGBoost'),('lightgbm_direct','LightGBM'),('current_attitude_tangent','Tangent'),('nested_physics_lightgbm','LightGBM')]:
 b=models.loc[key]
 grid.append([label,'Direct' if key.endswith('_direct') else ('Geometric' if label=='Tangent' else 'Residual'),f'{b.endpoint_vector_MAE_m*1000:.2f}',f'{b.direction_MAE_deg:.2f}','—'])
for key,label in [('nested_lstm_residual','LSTM'),('nested_gru_residual','GRU')]:
 b=seq.loc[key]
 grid.append([label,'Residual',f'{b.endpoint_MAE_mean_m*1000:.2f}',f'{b.direction_MAE_mean_deg:.2f}',f'{b.endpoint_MAE_sd_m*1000:.2f}'])
pd.DataFrame(grid,columns=['Predictor','Target','Position (mm)','Bearing (°)','Seed SD (mm)']).to_csv(tables/'Table_S5.csv',index=False)


print('[PASS] 12 evaluations, six tables and twelve figures')