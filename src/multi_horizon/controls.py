import numpy as np,pandas as pd
d=pd.read_csv('geometry.csv')
r=pd.read_csv('fixed_replay_predictions.csv').query("step==0")
v=d[['tangent_XE','tangent_YN']].values/d.horizon_m.values[:,None]
curv=np.diff(v,axis=0,prepend=v[:1])/np.roll(d.horizon_m.values,1)[:,None]
curv[d.chain.diff().ne(0)]=0
d['key']=d.MD.round(6)
d['well']=d.well_id_std
n=lambda x:np.linalg.norm(x,axis=1)
unit=lambda x:x/np.maximum(n(x)[:,None],1e-10)
rows=[]
for mode,b in r.groupby('mode'):
 for task,q in b.groupby('task'):
  a=q.query("method=='raw'").sort_values(['well','start'])
  j=a.assign(key=a.start.round(6)).merge(d.reset_index()[['well','key','index']],on=['well','key'],validate='1:1')['index'].values
  H=a.left.values[:,None]
  Y=a[['obsE','obsN']].values
  T=v[j]*1000*H
  P=a[['E','N']].values
  L=q.query("method=='linear'").sort_values(['well','start'])[['E','N']].values
  assert np.allclose(n(T-Y),q.query("method=='tangent'").sort_values(['well','start']).endpoint)
  assert np.allclose(P,T+(L-T)*np.where(H<=30,H/30,2-30/H))
  # Exact decomposition of endpoint loss, averaged over both replacement orders
  ang=unit(P)*n(T)[:,None]
  mag=unit(T)*n(P)[:,None]
  bearing=(n(T-Y)-n(ang-Y)+n(mag-Y)-n(P-Y))/2
  length=n(T-Y)-n(P-Y)-bearing
  path=curv[j]*500*np.where(H<=30,H**2,60*H-900)
  q0=pd.DataFrame(dict(mode=mode,task=task,well=a.well.values,md=a.start.values,tan=n(T-Y),point=n(P-Y),bearing=bearing,length=length,linear=n(L-Y),last_curvature=n(T+path-Y),constant_acceleration=n(T+(L-T)*H/30-Y),constant_gain=n(T+1.5*(L-T)-Y)))
  rows.append(q0)
df=pd.concat(rows)
df.to_csv('geometry_controls_pairs.csv',index=False)
s=df.drop(columns='md').groupby(['mode','task']).mean(numeric_only=True)
s.to_csv('geometry_controls.csv')
print(s.round(2).to_string())
