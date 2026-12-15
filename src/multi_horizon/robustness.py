import pandas as pd,numpy as np
d=pd.read_csv('geometry.csv')
a=pd.read_csv('fixed_replay_predictions.csv').query('step==0')
stats=pd.read_csv('fixed_replay_stats.csv')
idx=np.where(d.chain.values[:-3]==d.chain.values[3:])[0]
h=d.horizon_m.values
t=d[['tangent_XE','tangent_YN']].values/h[:,None]
v=np.c_[t,np.sqrt(1-(t*t).sum(1))]
az=np.radians(d.end_az.values)
inc=np.radians(d.end_inc.values)
end=np.c_[np.sin(inc)*np.sin(az),np.sin(inc)*np.cos(az),np.cos(inc)]
dog=np.arccos((v*end).sum(1).clip(-1,1))
n=lambda x:np.linalg.norm(x,axis=-1)
def arc(i,H):
 result=np.zeros((len(i),2))
 z=H.copy()
 for j in range(4):
  k=i+j
  frac=np.clip(z/h[k],0,1)
  theta=dog[k]
  partial=((1-frac)*np.sinc((1-frac)*theta/np.pi))[:,None]*v[k]+(frac*np.sinc(frac*theta/np.pi))[:,None]*end[k]
  partial/=np.sinc(theta/np.pi)[:,None]
  b=theta*frac/2
  result+=(v[k]+partial)[:,:2]*(500*h[k]*frac*np.sinc(b/np.pi)/np.cos(b))[:,None]
  z-=h[k]
 assert (z<1e-5).all()
 return result
rows=[];details=[]
for (mode,task),q in a.groupby(['mode','task']):
 order=idx[d.well_id_std.values[idx].astype(str)!='']
 order=order[np.isin(d.well_id_std.values[order],q.well)]
 def model(key):
  b=q[q.method==key].sort_values(['well','start'])
  assert np.array_equal(d.well_id_std.values[order],b.well) and np.allclose(d.MD.values[order],b.start)
  return b
 raw=model('raw');tan=model('tangent')
 H=raw.left.values
 pred=raw[['E','N']].values
 T=tan[['E','N']].values
 y=raw[['obsE','obsN']].values
 assert np.allclose(n(pred-y),raw.endpoint)
 strict=d.strict_history.values[order]&np.all(d.strict_future.values[order[:,None]+np.arange(4)],axis=1)
 for name,Y,keep in [('archive',y,H>0),('strict',y,strict),('minimum_curvature',arc(order,H),H>0)]:
  e=pd.DataFrame(dict(well=raw.well.values,point=n(Y-pred),tan=n(Y-T),dist=abs(n(Y)-n(pred)),td=abs(n(Y)-n(T))))[keep]
  s=e.groupby('well').sum()
  gain=lambda f:100*(1-f.point/f.tan)
  drop=gain(s.sum()-s)
  ids=np.random.default_rng(800).integers(len(s),size=(20000,len(s)))
  ci=np.quantile(100*(1-s.point.values[ids].sum(1)/s.tan.values[ids].sum(1)),[.025,.975])
  rows.append([mode,task,name,len(e),len(s),e.tan.mean(),e.point.mean(),gain(e.sum(numeric_only=True)),*ci,gain(s).mean(),drop.min(),sum(s.point<s.tan),e.td.mean(),e.dist.mean()])
  details.append(s.div(e.groupby('well').size(),axis=0).assign(mode=mode,task=task,source=name,gain=gain(s),gain_after_exclusion=drop))
  if name=='archive':
   test=stats.query("mode==@mode and task==@task and step==0 and method=='raw' and base=='tangent'")
   assert abs(test.change.item()-rows[-1][7])<1e-7
s=pd.DataFrame(rows,columns='mode task source n wells tangent model gain lo hi well_equal_gain loo_min wins tangent_distance model_distance'.split())
s.to_csv('robustness.csv',index=False)
pd.concat(details).to_csv('robustness_wells.csv')
print(s.query('task in [3,100]').round(2).to_string(index=False))
