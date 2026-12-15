import sys
quadratic='--quadratic' in sys.argv
import numpy as np,pandas as pd
d=pd.read_csv('geometry.csv')
p=pd.read_parquet('pairs.parquet')
w=d.well_id_std.values
late=p.query("protocol=='later_wells'").well_id_std.unique()
h=d.horizon_m.values
md=d.MD.values
chain=d.chain.values
n=lambda x:np.linalg.norm(x,axis=-1)
y=d[['truth_XE','truth_YN']].values*1000
slope=d[['tangent_XE','tangent_YN']].values*1000/h[:,None]
u=slope/n(slope)[:,None]
B=np.stack([u,np.c_[-u[:,1],u[:,0]]],axis=1)
assert d.groupby('chain').current_XE_source.nunique().max()==1
ids=np.flatnonzero(chain[:-3]==chain[3:])
assert len(ids)==633 and (np.convolve(h,np.ones(4),'valid')[ids]>=100).all()
assert abs(np.diff(md)-h[:-1])[np.diff(chain)==0].max()<1e-6
assert (h[ids]+h[ids+1]+h[ids+2]<100).all()
W=w[ids];D=md[ids];C=chain[ids];U=slope[ids];R=B[ids]
def target(horizon):
 a=ids[:,None]+np.arange(4)
 H=h[a]
 distance=H[:,:horizon].sum(1) if horizon<=3 else np.full(len(ids),float(horizon))
 weights=np.clip((distance[:,None]-H.cumsum(1)+H)/H,0,1)
 assert np.allclose((weights*H).sum(1),distance)
 truth=(weights[:,:,None]*y[a]).sum(1)
 # Last original station used for verifying an earlier forecast
 available=(H*(weights>1e-7)).sum(1)+D
 return distance,truth,available

rows=[]
for mode,protocol in [('whole','whole_well'),('later','later_wells')]:
 ref=p[p.protocol==protocol].sort_values(['well_id_std','MD'])
 valid=np.flatnonzero(np.isin(w,ref.well_id_std))
 assert np.array_equal(w[valid],ref.well_id_std) and np.allclose(md[valid],ref.MD)
 for task in [1,2,3,30,60,100]:
  H,Y,_=target(task)
  for step in range(4):
   i=ids[np.isin(ids,valid)]
   J=i+step
   traveled=sum((h[i+k] for k in range(step)),np.zeros(len(i)))
   remaining=H[np.isin(ids,valid)]-traveled
   keep=remaining>1e-5
   if not keep.any():continue
   Y0=Y[np.isin(ids,valid)][keep]
   i=i[keep];J=J[keep];L=remaining[keep,None]
   assert np.all(chain[J]==chain[i])
   pre=sum((y[i+k] for k in range(step)),np.zeros_like(Y0))
   T=pre+slope[J]*L
   raw=np.full_like(y,np.nan)
   raw[valid]=ref[['pred_XE','pred_YN']].values*1000
   out={}
   for key,F in [('raw',raw)]:
    rate=F/h[:,None]-slope
    piecewise=T+rate[J]*np.where(L<=30,L**2/30,2*L-30)
    fixed=T+rate[J]*(L**2/30) if quadratic else piecewise
    residual=(y-F)/h[:,None]
    delta=np.zeros_like(fixed)
    for k in range(step):
     assert np.all(md[i+k]+h[i+k]<=md[J]+1e-6)
     delta+=residual[i+k]/step
    out[key]=fixed
    out[key+'_feedback']=fixed+.2*L*delta
   out.update(piecewise=piecewise,tangent=T,linear=T+rate[J]*L)
   for label,pred in out.items():
    q=pd.DataFrame(dict(mode=mode,task=task,step=step,well=w[i],start=md[i],now=md[J],left=L[:,0],method=label,endpoint=n(pred-Y0),distance=abs(n(pred-pre)-n(Y0-pre)),E=pred[:,0],N=pred[:,1],obsE=Y0[:,0],obsN=Y0[:,1]))
    rows.append(q)
r=pd.concat(rows)
r.to_csv('fixed_replay_predictions.csv',index=False)
keys=['mode','task','step']
a=r.pivot(index=keys+['well','start'],columns='method',values='endpoint')
assert not a.isna().any().any()
b=a.groupby(level=keys+['well']).mean()
b.to_csv('fixed_replay_wells.csv')
z=[]
for k,g in a.groupby(level=keys):
 t=g.groupby(level='well').sum()
 c=g.groupby(level='well').size().values
 idx=np.random.default_rng(174).integers(len(c),size=(20000,len(c)))
 def bt(x):return x.values[idx].sum(1)/c[idx].sum(1)
 for method,base in [('raw','tangent'),('raw','linear'),('raw','piecewise'),('raw_feedback','raw')]:
  scale=lambda x,y:100*(1-x/y) if base=='tangent' else y-x
  dist=scale(bt(t[method]),bt(t[base]))
  z.append([*k,method,base,len(g),g[base].mean(),g[method].mean(),scale(g[method].mean(),g[base].mean()),*np.quantile(dist,[.025,.975]),sum(t[method]<t[base])])
s=pd.DataFrame(z,columns='mode task step method base n before after change lo hi wins'.split())
s.to_csv('fixed_replay_stats.csv',index=False)
print(s.query("mode=='later' and task in [2,3,60,100] and ((step==0 and base=='tangent') or (step>0 and base=='raw'))").round(3).to_string(index=False))
