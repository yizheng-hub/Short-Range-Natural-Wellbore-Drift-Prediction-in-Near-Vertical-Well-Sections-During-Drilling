import numpy as np,pandas as pd
a=pd.read_csv('fixed_replay_predictions.csv').query("step==0 and method in ['raw','tangent']")
d=pd.read_csv('geometry.csv')
d['start']=d.MD.round(6)
d['well']=d.well_id_std
a['start']=a.start.round(6)
a=a.merge(d[['well','start','chain','tangent_XE','tangent_YN']],on=['well','start'],validate='many_to_one')
assert len(a)==(633+274)*12
keys=['mode','task','well','chain','method']
rows=[]
for key,q in a.groupby(keys):
 q=q.sort_values('start')
 depth=q.start.values
 release=depth+q.left.values
 # A fixed-distance reference becomes observable at the first survey beyond it
 u=q[['tangent_XE','tangent_YN']].values
 u/=np.linalg.norm(u,axis=1)[:,None]
 v=np.c_[-u[:,1],u[:,0]]
 e=q[['obsE','obsN']].values-q[['E','N']].values
 xy=np.c_[(u*e).sum(1),(v*e).sum(1)]
 assert np.allclose(np.linalg.norm(xy,axis=1),q.endpoint)
 scores=[]
 for i in range(len(q)):
  prev=np.flatnonzero(release<=depth[i]+2e-6)
  assert np.all(prev<i)
  # unit-area shapes fit solely on completed intervals
  aspect=1.
  if len(prev)>=3:
   s=np.median(abs(xy[prev[-10:]]),axis=0)+1
   aspect=np.clip((s[0]/s[1])**(len(prev)/(len(prev)+8)),.5,2)
  axes=np.array([[1.,1.],[np.sqrt(aspect),1/np.sqrt(aspect)]])
  score=np.linalg.norm(xy[i]/axes,axis=1)
  scores.append(score)
  for level in [.90,.95]:
   k=int(np.ceil((len(prev)+1)*level-1e-10))
   if k>len(prev):continue
   radius=np.sort(np.array(scores)[prev],axis=0)[k-1]
   for j,name in enumerate(['circle','ellipse']):
    rows.append([*key,depth[i],len(prev),level,name,score[j],radius[j],*list(axes[j]*radius[j]),score[j]<=radius[j],np.pi*(radius[j]/1000)**2])
r=pd.DataFrame(rows,columns=keys+['MD','history','level','shape','score','radius','along_mm','cross_mm','hit','area_m2'])
r.to_csv('region_replay.csv',index=False)
def summarize(g):
 k=int(np.ceil(g.name[2]*len(g)))
 ratio=np.sort(g.score/g.radius)[k-1]
 return pd.Series(dict(n=len(g),wells=g.well.nunique(),coverage=g.hit.mean(),area=g.area_m2.mean(),matched_area=g.area_m2.mean()*ratio**2))
s=r.groupby(['mode','task','level','method','shape']).apply(summarize,include_groups=False)
s.to_csv('region_summary.csv')
print(s.reset_index().query("mode=='later' and task in [1,3,100]").round(4).to_string(index=False))
