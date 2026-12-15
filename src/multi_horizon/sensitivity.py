"""Paired sensitivity checks on the same held-out predictions as Table 1."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

root = Path(sys.argv[1])
folder = root/'result/multi_horizon'
work = root/'data/sensitivity'
d = pd.read_csv(folder/'geometry.csv',float_precision='round_trip')
pairs = pd.read_parquet(folder/'pairs.parquet')
issued = pd.read_csv(folder/'fixed_replay_predictions.csv').query("step==0 and method=='raw'")
inventory = pd.read_csv(work/'groups.csv')
keys = ['protocol','well_id_std','MD']
def stage(name):
    return pd.read_parquet(work/(name+'.parquet'),filters=[('cohort','=','station_pair')])
amp = stage('cross_amplitude/predictions')
dire = stage('direction_replay/direction_predictions')
def joined(frame,method):
    return pairs[keys].merge(frame[frame.method==method],on=keys,validate='1:1',how='left')
raw = joined(dire,'survey_report')
base = joined(amp,'previous')
single = joined(amp,'replace_side')
dual = joined(amp,'two_frames')
proj = joined(stage('direction_replay/projection_predictions'),'both_components_lag10')
u = raw[['reference_along','reference_cross']].values
v = np.c_[-u[:,1],u[:,0]]
def dot(x,y):
    return (x*y).sum(1)
def local(x):
    return np.c_[dot(x,u),dot(x,v)]
P = local(proj[['combined_along','combined_cross']].values)
R = local(raw[['pred_along','pred_cross']].values)
prior = P + abs(raw.p_same.fillna(.5).values[:,None]-.5)*(R-P)
mask=base.has_previous.values
prior[~mask]=P[~mask]
def vec(a):
    return a[['p_parallel','p_side']].values
def adjust(z):
    x=z.copy()
    b=x[:,1]
    s=dual.score_side.values
    target=np.sign(s)*dual.typical_side.values
    x[:,1]=np.where(b*s>=0,b+.5*abs(s)*(target-b),b*(1-abs(s)))
    x[~mask]=vec(base)[~mask]
    return x
variants={'full':adjust(vec(dual)), 'single_frame':adjust(vec(single)),
          'no_sign_adjustment':vec(dual),'no_local_fit':adjust(vec(dual)+(prior-vec(base))*[1,.5])}
t=pairs[['tangent_XE','tangent_YN']].values
unit=t/np.linalg.norm(t,axis=1)[:,None]
def rotate(x):
    z=x[:,:1]*u+x[:,1:]*v
    return unit*z[:,:1]+np.c_[unit[:,1],-unit[:,0]]*z[:,1:]
np.testing.assert_allclose(t+rotate(variants['full']),pairs[['pred_XE','pred_YN']],atol=1e-8)
def g(h,L):
    return np.where(h<=L,h*h/L,2*h-L)
rows=[]
contrasts=[]
counts=[]
for mode,protocol in [('whole','whole_well'),('later','later_wells')]:
    wells=pairs.loc[pairs.protocol==protocol,'well_id_std'].unique()
    blocks=inventory[inventory.well_id_std.isin(wells)].groupby('block').well_id_std.nunique()
    counts.append([mode,len(wells),len(blocks),blocks.sum()])
    levels=pd.Index(sorted(wells))
    ix=np.random.default_rng(42).integers(len(levels),size=(20000,len(levels)))
    draws={}
    for task,q in issued[issued['mode']==mode].groupby('task'):
        loc=pairs.assign(MD=pairs.MD.round(6)).reset_index(drop=True).reset_index().query("protocol==@protocol").set_index(['well_id_std','MD']).loc[list(zip(q.well,q.start.round(6)))]['index'].values
        h=q.left.values
        obs=q[['obsE','obsN']].values
        norm=lambda x:np.linalg.norm(x,axis=1)
        tangent=1000*t[loc]*h[:,None]/pairs.horizon_m.values[loc,None]
        labels=levels.get_indexer(q.well)
        def sums(x):
            return np.bincount(labels,weights=x)[ix].sum(1)
        te=norm(tangent-obs)
        denom=sums(te)
        def record(name,x):
            e=norm(x-obs)
            gain=100*(1-sums(e)/denom)
            rows.append([mode,task,name,len(q),np.median(norm(obs)),e.mean(),abs(norm(x)-norm(obs)).mean(),np.quantile(e,.9),*(100*(e<=c).mean() for c in (100,250,500)),100*(1-e.mean()/te.mean())])
            return gain
        record('tangent',tangent)
        for name,z in variants.items():
            delta=1000*rotate(z)[loc]/pairs.horizon_m.values[loc,None]
            pred=tangent+delta*g(h,30)[:,None]
            if name=='full':np.testing.assert_allclose(pred,q[['E','N']],atol=1e-6)
            draws[task,name]=record(name,pred)
        for L in [15,20,25,30,40,50,60]:
            delta=1000*rotate(variants['full'])[loc]/pairs.horizon_m.values[loc,None]
            record('L'+str(L),tangent+delta*(30*g(h,L)/g(30,L))[:,None])
    for a in draws:
        if a[1]!='full':continue
        for b in draws:
            if (b[0]==a[0] and b[1]!='full') or (b[1]=='full' and (a[0],b[0]) in [(3,1),(100,30),(100,60)]):
                contrasts.append([mode,*a,*b,*np.percentile(draws[a]-draws[b],[2.5,97.5])])
pd.DataFrame(rows,columns='mode task variant n median_drift_mm endpoint_mm distance_mm p90_mm within100_pct within250_pct within500_pct gain_pct'.split()).to_csv(folder/'sensitivity.csv',index=False)
pd.DataFrame(contrasts,columns='mode task method reference_task reference_method lower_pp upper_pp'.split()).to_csv(folder/'gain_contrasts.csv',index=False)
assert all(a[1]==a[3] for a in counts)

# Isolate the two-frame learner from upstream, fold-specific predictions.
from learning import inputs,predict
q=pd.read_parquet(work/'late_well_diagnosis/origins.parquet')
fields=['well_id_std','MD','cohort']
labels=pd.read_parquet(work/'direction_replay/projection_predictions.parquet',
    filters=[('method','=','both_components_lag10'),('protocol','=','whole_well')],
    columns=fields+['truth_along','truth_cross','scale'])
lab=q[fields].merge(labels,on=fields,validate='1:1')
truth=lab[['truth_along','truth_cross']].values/lab.scale.values[:,None]
mapping=inventory[['well_id_std','block']].dropna().drop_duplicates()
block=q.well_id_std.map(mapping.set_index('well_id_std').block)
assert block.notna().all() and block.nunique()==2
with np.load(work/'history.npz',allow_pickle=False) as arrays:
    history=tuple(arrays[k] for k in ('h','u','v','usable'))
    reports=arrays['reports']
frames=[inputs(history,reports,f) for f in ['last','recent']]
eligible=q.cohort.eq('station_pair')|(q.cohort.eq('fixed_30m')&q.MD.mod(5).eq(0))
groups=q.well_id_std+'|'+q.cohort
transfer=[]
for j,k in enumerate(sorted(block.unique())):
    train=np.flatnonzero(block.ne(k)&eligible&frames[0][-1])
    test=np.flatnonzero(block.eq(k)&q.cohort.eq('station_pair'))
    weights=groups.iloc[train].map(1/groups.iloc[train].value_counts()).values
    estim=[]
    for x,m,l,u0,v0,_ in frames:
        target=np.c_[dot(truth,u0),dot(truth,v0)]
        _,z,_,_=predict(x,m,l,target,train,test,weights/weights.mean())
        estim.append(z[:,:1]*u0[test]+z[:,1:]*v0[test])
    z=np.mean(estim,axis=0)
    z[~frames[0][-1][test]]=0
    az=q.azimuth_rad.values[test]
    axis=np.c_[np.sin(az),np.cos(az)]
    corr=z[:,:1]*axis+z[:,1:]*np.c_[axis[:,1],-axis[:,0]]
    ix=pd.MultiIndex.from_frame(q.iloc[test][['well_id_std','MD']].round(6))
    for task,r in issued[issued['mode'].eq('whole')&issued.well.isin(q.well_id_std.iloc[test])].groupby('task'):
        pos=ix.get_indexer(list(zip(r.well,r.start.round(6))))
        assert (pos>=0).all()
        h=r.left.values
        T=axis[pos]*np.sin(np.radians(frames[0][0][test[pos],0]))[:,None]*h[:,None]*1000
        Y=r[['obsE','obsN']].values
        F=T+corr[pos]*g(h,30)[:,None]*1000/30
        a,b=norm(T-Y),norm(F-Y)
        transfer.append([j+1,q.well_id_std.iloc[train].nunique(),r.well.nunique(),task,len(r),a.mean(),b.mean(),100*(1-b.sum()/a.sum()),int((pd.Series(a-b).groupby(r.well.to_numpy()).mean()>0).sum())])
tr=pd.DataFrame(transfer,columns='held_block train_wells test_wells task n tangent_mm learner_mm gain_pct improved_wells'.split())
assert tr.n.sum()==633*6
for h,a in tr.groupby('task'):
    np.testing.assert_allclose(np.average(a.tangent_mm,weights=a.n),next(x[5] for x in rows if x[:3]==['whole',h,'tangent']),atol=1e-4)
tr.to_csv(folder/'block_transfer.csv',index=False)
print(tr[tr.task==100])

# Hold predictions fixed and round each observed coordinate before interpolation.
points=np.load(work/'coordinates.npy',allow_pickle=False)
np.testing.assert_allclose(points[:,1]-points[:,0],d[['truth_XE','truth_YN']],atol=1e-6)
idx=pd.MultiIndex.from_frame(d[['well_id_std','MD']].round(6))
checks=[]
for (mode,h),r in issued[issued.task.isin([30,60,100])].groupby(['mode','task']):
    pos=idx.get_indexer(list(zip(r.well,r.start.round(6))))
    assert (pos>=0).all()
    a=pos[:,None]+np.arange(4)
    H=d.horizon_m.values[a]
    weights=np.clip((h-H.cumsum(1)+H)/H,0,1)
    for digits in [None,3,2,1]:
        xy=points if digits is None else points.round(digits)
        Y=((xy[:,1]-xy[:,0])[a]*weights[:,:,None]).sum(1)*1000
        if digits is None:np.testing.assert_allclose(Y,r[['obsE','obsN']],atol=1e-5)
        T=d[['tangent_XE','tangent_YN']].values[pos]*1000*h/H[:,:1]
        F=r[['E','N']].values
        checks.append([mode,h,0 if digits is None else 1000*10**(-digits),norm(T-Y).mean(),norm(F-Y).mean(),100*(1-norm(F-Y).sum()/norm(T-Y).sum())])
pd.DataFrame(checks,columns='mode task grid_mm tangent_mm model_mm gain_pct'.split()).to_csv(folder/'coordinate_rounding.csv',index=False)
