"""Fold-local model kernels for authorised, standardised survey histories."""
import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor


def inputs(history, reports, frame="last"):
    """Build mirrored predictors from five completed intervals, newest first."""
    h, u, v, usable = (x.copy() for x in history)
    q = h
    hist=h[:,5:].reshape(len(q),5,5)
    if frame=="recent":
        # A second, less volatile coordinate frame, derived from the last three completed deviations.
        vec=np.nan_to_num(hist[:,:3,:2]).copy()
        vec/=np.maximum(1,np.linalg.norm(vec,axis=2)/.20)[:,:,None]
        direction=(vec*np.array([.5,.3,.2])[None,:,None]).sum(1)
        length=np.linalg.norm(direction,axis=1)
        cs=direction/np.maximum(1e-12,length)[:,None]
        cs[length<.01]=[1,0]
        c,s=cs.T
        for k in (0,2):
            p,t=hist[:,:,k].copy(),hist[:,:,k+1].copy()
            hist[:,:,k]=p*c[:,None]+t*s[:,None]
            hist[:,:,k+1]=t*c[:,None]-p*s[:,None]
        u,v=u*c[:,None]+v*s[:,None],v*c[:,None]-u*s[:,None]
        h[:,2:4]=u
    scale=np.linalg.norm(hist[:,:,:2],axis=2)
    # Favor the latest completed hole section; bound the unit of the response to avoid dividing by negligible curvature.
    w=np.isfinite(scale)*np.array([1,.7,.5,.3,.15])
    level=(np.nan_to_num(scale)*w).sum(1)/np.maximum(w.sum(1),.01)
    level=level.clip(.02,.60)
    # Reflecting the local geometry changes the signed sideways quantities while retaining inclination and scalar operating fields.
    signed=hist[:,:,:4]/level[:,None,None]
    closure=signed[:,:,:2]-.5*signed[:,:,2:]
    phase=h[:,1]/np.maximum(10,np.nan_to_num(hist[:,0,4],nan=30))
    even=np.column_stack([h[:,0],h[:,1],phase,level,h[:,2],hist[:,:,4],signed[:,:,[0,2]].reshape(len(q),-1),
                          closure[:,:,0],np.abs(signed[:,:,[1,3]]).reshape(len(q),-1),reports])
    odd=np.column_stack([h[:,3],signed[:,:,[1,3]].reshape(len(q),-1),closure[:,:,1]])
    return np.c_[even,odd],np.c_[even,-odd],level,u,v,usable


def predict(x,mirror,level,y,train,test,weight):
    """Model typical size and signed direction independently, with a direct signed control."""
    plus=np.concatenate([x[train],mirror[train]])
    probe=np.concatenate([x[test],mirror[test]])
    wt=np.tile(weight,2)
    def fit(z,odd,loss):
        target=np.r_[z[train],(-1 if odd else 1)*z[train]]
        model=LGBMRegressor(objective=loss,n_estimators=140,num_leaves=9,min_child_samples=70,
                            reg_lambda=4,learning_rate=.035,n_jobs=3,verbosity=-1,
                            deterministic=True,force_col_wise=True,random_state=57)
        a,b=np.split(model.fit(plus,target,sample_weight=wt).predict(probe),2)
        return (a+(-1 if odd else 1)*b)/2
    direct=[]; separated=[]; typical=[];signs=[]
    for axis in range(2):
        z=y[:,axis]/level
        size=level[test]*np.expm1(fit(np.log1p(abs(z)),False,"regression_l1")).clip(0)
        # A signed response near zero corresponds to low directional agreement among similar training starts.
        signed=fit(z/np.hypot(.12,z),axis==1,"regression").clip(-1,1)
        raw=level[test]*fit(z.clip(-12,12),axis==1,"regression_l1")
        direct.append(raw);separated.append(size*signed);typical.append(size);signs.append(signed)
    return tuple(np.column_stack(a) for a in (direct,separated,typical,signs))


def fit_forecast(x, yp, weights, train, query):
    cfg=dict(n_estimators=110, num_leaves=9, min_child_samples=45, learning_rate=.035, reg_lambda=4,
             verbosity=-1,n_jobs=3,deterministic=True,force_col_wise=True,random_state=41)
    sign=yp[:,0]>0
    clf=LGBMClassifier(**cfg)
    clf.fit(x[train],sign[train],sample_weight=weights[train])
    p=clf.predict_proba(x[query])[:,1]
    prediction=np.zeros((len(query),2))
    for positive,prob in ((True,p),(False,1-p)):
        ids=train[sign[train]==positive]
        for axis in (0,1):
            model=LGBMRegressor(objective="regression_l1",**cfg)
            model.fit(x[ids],yp[ids,axis],sample_weight=weights[ids])
            prediction[:,axis]+=prob*model.predict(x[query])
    return p,prediction


def calibrate(rows, lag):
    u=rows[["reference_along","reference_cross"]].to_numpy()
    base=rows[["combined_along","combined_cross"]].to_numpy()
    scale=rows.scale.to_numpy()
    old=(base*u).sum(1)/scale
    alt=rows.pred_proj.to_numpy()/scale
    actual=rows.actual_proj.to_numpy()/scale
    p=rows.p_same.fillna(.5).to_numpy()
    gap=rows.gap.to_numpy().clip(12,65)
    phase=rows.age.to_numpy()/gap
    # In uncertain cases the issued forecast keeps its perpendicular component and its full length.
    conf=np.minimum(1,2*np.abs(p-.5))
    prior=old+.5*conf*(alt-old)
    depth=rows.MD.to_numpy()
    ready=rows.release.to_numpy()
    usable=rows.has_previous.to_numpy()
    result=prior.copy()
    limit=np.full(len(rows),-np.inf)
    seen=np.zeros(len(rows),int)
    for _,ii in rows.groupby(["well_id_std","source"],sort=False).indices.items():
        native=rows.cohort.iloc[ii].eq("station_pair").to_numpy()
        # Fold-local history. Use at most one grid window per 30 m, released only after both supporting right-hand surveys.
        grid=rows.cohort.iloc[ii].eq("fixed_30m").to_numpy()&(depth[ii]%30==0)
        ids=ii[usable[ii]&np.isfinite(ready[ii])&(native|grid)]
        if not len(ids):continue
        bank=rows.iloc[ids]
        native=bank.cohort.eq("station_pair").to_numpy()
        grid_shadow=bank.MD.isin(bank.MD[native]).to_numpy()&~native
        ids=ids[~grid_shadow]; native=native[~grid_shadow]
        errors=actual[ids]-prior[ids]
        for jj in np.array_split(ii,max(1,len(ii)//96)):
            since=depth[jj,None]-ready[ids]
            available=(since>=lag)&(since<=1200)
            seen[jj]=available.sum(1)
            limit[jj]=np.max(np.where(available,ready[ids],-np.inf),axis=1)
            w=np.where(available,np.exp(-np.maximum(0,since)/250),0)
            w*=np.exp(-abs(phase[jj,None]-phase[ids])/.65)
            w*=.1+.9*np.exp(-.5*((p[jj,None]-p[ids])/.14)**2)
            w*=np.where(native,1,.45)
            # Fit local offset and signed scale by regularized, robust historical error.
            driver=(alt/np.maximum(.03,abs(alt))).clip(-1,1)
            w/=np.hypot(1,errors/.06)
            value=w@errors
            slope=w@(errors*driver[ids])
            sw=w.sum(1)+5; cross=w@driver[ids]; sxx=w@(driver[ids]**2)+5
            det=sw*sxx-cross**2
            bias=(sxx*value-cross*slope)/det
            coef=(sw*slope-cross*value)/det
            result[jj]+=(bias+coef*driver[jj]).clip(-.12,.12)
    assert np.all(limit<=depth-lag+1e-8)
    return prior,result,seen,limit



def calibrated_vector(rows):
    """Apply depth-gated updates to both axes within one evaluation fold."""
    u = rows[["reference_along", "reference_cross"]].to_numpy()
    side = np.c_[-u[:, 1], u[:, 0]]
    base = rows[["combined_along", "combined_cross"]].to_numpy()
    cross = rows.copy()
    cross[["reference_along", "reference_cross"]] = side
    for field, prefix in (("pred_proj", "pred"), ("actual_proj", "truth")):
        vector = rows[[prefix+"_along", prefix+"_cross"]].to_numpy()
        cross[field] = (vector * side).sum(1)
    along = calibrate(rows, 10)[1]
    across = calibrate(cross, 10)[1]
    result = (along[:, None]*u + across[:, None]*side)*rows.scale.to_numpy()[:, None]
    return np.where(rows.has_previous.to_numpy()[:, None], result, base)


def two_frame_forecast(history, reports, truth, train, test, weights, base, scale):
    """Combine calibrated query displacements with predictions in two frames.

    truth: departures per 30 m in the input axes. base: calibrated departures
    at the query interval lengths. scale: query lengths divided by 30 m.
    weights: training weights in train order, normalised to mean one.
    """
    def estimate(frame):
        x, mirror, level, u, v, usable = inputs(history, reports, frame)
        y = np.c_[(truth*u).sum(1), (truth*v).sum(1)]
        _, separated, typical, score = predict(x,mirror,level,y,train,test,weights)
        return separated, typical, score, u[test], v[test], usable[test]

    local, size, scores, u, v, use = estimate("last")
    recent, _, _, ru, rv, _ = estimate("recent")
    projected = recent[:, :1]*ru + recent[:, 1:]*rv
    side = ((projected*v).sum(1) + local[:, 1])/2
    b = ((base*v).sum(1) + side*scale)/2
    s = scores[:, 1]
    target = np.sign(s)*size[:, 1]*scale
    corrected = np.where(b*s >= 0, b + .5*abs(s)*(target-b), b*(1-abs(s)))
    return np.where(use[:, None], base + (corrected-(base*v).sum(1))[:, None]*v, base)
