"""Evaluate paired displacement forecasts at adjacent survey stations."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from natural_drift.paths import PATHS

def replay(data):
    data = data.sort_values(["well_id_std", "MD"]).reset_index(drop=True)
    base = data[["pred_XE", "pred_YN"]].to_numpy()
    truth = data[["truth_XE", "truth_YN"]].to_numpy()
    tangent = data[["tangent_XE", "tangent_YN"]].to_numpy()
    radius = np.linalg.norm(base, axis=1)
    heading = base / np.maximum(radius[:, None], 1e-12)
    along = tangent / np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-9)
    side = np.column_stack((-along[:, 1], along[:, 0]))
    error = truth - base
    local = np.column_stack(((error*along).sum(1), (error*side).sum(1),
                             np.linalg.norm(truth, axis=1) - radius))
    prior = np.zeros_like(local)
    depth = data.MD.to_numpy()
    finish = depth + data.horizon_m.to_numpy()
    for indices in data.groupby("well_id_std").indices.values():
        chain = []
        for i in indices:
            if chain and abs(finish[chain[-1]] - depth[i]) > 1e-6:
                chain = []
            recent = chain[-5:]
            if recent:
                prior[i] = local[recent].sum(axis=0) / (len(recent) + 3.)
            chain.append(i)
    vector = prior[:, 0, None]*along + prior[:, 1, None]*side
    radial = prior[:, 2, None]*heading
    return data, base, truth, tangent, heading, vector, radial


def fit_weight(base, truth, correction, grid):
    def errors(p):
        return np.array([np.abs(np.linalg.norm(p, axis=1)-np.linalg.norm(truth,axis=1)).mean(),
                         np.linalg.norm(p-truth, axis=1).mean()])
    baseline = errors(base)
    return min(grid, key=lambda w: (errors(base+w*correction)/baseline).sum())


def evaluate(archive, output_dir):
    whole = replay(archive.query("protocol=='whole_well'"))
    later = replay(archive.query("protocol=='later_wells'"))
    if whole[0].empty or later[0].empty or whole[0].fold.nunique()<2:
        raise ValueError("Supply whole-well folds and a later-well replay")
    early = ~whole[0].well_id_std.isin(later[0].well_id_std).to_numpy()
    all_results = []
    for protocol, batch in (("whole_well",whole),("later_wells",later)):
        data, base, truth, tangent, heading, vector, radial = batch
        estimates={"tangent":tangent,"direct_blend":data[["ps_direct_blend_XE","ps_direct_blend_YN"]].to_numpy(),
                   "local_radius":np.empty_like(base),"preserved_bearing":np.empty_like(base)}
        splits = [(early,np.ones(len(data),bool))] if protocol=="later_wells" else [
            (whole[0].fold.ne(f).to_numpy(),data.fold.eq(f).to_numpy()) for f in data.fold.unique()]
        for train,test in splits:
            w = fit_weight(whole[1][train],whole[2][train],whole[5][train],np.linspace(-1,1,41))
            estimates["preserved_bearing"][test] = heading[test]*np.linalg.norm(base[test]+w*vector[test],axis=1)[:,None]
            w = fit_weight(whole[1][train],whole[2][train],whole[6][train],np.linspace(-1,1.5,51))
            estimates["local_radius"][test] = base[test]+w*radial[test]
        for name,pred in estimates.items():
            table = data[["protocol","well_id_std","MD","strict_history","strict_future"]].copy()
            table["method"]=name
            table["distance_mae_cm"]=100*abs(np.linalg.norm(pred,axis=1)-np.linalg.norm(truth,axis=1))
            table["endpoint_mae_cm"]=100*np.linalg.norm(pred-truth,axis=1)
            all_results.append(table)
    results=pd.concat(all_results,ignore_index=True)
    output_dir.mkdir(parents=True,exist_ok=True)

    cohorts=pd.concat([results.assign(cohort="all"),results.query("strict_history and strict_future").assign(cohort="strict")])
    table=cohorts.groupby(["protocol","cohort","method"]).agg(
        n=("MD","size"),distance_mae_cm=("distance_mae_cm","mean"),endpoint_mae_cm=("endpoint_mae_cm","mean"))
    table.to_csv(output_dir/"summary.csv")
    intervals=[]
    for (protocol,cohort), rows in cohorts.groupby(["protocol","cohort"]):
        outcomes=["distance_mae_cm","endpoint_mae_cm"]
        keys=["well_id_std","MD"]
        reference=rows.query("method=='tangent'").set_index(keys)[outcomes]
        forecast=rows.query("method=='preserved_bearing'").set_index(keys)[outcomes]
        grouped=(reference-forecast).groupby(level=0)
        totals=grouped.sum().to_numpy()
        counts=grouped.size().to_numpy()
        draws=np.random.default_rng(20261203).integers(len(counts),size=(20000,len(counts)))
        limits=np.quantile(totals[draws].sum(axis=1)/counts[draws].sum(axis=1)[:,None],[.025,.975],axis=0)
        for index,outcome in enumerate(outcomes):
            intervals.append((protocol,cohort,outcome,int((totals[:,index]>0).sum()),*limits[:,index]))
    pd.DataFrame(intervals,columns=["protocol","cohort","outcome","wells_improved","gain_low_cm","gain_high_cm"]).to_csv(
        output_dir/"well_bootstrap.csv",index=False)
    print(table.to_string())



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PATHS["stations"])
    args = parser.parse_args()
    evaluate(pd.read_parquet(args.input), args.output_dir)
