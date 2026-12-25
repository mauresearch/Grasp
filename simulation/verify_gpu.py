"""Audit and describe the completed GPU sensitivity sweep."""
from pathlib import Path
from paths import RESULTS
import os
import csv
import math
import statistics as st
from gpu_sensitivity import PROFILES, SEEDS, POLICIES, key, SLO
from experiment_utils import write
ROOT=Path(__file__).resolve().parent
OUT=RESULTS/"gpu_sensitivity"
def main():
    with (OUT/"raw.csv").open(newline="") as f: rows=list(csv.DictReader(f))
    db={key(r):r for r in rows}
    assert len(db)==len(rows)==len(PROFILES)*len(POLICIES)*len(SEEDS)
    assert set(db)=={(p,m,s) for p in PROFILES for m in POLICIES for s in SEEDS}
    for r in rows:
        assert math.isclose(float(r["theta_slo_ms"]),1000*SLO)
        assert int(r["requests_offered"])==int(r["requests_rejected"])+int(r["requests_admitted"])
        assert int(r["requests_admitted"])==int(r["n_requests"])+int(r["stuck"])
        assert math.isclose(float(r["completed_fraction"]),int(r["n_requests"])/max(1,int(r["requests_offered"])))
        assert float(r["peak_reserved_gib"])<=64+1e-8
        assert float(r["shared_capacity_excess_bytes"])<=.02+1e-8
    comparisons=[]
    for p in PROFILES:
        for b in POLICIES[1:]:
            g=[db[p,"GRASP",s] for s in SEEDS]
            base=[db[p,b,s] for s in SEEDS]
            all_complete=all(float(r["completed_fraction"])==1 for r in g+base)
            d=dict(profile=p,baseline=b,n=len(SEEDS),all_requests_completed_both=all_complete)
            for k in ("resp_ho","stall_ho","tpot_burst"):
                x=[float(r[k]) for r in g]; y=[float(r[k]) for r in base]
                den=st.mean(y)
                d[k+"_grasp"]=st.mean(x);d[k+"_baseline"]=den
                d[k+"_improvement_pct"]=100*(den-st.mean(x))/den if den else float("nan")
                d[k+"_seed_wins_conditional"]=sum(a<c for a,c in zip(x,y))
            d["completion_grasp"]=st.mean(float(r["completed_fraction"]) for r in g)
            d["completion_baseline"]=st.mean(float(r["completed_fraction"]) for r in base)
            comparisons.append(d)
    write(OUT/"comparisons.csv",comparisons)
    print("PASS: run keys, SLO, request conservation, completion fraction, memory and capacity checks.")
if __name__=="__main__": main()
