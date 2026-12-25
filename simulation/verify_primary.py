"""Audit all primary rows and independent comparison-family recomputation."""
import csv
import json
import math
from pathlib import Path
from paths import RESULTS
import os
import numpy as np
from scipy import stats
from primary_comparison import CASES, POLICIES, SEEDS, METRICS, SLO, key, manifest
ROOT=Path(__file__).resolve().parent
OUT=RESULTS/"primary"

def read(name):
    with (OUT/name).open(newline="") as f:return list(csv.DictReader(f))

def main():
    assert json.loads((OUT/"manifest.json").read_text())==json.loads(json.dumps(manifest()))
    raw=read("raw.csv")
    db={key(r):r for r in raw}
    assert len(raw)==len(db)==180
    assert set(db)=={(c,m,s) for c in CASES for m in POLICIES for s in SEEDS}
    for r in raw:
        assert int(r["requests_offered"])==int(r["requests_rejected"])+int(r["requests_admitted"])
        assert int(r["requests_admitted"])==int(r["n_requests"])+int(r["stuck"])
        assert math.isclose(float(r["completed_fraction"]),int(r["n_requests"])/max(1,int(r["requests_offered"])))
        assert math.isclose(float(r["theta_slo_ms"]),1000*SLO)
        assert float(r["peak_reserved_gib"])<=64+1e-8
        assert float(r["shared_capacity_excess_bytes"])<=.02+1e-8
    tests=read("comparisons.csv")
    assert len(tests)==12
    assert set((r["scenario"],r["baseline"],r["metric"]) for r in tests)=={
        (c,m,k) for c in CASES for m in POLICIES[1:] for k in METRICS}
    ps=[]
    for r in tests:
        c,b,k=r["scenario"],r["baseline"],r["metric"]
        g=np.array([float(db[c,"GRASP",s][k])*METRICS[k] for s in SEEDS])
        base=np.array([float(db[c,b,s][k])*METRICS[k] for s in SEEDS])
        d=base-g
        complete=all(float(db[c,m,s]["completed_fraction"])==1 and
                 int(db[c,m,s]["sessions_rejected"])==0 for m in ("GRASP",b) for s in SEEDS)
        # Session-level rejections would invalidate any primary complete-latency
        # interpretation even if admitted requests completed.
        eligible=complete and np.isfinite(d).all()
        assert (r["test_eligible"]=="True")==eligible
        p=float(stats.ttest_rel(base,g).pvalue) if eligible and d.std(ddof=1)>0 else 1.
        assert math.isclose(float(r["p_raw"]),p,rel_tol=1e-9,abs_tol=1e-12)
        ps.append(p)
    order=sorted(range(len(ps)),key=lambda i:ps[i])
    prev=0
    for rank,i in enumerate(order):
        prev=max(prev,min(1.,(len(ps)-rank)*ps[i]))
        assert math.isclose(float(tests[i]["p_holm"]),prev,rel_tol=1e-9,abs_tol=1e-12)
    print("PASS: 180 unique rows; seed family, frozen manifest, request/session accounting, SLO, capacity, paired p and Holm verified.")
    for k in ("requests_offered","n_requests","stuck","requests_rejected","sessions_rejected"):
        print(k,sum(int(x[k]) for x in raw))
    print("max_reserved_GiB",max(float(x["peak_reserved_gib"]) for x in raw))
    print("max_capacity_excess_bytes",max(float(x["shared_capacity_excess_bytes"]) for x in raw))
if __name__=="__main__":main()
