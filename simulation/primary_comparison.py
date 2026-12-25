"""Frozen confirmatory primary comparison: 30 new paired seeds per scenario."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from paths import RESULTS
import os
import csv
import hashlib
import json
import math
import time
import numpy as np
from scipy import stats
from grasp_core import make_params
from forward_core import ForwardSim
from experiment_utils import POLICIES, write
from experiment_utils import PREFILL
from experiment_utils import ci, holm
from experiment_utils import SCENARIOS, check_causality

ROOT=Path(__file__).resolve().parent
OUT=RESULTS/"primary"
SEEDS=tuple(range(200,230))
CASES=("nominal","combined")
WORKERS=int(os.environ.get("GRASP_WORKERS", "8"))
SLO=make_params({"MODEL":"8B"})["THETA_SLO"]
METRICS={"resp_ho":1.,"stall_ho":1.,"tpot_burst":1000.}
DESCRIPTIVE={"slo_viol_burst":100.,"tpot_server_max":1000.,"slo_servers_above":1.,
             "slo_time_fraction_mean":100.,"slo_excess_mean_s":1000.,
             "n_requests":1.,"requests_offered":1.,"requests_rejected":1.,"stuck":1.,
             "completed_fraction":100.,"peak_reserved_gib":1.,"total_backhaul_GB":1.}

def settings(case,scheme):
    return make_params(dict(SCENARIOS[case],MODEL="8B",TRAINS=((1,0.,20),(-1,0.,20)),
                     BACKHAUL_GBPS=10.,THETA_SLO=SLO,PF_CHUNK=PREFILL[scheme],PI_MAX=PREFILL[scheme]))

def task(t):
    case,scheme,seed=t
    P=settings(case,scheme)
    start=time.perf_counter()
    sim=ForwardSim(scheme,seed,P,64,"light").run()
    m=sim.metrics()
    assert math.isclose(m["theta_slo_ms"],SLO*1000)
    assert m["n_requests"]+m["stuck"]==m["requests_admitted"]
    assert m["requests_offered"]==m["requests_admitted"]+m["requests_rejected"]
    assert m["peak_reserved_gib"]<=64+1e-8
    return dict(scenario=case,scheme=scheme,seed=seed,cap=PREFILL[scheme],cache_gib=64,
                payload="light",**m,wall_s=time.perf_counter()-start)

def key(r):
    return r["scenario"],r["scheme"],int(r["seed"])

def tasks():
    return [(c,m,s) for s in SEEDS for c in CASES for m in POLICIES]

def manifest():
    return dict(scenarios={c:SCENARIOS[c] for c in CASES},policies=POLICIES,seeds=SEEDS,
                prefill_caps=PREFILL,model="8B",cache_gib=64,payload="light",
                pax_per_train=20,backhaul_gbps=10.,target_ms=SLO*1000,
                acceptance="IID nominal 0.8",primary_metrics=list(METRICS),
                family="12 paired tests: 2 scenarios x 2 matched baselines x 3 outcomes",
                scope="All seeds; conditional latency with outcome counts; no significance claim if incomplete/rejected requests or nonfinite latency for a comparison",
                source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
                    for f in ("grasp_core.py","memory_core.py","forward_core.py","primary_comparison.py","experiment_utils.py")})

def analyze(rows):
    db={key(r):r for r in rows}
    assert len(db)==len(rows)
    summary=[]; comparisons=[]
    for c in CASES:
        if not all((c,m,s) in db for m in POLICIES for s in SEEDS):
            continue
        def values(m,k,scale):
            return np.array([float(db[c,m,s][k])*scale for s in SEEDS])
        for m in POLICIES:
            for k,scale in {**METRICS,**DESCRIPTIVE}.items():
                v=values(m,k,scale)
                avg,lo,hi=ci(v) if np.isfinite(v).all() else (float("nan"),)*3
                summary.append(dict(scenario=c,scheme=m,metric=k,n=len(v),mean=avg,
                    ci95_low=lo,ci95_high=hi,sd=float(v.std(ddof=1)),
                    min=float(v.min()),max=float(v.max())))
        for b in POLICIES[1:]:
            complete=all(float(db[c,m,s]["completed_fraction"])==1. for m in ("GRASP",b) for s in SEEDS)
            for k,scale in METRICS.items():
                g=values("GRASP",k,scale); v=values(b,k,scale); d=v-g
                finite=np.isfinite(d).all()
                avg,lo,hi=ci(d) if finite else (float("nan"),)*3
                eligible=complete and finite
                sd=d.std(ddof=1) if finite else float("nan")
                # Degenerate differences are left conservatively untested.
                p=float(stats.ttest_rel(v,g).pvalue) if eligible and sd>0 else 1.
                nonzero=d[d!=0] if finite else []
                sign_p=float(stats.binomtest(int((nonzero>0).sum()),len(nonzero),.5).pvalue) if eligible and len(nonzero) else 1.
                comparisons.append(dict(scenario=c,baseline=b,metric=k,n=len(d),complete_both=complete,
                    test_eligible=eligible,grasp_mean=float(g.mean()),baseline_mean=float(v.mean()),
                    improvement_pct=float(100*avg/v.mean()) if finite and v.mean()!=0 else float("nan"),
                    difference=avg,ci95_low=lo,ci95_high=hi,p_raw=p,p_sign=sign_p,
                    seed_wins=int((d>0).sum()) if finite else 0))
    if summary: write(OUT/"summary.csv",summary)
    # No interim Holm: family must be complete before significance is interpreted.
    if len(comparisons)==12:
        for r,p,ps in zip(comparisons,holm([r["p_raw"] for r in comparisons]),
                           holm([r["p_sign"] for r in comparisons])):
            r.update(p_holm=float(p),p_sign_holm=float(ps),significant=bool(r["test_eligible"] and p<.05))
        write(OUT/"comparisons.csv",comparisons)
    elif comparisons:
        write(OUT/"partial_descriptive_comparisons.csv",comparisons)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    check_causality()
    meta=json.dumps(manifest(),indent=2,sort_keys=True)
    p=OUT/"manifest.json"
    if p.exists(): assert p.read_text()==meta,"Configuration/version mismatch."
    else: p.write_text(meta)
    path=OUT/"raw.csv"; rows=[]
    if path.exists():
        with path.open(newline="") as f: rows=list(csv.DictReader(f))
    done={key(r) for r in rows}
    all_tasks=tasks()
    assert len(done)==len(rows) and done<=set(all_tasks)
    todo=[t for t in all_tasks if t not in done]
    print(f"Start {len(rows)}/{len(all_tasks)}; fixed SLO {SLO*1000:.2f}ms; held-out seeds 200–229",flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures={pool.submit(task,t):t for t in todo}
        for f in as_completed(futures):
            r=f.result()
            rows.append(r);write(path,rows)
            if len(rows)%6==0 or len(rows)==len(all_tasks):
                print(f"[{len(rows)}/{len(all_tasks)}] {key(r)} wall {float(r['wall_s']):.1f}s",flush=True)
    assert len(rows)==len(all_tasks)
    analyze(rows)
    count=sum(int(r["stuck"]) for r in rows)
    print(f"DONE: {len(rows)} runs, unfinished requests={count}; no failed runs excluded.",flush=True)
if __name__=="__main__": main()
