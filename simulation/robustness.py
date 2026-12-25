"""Last targeted descriptive simulations for R3-3, R3-6, R3-10 and 70B."""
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
from grasp_core import make_params
from forward_core import ForwardSim
from experiment_utils import POLICIES, write
from experiment_utils import PREFILL
from experiment_utils import window_metrics,test_window
from experiment_utils import ci

ROOT=Path(__file__).resolve().parent
OUT=RESULTS/"robustness"
TRACE=json.loads((ROOT/"acceptance_profiles.json").read_text())
TRACE_SEEDS=tuple(range(300,305))
OTHER_SEEDS=tuple(range(300,310))
WORKERS=int(os.environ.get("GRASP_WORKERS", "8"))
CASES=("accept_iid","accept_trace","crowded_64","crowded_unbounded","70B_nominal")
METRICS={"resp_ho":1.,"stall_ho":1.,"tpot_burst":1000.,"slo_viol_burst":100.,
         "arrival_means_above_fraction":100.,"arrival_slow_time_fraction":100.,
         "mean_positive_excess_when_slow_s":1000.,"max_longest_slow_streak_s":1.,
         "tpot_server_max":1000.,"slo_servers_above":1.,"slo_time_fraction_mean":100.,
         "sessions_offered":1.,"sessions_rejected":1.,"requests_offered":1.,
         "requests_rejected":1.,"stuck":1.,"n_requests":1.,"completed_fraction":100.,
         "peak_reserved_gib":1.,"peak_concurrent_migrations":1.,"migration_memory_denials":1.,
         "acceptance_observed":1.,"acceptance_first":1.,"total_backhaul_GB":1.}

def settings(case,scheme):
    p=dict(MOBILITY_MODE="causal",MODEL="8B",TRAINS=((1,0.,20),(-1,0.,20)),
           PF_CHUNK=PREFILL[scheme],PI_MAX=PREFILL[scheme],BACKHAUL_GBPS=10.)
    cache=64
    if case.startswith("accept_"):
        p.update(GAMMA_MAX=8,ALPHA=285/336,ONLINE_ALPHA=True)
        if case=="accept_trace":
            p.update(ACCEPTANCE_MODE="trace",ACCEPTANCE_TRACE=TRACE)
    elif case.startswith("crowded_"):
        p["TRAINS"]=((1,0.,80),(-1,0.,80))
        if case=="crowded_unbounded": cache=None
    elif case=="70B_nominal":
        p["MODEL"]="70B"
        cache=160  # equal logical token capacity to 64 GiB 8B, not real GPU
    else: raise ValueError(case)
    return make_params(p),cache

def task(t):
    case,scheme,seed=t
    P,cache=settings(case,scheme)
    start=time.perf_counter()
    sim=ForwardSim(scheme,seed,P,cache,"light").run()
    m=sim.metrics()
    assert m["n_requests"]+m["stuck"]==m["requests_admitted"]
    assert m["requests_offered"]==m["requests_admitted"]+m["requests_rejected"]
    if cache is not None:assert m["peak_reserved_gib"]<=cache+1e-8
    threshold=P["THETA_SLO"]
    windows=[]
    for i,(server,a) in enumerate(sim.train_arrivals):
        left=a-P["HO_JITTER"];right=a+P["BURST_WIN"]
        # Same exact windows as core metrics; their exposure may overlap.
        row=window_metrics(sim.srv[server]["log"],left,right,threshold)
        if row["n_iterations"]:
            windows.append(dict(scenario=case,scheme=scheme,seed=seed,arrival=i,server=server,
                                arrival_time_s=a,window_start_s=left,window_end_s=right,
                                threshold_s=threshold,mean_above_target=int(row["mean_tpot_s"]>threshold),**row))
    its=sum(r["n_iterations"] for r in windows);slow=sum(r["n_slow_iterations"] for r in windows)
    exposure=sum(r["observed_time_s"] for r in windows)
    over=sum(r["slow_time_s"] for r in windows)
    excess=sum(r["sum_positive_excess_s"] for r in windows)
    assert np.isclose(m["tpot_burst"],np.mean([r["mean_tpot_s"] for r in windows]))
    assert np.isclose(m["slo_viol_burst"],slow/its)
    assert over<=exposure+1e-7
    report=dict(scenario=case,scheme=scheme,seed=seed,cache_gib="unbounded" if cache is None else cache,
                model=P["MODEL"],cap=PREFILL[scheme],payload="light",**m,
                n_arrivals=len(windows),arrival_means_above=sum(r["mean_above_target"] for r in windows),
                arrival_means_above_fraction=np.mean([r["mean_above_target"] for r in windows]),
                arrival_slow_time_fraction=over/exposure,mean_positive_excess_when_slow_s=excess/slow if slow else 0.,
                max_longest_slow_streak_s=max(r["longest_slow_streak_s"] for r in windows),
                worst_arrival_iteration_s=max(r["worst_tpot_s"] for r in windows),
                wall_s=time.perf_counter()-start)
    servers=[dict(scenario=case,scheme=scheme,seed=seed,threshold_s=threshold,**r) for r in sim.server_metrics()]
    return report,windows,servers

def key(r):return r["scenario"],r["scheme"],int(r["seed"])
def tasks():
    return [(c,m,s) for s in OTHER_SEEDS for c in CASES
            if (not c.startswith("accept_") or s in TRACE_SEEDS)
            for m in (("GRASP",) if c=="crowded_unbounded" else POLICIES)]

def summarize(raw):
    out=[]
    for c in CASES:
        for m in (("GRASP",) if c=="crowded_unbounded" else POLICIES):
            rr=[r for r in raw if r["scenario"]==c and r["scheme"]==m]
            expect=len(TRACE_SEEDS) if c.startswith("accept_") else len(OTHER_SEEDS)
            assert len(rr)==expect
            for k,scale in METRICS.items():
                v=np.array([float(r[k])*scale for r in rr])
                avg,lo,hi=ci(v) if np.isfinite(v).all() else (float("nan"),)*3
                out.append(dict(scenario=c,scheme=m,metric=k,n=len(v),mean=avg,
                           ci95_low=lo,ci95_high=hi,min=float(v.min()),max=float(v.max())))
    return out

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    test_window()
    all_tasks=tasks()
    manifest=dict(cases=CASES,trace_seeds=TRACE_SEEDS,other_seeds=OTHER_SEEDS,
        policies=POLICIES,prefill_caps=PREFILL,acceptance_trace_alpha=285/336,
        trace_gamma_max=8,online_alpha=True,primary_8B_slo_ms=49.98,
        nominal_70B_slo_ms=107.95,crowded_pax_per_train=80,
        nominal_pax_per_train=20,cache_8B_gib=64,cache_70B_gib=160,
        payload="light",backhaul_gbps=10,scope="Descriptive supplement. No p tests/no new primary claims.",
        sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
                ("grasp_core.py","memory_core.py","forward_core.py","acceptance_profiles.json","robustness.py","experiment_utils.py")})
    p=OUT/"manifest.json";text=json.dumps(manifest,indent=2,sort_keys=True)
    if p.exists(): assert p.read_text()==text
    else:p.write_text(text)
    # Each completed task is checkpointed atomically with all detailed windows.
    ck=OUT/"checkpoints";ck.mkdir(exist_ok=True)
    def name(t):return ck/("%s__%s__%d.json"%t)
    saved={t:json.loads(name(t).read_text()) for t in all_tasks if name(t).exists()}
    todo=[t for t in all_tasks if t not in saved]
    print(f"Start {len(saved)}/{len(all_tasks)}",flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures={pool.submit(task,t):t for t in todo}
        for f in as_completed(futures):
            t=futures[f]; row,w,s=f.result()
            target=name(t);tmp=target.with_suffix(".tmp")
            tmp.write_text(json.dumps((row,w,s),default=lambda x:x.item() if isinstance(x,np.generic) else x))
            tmp.replace(target)
            saved[t]=(row,w,s)
            # Rolling raw rows for convenient inspection.
            write(OUT/"raw.csv",[saved[t][0] for t in all_tasks if t in saved])
            print(f"[{len(saved)}/{len(all_tasks)}] {t} wall {float(row['wall_s']):.1f}s",flush=True)
    assert set(saved)==set(all_tasks)
    raw=[saved[t][0] for t in all_tasks]
    windows=[w for t in all_tasks for w in saved[t][1]]
    servers=[s for t in all_tasks for s in saved[t][2]]
    write(OUT/"raw.csv",raw);write(OUT/"arrival_windows.csv",windows)
    write(OUT/"server_metrics.csv",servers);write(OUT/"summary.csv",summarize(raw))
    print("DONE:",len(raw),"runs",len(windows),"arrival windows",len(servers),"server records",flush=True)

if __name__=="__main__":main()
