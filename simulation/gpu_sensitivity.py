"""Sensitivity of the GRASP timing approximation, not hardware calibration."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from paths import RESULTS
import os
import csv
import json
import math
import time
import numpy as np
from grasp_core import make_params, MODEL_PRESETS
from experiment_utils import POLICIES, write
from experiment_utils import PREFILL
from forward_core import ForwardSim

ROOT=Path(__file__).resolve().parent
OUT=RESULTS/"gpu_sensitivity"
KEYS=("A_ITER","B_TOK","B_CTX","B_PF")
# Scale factors relative to the nominal 8B simulator, not fitted GPU coefficients.
PROFILES={
    "fast": (0.75,0.75,0.75,0.75),
    "nominal": (1.,1.,1.,1.),
    "uniform_slow": (1.25,1.25,1.25,1.25),
    "prefill_2.5x": (1.,1.,1.,2.5),
    "prefill_6.5x": (1.,1.,1.,6.5),
    "mixed_stress": (1.5,1.5,3.5,2.5),
}
SEEDS=(0,1,2)
WORKERS=int(os.environ.get("GRASP_WORKERS", "8"))
SLO=make_params({"MODEL":"8B"})["THETA_SLO"]
METRICS=("resp_ho","stall_ho","tpot_burst","slo_viol_burst","tpot_server_max",
         "slo_servers_above","slo_time_fraction_mean","n_requests","requests_offered",
         "requests_rejected","stuck","completed_fraction","total_backhaul_GB")

def params(profile,scheme):
    factors=PROFILES[profile]
    scaled={k:float(MODEL_PRESETS["8B"][k]*f) for k,f in zip(KEYS,factors)}
    return make_params(dict(MODEL="8B",MOBILITY_MODE="causal",
             TRAINS=((1,0.,20),(-1,0.,20)),BACKHAUL_GBPS=10.,
             PF_CHUNK=PREFILL[scheme],PI_MAX=PREFILL[scheme],THETA_SLO=SLO,**scaled))

def task(t):
    profile,scheme,seed=t
    P=params(profile,scheme)
    t0=time.perf_counter()
    sim=ForwardSim(scheme,seed,P,64,"light").run()
    m=sim.metrics()
    assert math.isclose(m["theta_slo_ms"],SLO*1000)
    assert m["n_requests"]+m["stuck"]==m["requests_admitted"]
    assert m["requests_offered"]==m["requests_admitted"]+m["requests_rejected"]
    return dict(profile=profile,scheme=scheme,seed=seed,cap=PREFILL[scheme],
                cache_gib=64,payload="light",**{k:P[k] for k in KEYS},
                background_iteration_ms=1000*(P["A_ITER"]+P["B_TOK"]*P["BG_PER_SERVER"]+
                 P["B_CTX"]*P["BG_PER_SERVER"]*P["BG_CTX"]/1000),**m,
                 wall_s=time.perf_counter()-t0)

def key(r):
    return r["profile"],r["scheme"],int(r["seed"])

def summarize(rows):
    results=[]
    for profile in PROFILES:
        for scheme in POLICIES:
            rr=[r for r in rows if r["profile"]==profile and r["scheme"]==scheme]
            if len(rr)!=len(SEEDS):
                continue
            d=dict(profile=profile,scheme=scheme,n=len(rr),
                   background_iteration_ms=float(rr[0]["background_iteration_ms"]))
            for metric in METRICS:
                v=np.array([float(r[metric]) for r in rr])
                d[metric]=float(np.mean(v)) if np.all(np.isfinite(v)) else float("nan")
            results.append(d)
    return results

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    tasks=[(p,m,s) for p in PROFILES for m in POLICIES for s in SEEDS]
    manifest=dict(profiles=PROFILES,coefficient_order=KEYS,
                 seeds=SEEDS,policies=POLICIES,prefill_caps=PREFILL,
                 fixed_theta_slo_ms=SLO*1000,cache_gib=64,passengers_per_train=20,
                 backhaul_gbps=10,payload="light",mobility="causal",
                 scope="3-seed descriptive sensitivity; not direct calibration. Unchanged draft time and acceptance. No retuning within sensitivity sweep.")
    path=OUT/"manifest.json"
    manifest_text=json.dumps(manifest,indent=2)
    if path.exists():
        assert path.read_text()==manifest_text, "Inconsistent resume configuration"
    else:
        path.write_text(manifest_text)
    raw=OUT/"raw.csv"; rows=[]
    if raw.exists():
        with raw.open(newline="") as f: rows=list(csv.DictReader(f))
    done={key(r) for r in rows}
    assert len(done)==len(rows) and done<=set(tasks)
    todo=[t for t in tasks if t not in done]
    print(f"Resume {len(rows)}/{len(tasks)}; fixed SLO {SLO*1000:.2f} ms",flush=True)
    # Dispatch queued runs to the worker pool; checkpoint every completed run.
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures={pool.submit(task,t):t for t in todo}
        for f in as_completed(futures):
            r=f.result()
            rows.append(r); write(raw,rows)
            print(f"[{len(rows)}/{len(tasks)}] {key(r)} wall {float(r['wall_s']):.1f}s",flush=True)
    assert len(rows)==len(tasks)
    summary=summarize(rows)
    assert len(summary)==len(PROFILES)*len(POLICIES)
    write(OUT/"summary.csv",summary)
    print("DONE",flush=True)

if __name__=="__main__":
    main()
