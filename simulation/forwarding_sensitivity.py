"""Forwarding pilot with matched baselines and shared residual capacity."""
import csv
from pathlib import Path
from paths import RESULTS
import os
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from grasp_core import make_params
from experiment_utils import POLICIES,write
from experiment_utils import PREFILL
from memory_core import MemorySim
from forward_core import ForwardSim
ROOT=Path(__file__).resolve().parent
OUT=RESULTS/"forwarding"
SEEDS=tuple(range(3))
WORKERS=int(os.environ.get("GRASP_WORKERS", "8"))
CASES=((20,10,None),(20,2.5,None),(80,10,64))
PAYLOADS=("none","light","dense")

def task(t):
    pax,rate,mem,mode,m,s=t
    opts=dict(MOBILITY_MODE="causal",TRAINS=((1,0.,pax),(-1,0.,pax)),
              BACKHAUL_GBPS=rate,PF_CHUNK=PREFILL[m],PI_MAX=PREFILL[m])
    sim=ForwardSim(m,s,make_params(opts),mem,mode).run()
    return dict(passengers=pax,backhaul_gbps=rate,cache_gib="unbounded" if mem is None else mem,
                payload=mode,scheme=m,seed=s,**sim.metrics())

def regression():
    opts=dict(MOBILITY_MODE="causal",PF_CHUNK=128,PI_MAX=128)
    old=MemorySim("GRASP",0,make_params(opts),None).run().metrics()
    new=ForwardSim("GRASP",0,make_params(opts),None,"none").run().metrics()
    for k in ("resp_ho","stall_ho","tpot_burst","backhaul_GB","n_requests","mig_started","switches","peak_reserved_gib"):
        assert np.isclose(old[k],new[k],rtol=1e-10,atol=1e-10),(k,old[k],new[k])
    assert new["fwd_sent_GB"]==0
    print("PASS: zero-payload regression matches memory-only simulation",flush=True)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    tasks=[(p,b,c,mode,m,s) for p,b,c in CASES for mode in PAYLOADS for m in POLICIES for s in SEEDS]
    path=OUT/"raw.csv"
    # Resume only identical experiment keys; convert CSV numeric fields.
    rows=[]
    if path.exists():
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                for k,v in list(r.items()):
                    if k not in ("cache_gib","payload","scheme"):
                        r[k]=int(v) if v.lstrip("-").isdigit() else float(v)
                r["passengers"]=int(r["passengers"]);r["seed"]=int(r["seed"])
                if r["cache_gib"]!="unbounded": r["cache_gib"]=int(r["cache_gib"])
                rows.append(r)
    else:
        regression()
    def key(r):
        return (r["passengers"],r["backhaul_gbps"],None if r["cache_gib"]=="unbounded" else r["cache_gib"],r["payload"],r["scheme"],r["seed"])
    existing={key(r) for r in rows}
    assert len(existing)==len(rows) and existing<=set(tasks)
    todo=[t for t in tasks if t not in existing]
    print(f"Resume {len(rows)}/{len(tasks)}",flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for f in as_completed([pool.submit(task,t) for t in todo]):
            rows.append(f.result())
            write(path,rows)
            i=len(rows)
            if i%6==0 or i==len(tasks): print(f"[{i}/{len(tasks)}]",flush=True)
    summary=[]
    metrics=("resp_ho","stall_ho","tpot_burst","n_requests","requests_offered","requests_rejected",
             "stuck","completed_fraction","backhaul_GB","fwd_sent_GB","total_backhaul_GB","fwd_messages",
             "fwd_mean_serialization_s","fwd_max_serialization_s","fwd_peak_queue","fwd_link_time_pct",
             "migration_link_time_pct","peak_reserved_gib","migration_memory_denials")
    for p,b,c in CASES:
        for mode in PAYLOADS:
            for m in POLICIES:
                selected=[r for r in rows if r["passengers"]==p and r["backhaul_gbps"]==b and
                          r["cache_gib"]==("unbounded" if c is None else c) and r["payload"]==mode and r["scheme"]==m]
                assert len(selected)==len(SEEDS)
                r=dict(passengers=p,backhaul_gbps=b,cache_gib="unbounded" if c is None else c,
                       payload=mode,scheme=m,n=len(selected))
                r.update({k:float(np.mean([x[k] for x in selected])) for k in metrics})
                summary.append(r)
    write(OUT/"summary.csv",summary)
    print("DONE",flush=True)

if __name__=="__main__": main()
