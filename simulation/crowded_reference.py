"""Finite-horizon SLO diagnostic for the crowded-train configurations."""
import csv
import time
from pathlib import Path
from paths import RESULTS
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from grasp_core import Sim, make_params
from experiment_utils import window_metrics, test_window

ROOT=Path(__file__).resolve().parent
LOADS=(20,40,60,80)
SEEDS=tuple(range(10))
N_WORKERS=int(os.environ.get("GRASP_WORKERS", "7"))



def run_task(task):
    n,seed=task
    start=time.perf_counter()
    P=make_params(dict(TRAINS=((1,0.,n),(-1,0.,n))))
    sim=Sim("GRASP",seed,P).run()
    m=sim.metrics()
    threshold=P["THETA_SLO"]
    arrivals=[]
    for i,(server,a) in enumerate(sim.train_arrivals):
        left=max(0.,a-P["HO_JITTER"])
        right=min(sim.horizon,a+P["BURST_WIN"])
        if right<=left:continue
        row=window_metrics(sim.srv[server]["log"],left,right,threshold)
        if row["n_iterations"]:
            arrivals.append(dict(passengers=n,seed=seed,arrival=i,server=server,arrival_time_s=a,
                                 window_start_s=left,window_end_s=right,threshold_s=threshold,
                                 mean_above_target=int(row["mean_tpot_s"]>threshold),**row))
    total_its=sum(a["n_iterations"] for a in arrivals)
    slow_its=sum(a["n_slow_iterations"] for a in arrivals)
    observed_time=sum(a["observed_time_s"] for a in arrivals)
    slow_time=sum(a["slow_time_s"] for a in arrivals)
    excess=sum(a["sum_positive_excess_s"] for a in arrivals)
    servers=[dict(passengers=n,seed=seed,threshold_s=threshold,
                  base_tpot_s=sim.srv[r["server"]]["base"],mean_above_target=int(r["tpot_mean_s"]>threshold),
                  **r) for r in sim.server_metrics()]
    assert np.isclose(m["tpot_burst"],np.mean([a["mean_tpot_s"] for a in arrivals]))
    assert np.isclose(m["slo_viol_burst"],slow_its/total_its)
    assert 0<=slow_time<=observed_time+1e-7
    row=dict(passengers=n,seed=seed,**m,n_arrivals=len(arrivals),
             arrival_means_above=sum(a["mean_above_target"] for a in arrivals),
             arrival_means_above_fraction=np.mean([a["mean_above_target"] for a in arrivals]),
             arrival_slow_time_fraction=slow_time/observed_time,
             mean_slow_time_per_window_s=slow_time/len(arrivals),
             mean_positive_excess_when_slow_s=excess/slow_its if slow_its else 0,
             max_longest_slow_streak_s=max(a["longest_slow_streak_s"] for a in arrivals),
             max_arrival_mean_s=max(a["mean_tpot_s"] for a in arrivals),
             worst_arrival_iteration_s=max(a["worst_tpot_s"] for a in arrivals),
             any_server_mean_above=int(any(r["mean_above_target"] for r in servers)),
             runtime_s=time.perf_counter()-start)
    return row,arrivals,servers

def save(path,rows):
    if not rows:return
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def summarize(rows):
    result=[]
    keys=("resp_ho","stall_ho","tpot_burst","slo_viol_burst","arrival_means_above_fraction",
          "arrival_slow_time_fraction","mean_slow_time_per_window_s","mean_positive_excess_when_slow_s",
          "max_longest_slow_streak_s","tpot_server_max","slo_servers_above","slo_time_fraction_mean",
          "max_arrival_mean_s","worst_arrival_iteration_s","stuck")
    for n in LOADS:
        group=[r for r in rows if r["passengers"]==n]
        if not group:continue
        s=dict(passengers=n,n_seeds=len(group),arrivals=sum(r["n_arrivals"] for r in group),
               arrivals_above=sum(r["arrival_means_above"] for r in group),
               seeds_any_server_mean_above=sum(r["any_server_mean_above"] for r in group),
               worst_server_mean_s=max(r["tpot_server_max"] for r in group))
        for k in keys:
            a=np.array([r[k] for r in group],dtype=float)
            s[k+"_mean"]=float(a.mean())
            s[k+"_min"]=float(a.min())
            s[k+"_max"]=float(a.max())
        result.append(s)
    return result

def main():
    test_window()
    output=RESULTS/"crowded_reference";output.mkdir(parents=True,exist_ok=True)
    # Start heavy cases first; no result selection by outcome.
    tasks=[(n,s) for n in reversed(LOADS) for s in SEEDS]
    rows=[];arrivals=[];servers=[]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        futures={pool.submit(run_task,task):task for task in tasks}
        for i,future in enumerate(as_completed(futures),1):
            row,a,b=future.result()
            rows.append(row);arrivals.extend(a);servers.extend(b)
            print(f"[{i}/{len(tasks)}] pax={row['passengers']} seed={row['seed']} arrival={row['tpot_burst']*1000:.2f} ms, slow iteration={row['slo_viol_burst']*100:.1f}%, unfinished={row['stuck']}",flush=True)
            save(output/"raw.csv",sorted(rows,key=lambda r:(r["passengers"],r["seed"])))
            save(output/"arrivals.csv",sorted(arrivals,key=lambda r:(r["passengers"],r["seed"],r["arrival"])))
            save(output/"servers.csv",sorted(servers,key=lambda r:(r["passengers"],r["seed"],r["server"])))
            save(output/"summary.csv",summarize(rows))
    for r in summarize(rows):
        print(r,flush=True)

if __name__=="__main__":
    main()
