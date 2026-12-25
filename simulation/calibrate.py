"""Component-matched baselines with equal prefill tuning budgets."""
import csv
from pathlib import Path
from paths import RESULTS
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy import stats
from grasp_core import SCHEMES, run_one, make_params, Sim
from experiment_utils import SCENARIOS, read, write
from experiment_utils import ci, holm

ROOT = Path(__file__).resolve().parent
OUT = RESULTS / "calibration"
CASES = ("nominal", "combined")
BASES = ("GRASP", "Pallas-SD", "SoftHO-SD")
POLICIES = ("GRASP", "Pallas-Matched", "SoftHO-Matched")
CAPS = (128, 256, 512)
CAL_SEEDS = (100, 101, 102)
TEST_SEEDS = tuple(range(30))
N_WORKERS = int(os.environ.get("GRASP_WORKERS", "8"))
METRICS = {"resp_ho":1., "stall_ho":1., "tpot_burst":1000.}
# Same local components as GRASP; preserve all routing/handover/backhaul rules.



def key(r):
    return r["scenario"],r["scheme"],int(r["cap"]),int(r["seed"])

def valid(r):
    if int(r["stuck"]) != 0:
        raise RuntimeError(f"Unfinished requests: {key(r)}: {r['stuck']}")
    if not all(np.isfinite(float(r[k])) for k in METRICS):
        raise RuntimeError(f"Nonfinite metric: {key(r)}")

def task(t):
    c,m,cap,s=t
    opts=dict(SCENARIOS[c], PF_CHUNK=cap, PI_MAX=cap)
    # For all policies, same physical maximum (512) and no hidden parameter tuning.
    row=dict(scenario=c,scheme=m,cap=cap,seed=s,**run_one((m,s,opts)))
    valid(row)
    return row

def execute(tasks, path, initial=()):
    rows={key(r):r for r in initial if key(r) in tasks}
    rows.update({key(r):r for r in read(path) if key(r) in tasks})
    for r in rows.values(): valid(r)
    todo=[t for t in tasks if t not in rows]
    print(f"{path.name}: {len(rows)}/{len(tasks)} available",flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
            fut={pool.submit(task,t):t for t in todo}
            for f in as_completed(fut):
                r=f.result(); rows[key(r)]=r
                write(path,[rows[t] for t in tasks if t in rows])
                if len(rows)%6==0 or len(rows)==len(tasks):
                    print(f"{path.name}: {len(rows)}/{len(tasks)}",flush=True)
    assert set(rows)==set(tasks)
    out=[rows[t] for t in tasks]
    write(path,out)
    return out

def select(cal):
    candidates=[]; chosen={}
    for m in POLICIES:
        options=[]
        for cap in CAPS:
            sub=[r for r in cal if r["scheme"]==m and int(r["cap"])==cap]
            assert len(sub)==len(CASES)*len(CAL_SEEDS)
            resp=np.mean([float(r["resp_ho"]) for r in sub])
            scenario_tpot=[np.mean([1000*float(r["tpot_burst"]) for r in sub if r["scenario"]==c]) for c in CASES]
            target=float(sub[0]["theta_slo_ms"])
            excess=max(0.,max(scenario_tpot)-target)
            row=dict(scheme=m,cap=cap,n=len(sub),cal_response_s=resp,
                     nominal_tpot_ms=scenario_tpot[0],combined_tpot_ms=scenario_tpot[1],
                     worst_excess_ms=excess,selected=False)
            options.append(row)
        pick=min(options,key=lambda r:(r["worst_excess_ms"],r["cal_response_s"],r["cap"]))
        pick["selected"]=True; chosen[m]=pick["cap"]; candidates.extend(options)
    write(OUT/"calibration_summary.csv",candidates)
    print("Selected caps:",chosen,flush=True)
    return chosen


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not set(CAL_SEEDS)&set(TEST_SEEDS)
    for old,new in zip(BASES[1:],POLICIES[1:]):
        assert {k for k in SCHEMES[old] if SCHEMES[old][k]!=SCHEMES[new][k]}=={"gamma","pf","guard"}
    assert all(SCHEMES[m][k]==SCHEMES["GRASP"][k] for m in POLICIES for k in ("gamma","pf","guard"))
    cal_tasks=[(c,m,cap,s) for c in CASES for m in POLICIES for cap in CAPS for s in CAL_SEEDS]
    cal=execute(cal_tasks,OUT/"calibration_raw.csv")
    chosen=select(cal)
    from experiment_utils import PREFILL
    assert chosen == PREFILL, (chosen, PREFILL)

if __name__=="__main__":
    main()
