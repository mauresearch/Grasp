"""Common experiment configurations, statistics and CSV utilities."""
import csv
import numpy as np
from scipy import stats
from grasp_core import SCHEMES, Sim, make_params

SCENARIOS={
    "nominal":dict(MOBILITY_MODE="causal"),
    "irregular":dict(MOBILITY_MODE="causal",TRAIN_DWELL_JITTER=0.30),
    "combined":dict(MOBILITY_MODE="causal",TRAIN_DWELL_JITTER=0.45,TRAIN_SKIP=1,
                    RTT_JITTER=0.50,INT_JITTER=0.50)
}

def check_causality():
    a=Sim("GRASP",0,make_params(SCENARIOS["nominal"]))
    b=Sim("GRASP",0,make_params(SCENARIOS["combined"]))
    assert any(u["plan"]!=v["plan"] for u,v in zip(a.users,b.users))
    assert all(u["forecast"]==v["forecast"] and u["ctx"]==v["ctx"] for u,v in zip(a.users,b.users))
    u=b.users[0]
    t,c=u["plan"][0]
    old=list(u["forecast"])
    i=next(i for i,(_,cell) in enumerate(old) if cell==c)
    b.observe_handover(t,u,c)
    assert u["forecast"]==[(a+t-old[i][0],cell) for a,cell in old[i+1:]]
    print("PASS: initial forecasts independent of hidden realized movements; causal schedule update",flush=True)

def ci(v):
    v = np.asarray(v, dtype=float)
    half = stats.t.ppf(.975, len(v)-1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(v.mean()-half), float(v.mean()+half)

def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p),0,-1)))
    return out

POLICIES = ("GRASP", "Pallas-Matched", "SoftHO-Matched")

SCHEMES["Pallas-Matched"] = dict(SCHEMES["Pallas-SD"], gamma="closed", pf="wf", guard=True)

SCHEMES["SoftHO-Matched"] = dict(SCHEMES["SoftHO-SD"], gamma="closed", pf="wf", guard=True)

def read(path):
    if not path.exists(): return []
    with path.open(newline="") as f: return list(csv.DictReader(f))

def write(path, rows):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)

PREFILL={"GRASP":128,"Pallas-Matched":512,"SoftHO-Matched":128}

def window_metrics(log,left,right,threshold):
    starts=np.array([t for t,d in log],dtype=float)
    durations=np.array([d for t,d in log],dtype=float)
    inside=(starts>=left)&(starts<right)
    selected=durations[inside]
    overlap=np.maximum(0,np.minimum(starts+durations,right)-np.maximum(starts,left))
    high=durations>threshold
    over=selected[selected>threshold]
    elapsed=float(overlap.sum())
    slow=float(overlap[high].sum())
    max_streak=streak=0.0
    prev_end=None
    for t,d,o,h in zip(starts,durations,overlap,high):
        if o<=0:
            continue
        a=max(t,left);b=min(t+d,right)
        if h:
            streak=(streak if prev_end is not None and abs(a-prev_end)<=1e-8 else 0)+o
            max_streak=max(max_streak,streak)
        else:
            streak=0
        prev_end=b
    return dict(n_iterations=len(selected),mean_tpot_s=float(selected.mean()) if len(selected) else np.nan,
        n_slow_iterations=len(over),slow_iteration_fraction=len(over)/len(selected) if len(selected) else np.nan,
        observed_time_s=elapsed,slow_time_s=slow,slow_time_fraction=slow/elapsed if elapsed>0 else np.nan,
        sum_positive_excess_s=float(np.maximum(selected-threshold,0).sum()),
        mean_excess_when_slow_s=float((over-threshold).mean()) if len(over) else 0.,
        worst_tpot_s=float(selected.max()) if len(selected) else np.nan,
        longest_slow_streak_s=max_streak)

def test_window():
    # 0.1s slow iteration, 0.04s fast, then 0.07s slow; partial boundaries handled.
    m=window_metrics([(0.,.10),(.10,.04),(.14,.07)],.02,.18,.05)
    assert m["n_iterations"]==2
    assert np.isclose(m["slow_iteration_fraction"],.5)
    assert np.isclose(m["observed_time_s"],.16)
    assert np.isclose(m["slow_time_s"],.12)
    assert np.isclose(m["longest_slow_streak_s"],.08)
    assert np.isclose(m["mean_excess_when_slow_s"],.02)
    print("PASS: distinction between iteration counts, duration and severity; clipped boundaries",flush=True)
