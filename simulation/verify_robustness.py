"""Cross-check frozen provenance and all supplementary records."""
import csv
import hashlib
import json
import math
from pathlib import Path
from paths import RESULTS
import os
import numpy as np
from robustness import tasks,key,settings
ROOT=Path(__file__).resolve().parent
OUT=RESULTS/"robustness"
def read(name):
    with (OUT/name).open(newline="") as f:return list(csv.DictReader(f))

def main():
    meta=json.loads((OUT/"manifest.json").read_text())
    for name,digest in meta["sha256"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    raw=read("raw.csv"); db={key(r):r for r in raw}
    assert len(raw)==len(db)==100 and set(db)==set(tasks())
    windows=read("arrival_windows.csv");servers=read("server_metrics.csv")
    bywin={t:[] for t in db};bysrv={t:[] for t in db}
    for w in windows:bywin[key(w)].append(w)
    for s in servers:bysrv[key(s)].append(s)
    for t,r in db.items():
        P,cache=settings(t[0],t[1])
        assert math.isclose(float(r["theta_slo_ms"]),1000*P["THETA_SLO"])
        assert int(r["requests_offered"])==int(r["requests_rejected"])+int(r["requests_admitted"])
        assert int(r["requests_admitted"])==int(r["n_requests"])+int(r["stuck"])
        assert int(r["sessions_offered"])==int(r["sessions_rejected"])+int(r["sessions_admitted"])
        assert math.isclose(float(r["completed_fraction"]),int(r["n_requests"])/max(1,int(r["requests_offered"])))
        assert cache is None or float(r["peak_reserved_gib"])<=cache+1e-8
        assert float(r["shared_capacity_excess_bytes"])<=.02+1e-8
        w=bywin[t];s=bysrv[t]
        assert len(w)==int(r["n_arrivals"]) and len(s)==P["N_SERVERS"]
        assert len({int(x["arrival"]) for x in w})==len(w)
        assert np.isclose(float(r["tpot_burst"]),np.mean([float(x["mean_tpot_s"]) for x in w]))
        assert np.isclose(float(r["slo_viol_burst"]),sum(int(x["n_slow_iterations"]) for x in w)/sum(int(x["n_iterations"]) for x in w))
        assert np.isclose(float(r["arrival_means_above_fraction"]),sum(int(x["mean_above_target"]) for x in w)/len(w))
        assert np.isclose(float(r["arrival_slow_time_fraction"]),sum(float(x["slow_time_s"]) for x in w)/sum(float(x["observed_time_s"]) for x in w))
        assert int(r["slo_servers_above"])==sum(float(x["tpot_mean_s"])>P["THETA_SLO"] for x in s)
    print("PASS: 100 unique rows, source hashes, SLO, request/session/memory/backhaul, arrival-window and server metrics.")
    print("arrival windows",len(windows),"server records",len(servers))
    for k in ("requests_offered","n_requests","stuck","requests_rejected","sessions_rejected"):
        print(k,sum(int(r[k]) for r in raw))
if __name__=="__main__":main()
