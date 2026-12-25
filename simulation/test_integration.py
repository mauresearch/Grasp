"""Regression of the frozen simulator and trace acceptance with finite memory."""
import csv
import json
import math
from pathlib import Path
from paths import RESULTS
import os
from grasp_core import make_params
from forward_core import ForwardSim
from primary_comparison import task
ROOT=Path(__file__).resolve().parent

def main():
    # Nominal primary settings must reproduce the known V9 nominal pilot.
    with (ROOT/"nominal_regression.csv").open(newline="") as f:
        ref=next(csv.DictReader(f))
    now=task(("nominal","GRASP",int(ref["seed"])))
    for k in ("resp_ho","stall_ho","tpot_burst","slo_viol_burst","n_requests",
              "stuck","backhaul_GB","fwd_sent_GB","peak_reserved_gib"):
        assert math.isclose(float(ref[k]),float(now[k]),rel_tol=1e-10,abs_tol=1e-10),(k,ref[k],now[k])
    print("PASS: nominal seed 0 metrics unchanged from reference data",flush=True)
    profiles=json.loads((ROOT/"acceptance_profiles.json").read_text())
    P=make_params(dict(MOBILITY_MODE="causal",N_SERVERS=3,TRAINS=((1,0.,2),(-1,0.,2)),
                       N_CARS=1,N_PEDS=1,PI_MAX=128,PF_CHUNK=128,
                       ACCEPTANCE_MODE="trace",ACCEPTANCE_TRACE=profiles,
                       ALPHA=285/336,ONLINE_ALPHA=True,GAMMA_MAX=8))
    sim=ForwardSim("GRASP",0,P,64,"light").run()
    m=sim.metrics()
    assert m["n_requests"]>0 and m["acceptance_rounds"]>0
    assert 0<=m["acceptance_observed"]<=1 and m["stuck"]==0
    assert all(u["acceptance_group"] in profiles for u in sim.users if u["request_index"]>0 and u["admitted"])
    print("PASS: observed acceptance blocks integrated with memory/forwarding, causal grouping and ledger",flush=True)

if __name__=="__main__": main()
