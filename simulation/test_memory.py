"""Small deterministic tests for the finite-memory ledger and online admission."""
from grasp_core import make_params
from memory_core import MemorySim, GIB

def sim(cap=2):
    return MemorySim("GRASP",0,make_params(dict(N_SERVERS=2,BG_PER_SERVER=0,
        TRAINS=((1,0.,1),),N_CARS=0,N_PEDS=0,MOBILITY_MODE="causal")),cap)

def main():
    a,b=sim(),sim()
    a.lengths=lambda rng:(80,10)
    b.lengths=lambda rng:(80,1500)
    for x in (a,b): x.new_request(0.,x.users[0])
    assert a.users[0]["mem"]==b.users[0]["mem"]
    assert a.users[0]["mem_bound"]==b.users[0]["mem_bound"]
    assert a.mem_stats["requests_admitted"]==b.mem_stats["requests_admitted"]==1
    print("PASS: hidden output length does not affect online reservation or admission")
    x=sim(); u=x.users[0]; src=u["host"]; dst=1-src
    before=x.used.copy()
    assert x.start_mig(0.,u,dst)
    assert x.used[dst]-before[dst]==u["ctx"] and x.used[src]==before[src]
    x.cancel_mig(0.,u)
    assert x.used==before
    x.audit_memory()
    print("PASS: duplicate reservation and cancellation release")
    x=sim();u=x.users[0];src=u["host"];dst=1-src
    assert x.start_mig(0.,u,dst)
    u["inflight_host"]=src
    x.do_switch(0.,u)
    assert src in u["mem"] and dst in u["mem"]
    u["inflight_host"]=None
    x.release_if_unused(u,src)
    x.audit_memory()
    print("PASS: source retained until outstanding verification completes")
    x=MemorySim("GRASP",0,make_params(dict(N_SERVERS=2,BG_LIST=[0,1],
        TRAINS=((1,0.,1),),N_CARS=0,N_PEDS=0,MOBILITY_MODE="causal")),2)
    u=x.users[0]
    x.capacity=max(x.used)
    assert not x.start_mig(0.,u,1-u["host"])
    assert u["mig"] is None and x.mem_stats["migration_memory_denials"]==1
    x.audit_memory()
    print("PASS: insufficient destination capacity denies migration before transfer")
    print("All memory unit checks passed.")

if __name__=="__main__": main()
