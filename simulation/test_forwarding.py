"""Deterministic capacity, priority, serialization and accounting checks."""
import math
from grasp_core import make_params
from forward_core import ForwardSim

def main():
    s=ForwardSim("GRASP",0,make_params(dict(N_SERVERS=2,BG_PER_SERVER=0,
        TRAINS=((1,0.,1),),N_CARS=0,N_PEDS=0)),None,"light")
    s.R=100.0
    # 300 bytes migration. At t=1 it has received 100 bytes. Two
    # forwarding messages (50 + 25 bytes) preempt the migration.
    s.bh_left[0]=300.;s.bh_w[0]=1.;s.stats["bh_scheduled"]=300.
    s.bh_schedule(0.)
    s.enqueue_forward(1.,50.,.1,"dummy",(),"up")
    s.enqueue_forward(1.25,25.,.1,"dummy",(),"down")
    assert math.isclose(s.bh_left[0],200.)
    s.bh_done(1.5,s.bh_ver)
    assert math.isclose(s.fwd_sent,50.) and len(s.fwd)==1
    s.bh_done(1.75,s.bh_ver)
    assert math.isclose(s.fwd_sent,75.) and not s.fwd
    s.bh_update(2.75)
    assert math.isclose(s.bh_left[0],100.)
    s.bh_update(3.75)
    assert math.isclose(s.bh_left[0],0.)
    s.audit_forward()
    assert math.isclose(s.fwd_delay_sum,1.)
    assert math.isclose(s.busy_forward_time,.75)
    assert math.isclose(s.busy_migration_time,3.)
    print("PASS: FIFO priority, exact pause/resume, per-direction bytes and capacity conservation")
    assert s.bytes_for(4,80,"up")==256+4*(4+1+80)
    s.payload="dense"
    assert s.bytes_for(4,80,"up")==256+4*(4+1+80)+4*128000*2
    assert s.bytes_for(4,0,"down")==256+4*5
    print("PASS: payload includes carry, dense draft probabilities and bounded response")
    s.payload="none"
    assert s.bytes_for(4,80,"up")==0
    print("All forwarding checks passed.")
if __name__=="__main__":main()
