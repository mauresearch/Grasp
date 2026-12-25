"""One aggregate backhaul bottleneck: FIFO forwarding with residual migration service."""
from collections import deque
import math
from memory_core import MemorySim

class ForwardSim(MemorySim):
    def __init__(self, scheme, seed, P, cache_gib=None, payload="light"):
        if payload not in ("none","light","dense"):
            raise ValueError(payload)
        super().__init__(scheme,seed,P,cache_gib)
        self.payload=payload
        self.fwd=deque()
        self.fwd_offered=0.
        self.fwd_sent=0.
        self.fwd_uplink=0.
        self.fwd_downlink=0.
        self.fwd_uplink_count=0
        self.fwd_downlink_count=0
        self.fwd_completed=0
        self.fwd_delay_sum=0.
        self.fwd_delay_max=0.
        self.fwd_queue_max=0
        self.fwd_backlog_max=0.
        self.fwd_backlog=0.
        self.busy_forward_time=0.
        self.busy_migration_time=0.
        self.max_capacity_excess=0.
        self._return_batch=False

    def bytes_for(self,g,carry,direction):
        if self.payload=="none": return 0
        # 256-byte envelope, 4-byte IDs. Dense sensitivity adds full
        # binary16 draft probabilities for a synthetic 128k vocabulary.
        if direction=="up":
            return 256+4*(g+1+carry)+(g*128000*2 if self.payload=="dense" else 0)
        return 256+4*(g+1)

    def bh_update(self,t):
        elapsed=max(0., t-self.bh_t)
        if self.fwd:
            if elapsed>0:
                x=self.fwd[0]
                sent=min(x["left"],elapsed*self.R)
                x["left"]-=sent
                self.fwd_sent+=sent
                self.fwd_backlog-=sent
                if x["direction"]=="up": self.fwd_uplink+=sent
                else: self.fwd_downlink+=sent
                self.busy_forward_time+=sent/self.R
                self.max_capacity_excess=max(self.max_capacity_excess,sent-elapsed*self.R)
            self.bh_t=t
        else:
            before=self.stats["bh_bytes"]
            super().bh_update(t)
            sent=self.stats["bh_bytes"]-before
            self.busy_migration_time+=sent/self.R
            self.max_capacity_excess=max(self.max_capacity_excess,sent-elapsed*self.R)
            assert sent<=elapsed*self.R+0.02, (sent,elapsed*self.R)

    def bh_schedule(self,t):
        if self.fwd:
            self.bh_ver+=1
            self.push(t+max(0.,self.fwd[0]["left"])/self.R,"bh_done",self.bh_ver)
        else:
            super().bh_schedule(t)

    def bh_done(self,t,ver):
        if ver!=self.bh_ver: return
        if not self.fwd:
            # Base closes each migration and accounts for numerical residuals.
            return super().bh_done(t,ver)
        self.bh_update(t)
        x=self.fwd[0]
        if x["left"]<=1e-3:
            # Account only residual from floating point event arithmetic.
            residual=max(0.,x["left"])
            self.fwd_sent+=residual
            self.fwd_backlog-=residual
            if x["direction"]=="up": self.fwd_uplink+=residual
            else: self.fwd_downlink+=residual
            self.busy_forward_time+=residual/self.R
            self.fwd.popleft()
            self.fwd_completed+=1
            dt=t-x["start"]
            self.fwd_delay_sum+=dt
            self.fwd_delay_max=max(self.fwd_delay_max,dt)
            super().push(t+x["prop"],x["kind"],*x["data"])
        self.bh_schedule(t)

    def enqueue_forward(self,t,n,prop,kind,data,direction):
        if n==0:
            return super().push(t+prop,kind,*data)
        self.bh_update(t)
        self.fwd_offered+=n
        self.fwd_backlog+=n
        self.fwd.append(dict(left=float(n),start=t,prop=prop,kind=kind,data=data,direction=direction))
        if direction=="up": self.fwd_uplink_count+=1
        else: self.fwd_downlink_count+=1
        self.fwd_queue_max=max(self.fwd_queue_max,len(self.fwd))
        self.fwd_backlog_max=max(self.fwd_backlog_max,self.fwd_backlog)
        self.bh_schedule(t)

    def send(self,t,u,g):
        # Preserve memory-only behavior for local rounds, blocked rounds, and no payload.
        if self.payload=="none" or t<u["int_until"] or u["phase"]=="wait" or u["host"]==u["cell"]:
            return super().send(t,u,g)
        m=u["host"]
        assert u["inflight_host"] is None and m in u["mem"]
        u["inflight_host"]=m
        rtt=self.network_rtt(u,m,t)
        carry=u["carry"]
        tok=((g+1) if self.cfg["sd"] else 1)+carry
        u["carry"]=0
        r=dict(user=u,g=g,tok=tok,ctx=u["ctx"],back=rtt/2,fwd_round=True)
        self.enqueue_forward(t,self.bytes_for(g,carry,"up"),rtt/2,"arrive",(m,r),"up")

    def push(self,t,kind,*data):
        # The base GPU iteration emits result events with the round's original
        # propagation snapshot. Only intercept at GPU completion, not a radio
        # interruption retry or serialization completion.
        if getattr(self,"_return_batch",False) and kind=="result" and data[0].get("fwd_round"):
            r=data[0]
            return self.enqueue_forward(self.now,self.bytes_for(r["g"],0,"down"),r["back"],"result",data,"down")
        return super().push(t,kind,*data)

    def iter_end(self,t,m,batch,alloc,dur):
        self._return_batch=True
        try:
            super().iter_end(t,m,batch,alloc,dur)
        finally:
            self._return_batch=False

    def audit_forward(self):
        remaining=sum(x["left"] for x in self.fwd)
        assert math.isclose(self.fwd_sent+remaining,self.fwd_offered,rel_tol=1e-9,abs_tol=1e-3)
        assert math.isclose(self.fwd_backlog,remaining,rel_tol=1e-9,abs_tol=1e-3)
        assert math.isclose(self.fwd_sent,self.fwd_uplink+self.fwd_downlink,rel_tol=1e-9,abs_tol=1e-3)
        assert self.fwd_completed+len(self.fwd)==self.fwd_uplink_count+self.fwd_downlink_count
        mig_left=sum(self.bh_left.values())
        assert math.isclose(self.stats["bh_bytes"]+mig_left+self.stats["bh_canceled_remaining"],
                            self.stats["bh_scheduled"],rel_tol=1e-8,abs_tol=1e-2)
        assert self.fwd_sent+self.stats["bh_bytes"]<=self.R*self.bh_t+1e-2
        assert self.busy_forward_time+self.busy_migration_time<=self.bh_t+1e-6

    def run(self):
        super().run()
        self.audit_forward()
        return self

    def metrics(self):
        r=super().metrics()
        return dict(**r,fwd_offered_GB=self.fwd_offered/1e9,fwd_sent_GB=self.fwd_sent/1e9,
                    fwd_up_GB=self.fwd_uplink/1e9,fwd_down_GB=self.fwd_downlink/1e9,
                    fwd_outstanding_GB=sum(x["left"] for x in self.fwd)/1e9,
                    total_backhaul_GB=(self.fwd_sent+self.stats["bh_bytes"])/1e9,
                    fwd_messages=self.fwd_uplink_count+self.fwd_downlink_count,
                    fwd_completed=self.fwd_completed,
                    fwd_mean_serialization_s=self.fwd_delay_sum/max(1,self.fwd_completed),
                    fwd_max_serialization_s=self.fwd_delay_max,fwd_peak_queue=self.fwd_queue_max,
                    fwd_peak_backlog_MB=self.fwd_backlog_max/1e6,
                    fwd_link_time_pct=100*self.busy_forward_time/max(self.bh_t,1e-9),
                    migration_link_time_pct=100*self.busy_migration_time/max(self.bh_t,1e-9),
                    shared_capacity_excess_bytes=self.max_capacity_excess,
                    simulation_elapsed_s=self.bh_t)
