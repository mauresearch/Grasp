"""Finite per-server KV budgets with conservative, causal reservation accounting."""
import heapq
import numpy as np
from grasp_core import Sim

GIB = 2**30

class MemorySim(Sim):
    def __init__(self, scheme, seed, P, cache_gib=None):
        super().__init__(scheme, seed, P)
        if self.TRACE is not None or self.cfg["sled"]:
            raise ValueError("This memory experiment supports bounded sampled outputs and lossless schemes")
        self.cache_gib = cache_gib
        self.capacity = int(cache_gib*GIB/self.KAPPA) if cache_gib is not None else 10**12
        self.used = [s["bg"]*self.BG_CTX for s in self.srv]
        if max(self.used)>self.capacity:
            raise ValueError("Static KV alone exceeds capacity")
        self.peaks = self.used.copy()
        self.mem_stats = dict(sessions_offered=len(self.users), sessions_rejected=0,
            requests_offered=0, requests_rejected=0, requests_admitted=0,
            migration_memory_denials=0, peak_concurrent_migrations=0,
            peak_duplicate_sessions=0, peak_duplicate_reserved_tokens=0)
        self.denied_users = set()
        self.active_migrations = 0
        self.duplicate_sessions = 0
        self.duplicate_tokens = 0
        for u in self.users:
            u.update(mem={},mem_bound=u["ctx"],admitted=False,inflight_host=None)
        # Shared seed/order across policies; no preferential admission by method.
        order=np.random.default_rng(np.random.SeedSequence([seed,987])).permutation(len(self.users))
        for i in order:
            u=self.users[int(i)]
            if self.can_set(u,u["host"],u["ctx"]):
                self.set_mem(u,u["host"],u["ctx"])
                u["admitted"]=True
            else:
                self.mem_stats["sessions_rejected"]+=1

    def can_set(self,u,m,n):
        return self.used[m]-u["mem"].get(m,0)+n<=self.capacity

    def set_mem(self,u,m,n):
        n=int(n)
        assert n>=0 and self.can_set(u,m,n)
        old=u["mem"].get(m,0)
        olddup=max(0,len(u["mem"])-1)
        oldtokens=(sum(u["mem"].values())-max(u["mem"].values(),default=0))
        self.used[m]+=n-old
        if n: u["mem"][m]=n
        else: u["mem"].pop(m,None)
        assert self.srv[m]["bg"]*self.BG_CTX<=self.used[m]<=self.capacity
        self.peaks[m]=max(self.peaks[m],self.used[m])
        newdup=max(0,len(u["mem"])-1)
        newtokens=sum(u["mem"].values())-max(u["mem"].values(),default=0)
        self.duplicate_sessions+=int(newdup>0)-int(olddup>0)
        self.duplicate_tokens+=newtokens-oldtokens
        self.mem_stats["peak_duplicate_sessions"]=max(self.mem_stats["peak_duplicate_sessions"],self.duplicate_sessions)
        self.mem_stats["peak_duplicate_reserved_tokens"]=max(self.mem_stats["peak_duplicate_reserved_tokens"],self.duplicate_tokens)

    def release_if_unused(self,u,m):
        mg=u["mig"]
        if m!=u["host"] and m!=u["inflight_host"] and (mg is None or m!=mg["target"]):
            self.set_mem(u,m,0)

    def plan_next(self,t,u):
        if u["admitted"]:
            super().plan_next(t,u)

    def start_mig(self,t,u,target):
        if not u["admitted"] or target==u["host"] or u["mig"] is not None:
            return False
        if not self.can_set(u,target,u["mem_bound"]):
            self.mem_stats["migration_memory_denials"]+=1
            self.denied_users.add(u["id"])
            # Retain source. Hard handover waits; soft handover continues.
            # Retry one time per second until attachment/prediction invalidates it.
            if t<self.horizon+900:
                self.push(t+1., "premig",u,target,u["ptoken"])
            return False
        self.set_mem(u,target,u["mem_bound"])
        self.active_migrations+=1
        self.mem_stats["peak_concurrent_migrations"]=max(self.mem_stats["peak_concurrent_migrations"],self.active_migrations)
        super().start_mig(t,u,target)
        return True

    def cancel_mig(self,t,u):
        if u["mig"] is None: return
        target=u["mig"]["target"]
        super().cancel_mig(t,u)
        self.active_migrations-=1
        self.release_if_unused(u,target)

    def do_switch(self,t,u):
        old=u["host"]
        assert u["mig"]["target"] in u["mem"]
        super().do_switch(t,u)
        self.active_migrations-=1
        self.release_if_unused(u,old)

    def handover(self,t,u,new_cell):
        if not u["admitted"]: return
        super().handover(t,u,new_cell)
        # Base assumes start_mig always succeeds. In finite memory, a hard
        # handover cannot continue from the remote host after a denied allocation.
        if not self.cfg["soft"] and u["host"]!=u["cell"] and u["mig"] is None:
            u["phase"]="wait"
            u["wait_start"]=t

    def new_request(self,t,u):
        if t>self.horizon or not u["admitted"]: return
        # Prompt size is known online, output length is not. Reserve public
        # max_new_tokens plus speculative scratch, never the sampled true length.
        p,o=self.lengths(u["rng"])
        self.mem_stats["requests_offered"]+=1
        bound=u["ctx"]+p+self.OUT_MAX+max(self.GAMMA_MAX,self.GAMMA_FIXED)+1
        if any(not self.can_set(u,m,bound) for m in u["mem"]):
            self.mem_stats["requests_rejected"]+=1
            u["request_index"]+=1
            self.push(t+u["rng"].exponential(self.THINK_MEAN),"request",u)
            return
        assert o<=self.OUT_MAX
        self.mem_stats["requests_admitted"]+=1
        for m in list(u["mem"]): self.set_mem(u,m,bound)
        u["mem_bound"]=bound
        # Identical request initialization to Sim (IID acceptance here).
        u["accept_rng"]=np.random.default_rng(np.random.SeedSequence(
            [self.seed,u["id"],u["request_index"],237]))
        if self.ACCEPTANCE_MODE=="trace":
            # Same causal group selection as Sim.new_request, only after admission.
            group_rng=np.random.default_rng(np.random.SeedSequence(
                [self.seed,u["id"],u["request_index"],238]))
            category=("explanation","reasoning","coding")[int(group_rng.integers(0,3))]
            context="long" if u["ctx"]+p>=self.ACCEPTANCE_CONTEXT_CUTOFF else "short"
            u["acceptance_group"]=category+":"+context
            u["acceptance_block"]=[]
        elif self.ACCEPTANCE_MODE!="iid":
            raise ValueError("Unsupported acceptance mode")
        u["request_index"]+=1
        u["ctx"]+=p
        u["carry"]+=p
        if u["mig"] is not None and u["phase"]!="wait": u["unsynced"]+=p
        u["busy"]=True
        u["n_left"]=o
        u["cur"]=dict(start=t,commits=[],unver=0,n=o,prompt=p)
        self.maybe_switch(t,u)
        self.ready(t,u)

    def ready(self,t,u):
        if u["n_left"]<=0:
            self.finish_request(t,u)
            return
        if u["phase"]=="wait" and u["mig"] is None:
            self.push(t+self.gamma_at(u,u["cell"])*self.T_D,"send",u,self.gamma_at(u,u["cell"]))
        else:
            super().ready(t,u)

    def send(self,t,u,g):
        if t>=u["int_until"] and u["phase"]!="wait":
            assert u["inflight_host"] is None
            assert u["host"] in u["mem"]
            u["inflight_host"]=u["host"]
        super().send(t,u,g)

    def result(self,t,r):
        u=r["user"]
        if t>=u["int_until"] and u["busy"]:
            old=u["inflight_host"]
            assert old is not None
            u["inflight_host"]=None
            self.release_if_unused(u,old)
        super().result(t,r)
        if u["admitted"]:
            assert u["ctx"]<=u["mem_bound"]

    def finish_request(self,t,u):
        assert u["inflight_host"] is None
        for m in list(u["mem"]): self.set_mem(u,m,u["ctx"])
        u["mem_bound"]=u["ctx"]
        super().finish_request(t,u)

    def audit_memory(self):
        actual=[s["bg"]*self.BG_CTX for s in self.srv]
        for u in self.users:
            if not u["admitted"]:
                assert not u["mem"]
                continue
            assert u["host"] in u["mem"] and u["ctx"]<=u["mem"][u["host"]]
            allowed={u["host"],u["inflight_host"]}
            if u["mig"] is not None: allowed.add(u["mig"]["target"])
            assert set(u["mem"])==allowed-{None}
            assert all(n==u["mem_bound"] for n in u["mem"].values())
            for m,n in u["mem"].items(): actual[m]+=n
        assert actual==self.used and max(actual)<=self.capacity
        assert self.active_migrations==sum(u["mig"] is not None for u in self.users)
        assert self.duplicate_sessions==sum(len(u["mem"])>1 for u in self.users)
        assert self.duplicate_tokens==sum(sum(u["mem"].values())-max(u["mem"].values(),default=0) for u in self.users)
        assert self.mem_stats["requests_offered"]==self.mem_stats["requests_admitted"]+self.mem_stats["requests_rejected"]

    def run(self):
        super().run()
        self.audit_memory()
        assert self.mem_stats["requests_admitted"]==sum(len(u["reqs"]) for u in self.users)+self.stuck
        return self

    def metrics(self):
        m=super().metrics()
        return dict(**m,**self.mem_stats,sessions_admitted=self.mem_stats["sessions_offered"]-self.mem_stats["sessions_rejected"],
            migration_denied_sessions=len(self.denied_users),
            peak_reserved_gib=max(self.peaks)*self.KAPPA/GIB,
            peak_duplicate_reserved_gib=self.mem_stats["peak_duplicate_reserved_tokens"]*self.KAPPA/GIB,
            final_reserved_gib=sum(self.used)*self.KAPPA/GIB,
            completed_fraction=m["n_requests"]/max(1,self.mem_stats["requests_offered"]))
