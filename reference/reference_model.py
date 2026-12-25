import heapq
import time
from functools import lru_cache
import numpy as np

try:
    from scipy.special import lambertw
except ImportError:
    lambertw = None

MODEL_PRESETS = {
    "8B":  dict(KAPPA=131072, A_ITER=0.018, B_TOK=0.0002, B_CTX=0.00006, B_PF=0.000125),
    "70B": dict(KAPPA=327680, A_ITER=0.035, B_TOK=0.0005, B_CTX=0.00015, B_PF=0.00040),
}

DEFAULTS = dict(
    MODEL="8B",
    N_SERVERS=10, BG_PER_SERVER=30, BG_PATTERN="uniform",
    BG_LIGHT=15, BG_HEAVY=75, BG_CTX=3000,
    BG_LIST=None,
    TRAINS=((+1, 0.0, 20), (-1, 0.0, 20)),
    N_CARS=20, N_PEDS=20, CAR_DWELL=90.0, PED_DWELL=400.0,
    CELL_TIME=25.0, HO_JITTER=1.0, T_INT=0.05,
    CTX_MEDIAN=2500, CTX_SIGMA=0.7, CTX_MAX=16000, CTX_SCALE=1.0,
    PROMPT_MEDIAN=80, PROMPT_SIGMA=0.8, PROMPT_MAX=1000,
    OUT_MEDIAN=250, OUT_SIGMA=0.6, OUT_MAX=1500,
    TRACE=None,
    THINK_MEAN=4.0,
    RTT_RADIO=0.020, RTT_BH=0.030, BACKHAUL_GBPS=10.0,
    PF_CHUNK=512, PI_MAX=512,
    T_D=0.012, ALPHA=0.8, GAMMA_FIXED=4, GAMMA_MAX=16, SYNC_THRESH=8,
    THETA_SLO=None, SLO_FACTOR=1.7,
    V=1.0, EPS=1e-7, ETA_MIN=0.05, EWMA=0.1,
    MARGIN=2.0, MIN_STAY=5.0,
    SLED_TIMEOUT=0.5,
    BURST_WIN=10.0,
)

BASE = dict(sd=True, soft=True, gamma="closed", guard=True, switch="grasp",
            rho="balanced", bh="weighted", pf="wf", predict="lookahead", sled=False)
SCHEMES = {
    "HardHO-AD": dict(sd=False, soft=False, gamma="fixed", guard=False, switch="asap",
                      rho="full", bh="equal", pf="fifo", predict="none", sled=False),
    "ctHO-SD":   dict(sd=True, soft=False, gamma="fixed", guard=False, switch="asap",
                      rho="balanced", bh="equal", pf="fifo", predict="none", sled=False),
    "SLED-SD":   dict(sd=True, soft=False, gamma="fixed", guard=False, switch="asap",
                      rho="balanced", bh="equal", pf="fifo", predict="none", sled=True),
    "Pallas-SD": dict(sd=True, soft=False, gamma="fixed", guard=False, switch="asap",
                      rho="balanced", bh="equal", pf="fifo", predict="next", sled=False),
    "SoftHO-SD":  dict(sd=True, soft=True, gamma="fixed", guard=False, switch="asap",
                      rho="balanced", bh="equal", pf="fifo", predict="none", sled=False),
    "GRASP":     dict(BASE),
    "w/o route prediction":   dict(BASE, predict="none"),
    "w/o lookahead":   dict(BASE, predict="next"),
    "w/o soft handover":        dict(BASE, soft=False, predict="next"),
    "w/o SLO guard":    dict(BASE, guard=False),
    "w/o adaptive draft length":   dict(BASE, gamma="fixed"),
    "w/o switch rule":  dict(BASE, switch="asap"),
    "w/o benefit-weighted backhaul":  dict(BASE, bh="equal"),
}


def make_params(overrides=None):
    P = dict(DEFAULTS)
    if overrides:
        P.update(overrides)
    P.update({k: v for k, v in MODEL_PRESETS[P["MODEL"]].items()
              if not (overrides and k in overrides)})
    base = P["A_ITER"] + P["B_TOK"] * P["BG_PER_SERVER"] + \
        P["B_CTX"] * P["BG_PER_SERVER"] * P["BG_CTX"] / 1000
    if P["THETA_SLO"] is None:
        P["THETA_SLO"] = P["SLO_FACTOR"] * base
    return P


@lru_cache(maxsize=500000)
def gamma_star(omega, beta, alpha, td0, gmax):
    td, om = td0 + beta, omega + beta
    G = lambda g: (1 - alpha ** (g + 1)) / (1 - alpha)
    th = lambda g: G(g) / (g * td + om)
    if om <= td:
        return 1
    if lambertw is None:
        return max(range(1, gmax + 1), key=th)
    ups = -np.log(alpha)
    z = 1 + ups * (om / td - 1)
    y = -lambertw(-np.exp(-z), -1).real
    gs = np.log(y) / ups - 1
    c = {int(np.clip(np.floor(gs), 1, gmax)), int(np.clip(np.ceil(gs), 1, gmax))}
    return max(c, key=th)


def remove_id(lst, obj):
    for i, x in enumerate(lst):
        if x is obj:
            del lst[i]
            return True
    return False


def lognorm_int(rng, median, sigma, lo, hi):
    return int(np.clip(rng.lognormal(np.log(median), sigma), lo, hi))


class Sim:
    def __init__(self, scheme, seed, P):
        self.cfg = SCHEMES[scheme]
        self.P = P
        for k, v in P.items():
            setattr(self, k, v)
        self.ev, self.seq = [], 0
        self.rng = np.random.default_rng(seed)
        M = self.N_SERVERS
        if self.BG_LIST is not None:
            bgs = list(self.BG_LIST)
        elif self.BG_PATTERN == "alternating":
            bgs = [self.BG_LIGHT if m % 2 == 0 else self.BG_HEAVY for m in range(M)]
        else:
            bgs = [self.BG_PER_SERVER] * M
        self.srv = []
        for bg in bgs:
            base = self.A_ITER + self.B_TOK * bg + self.B_CTX * bg * self.BG_CTX / 1000
            cap = self.PI_MAX / (base + self.B_PF * self.PI_MAX)
            self.srv.append(dict(bg=bg, waiting=[], busy=False, pf_jobs=[], log=[],
                                 Z=0.0, mu=base, m2=base * base, base=base,
                                 pf_hat=cap))
        self.R = self.BACKHAUL_GBPS * 1e9 / 8
        self.bh_left, self.bh_w, self.bh_t, self.bh_ver = {}, {}, 0.0, 0
        self.horizon = M * self.CELL_TIME
        self.stats = dict(mig_started=0, mig_canceled=0, bh_bytes=0.0, switches=0,
                          ctrl_time=0.0, ctrl_calls=0, unverified=0, tokens=0)
        self.train_arrivals = []
        self.stuck = 0
        self._make_users()

    def _new_user(self, cell, plan, known, kind):
        r = self.rng
        ctx = int(np.clip(r.lognormal(np.log(self.CTX_MEDIAN), self.CTX_SIGMA),
                          200, self.CTX_MAX) * self.CTX_SCALE)
        return dict(id=len(self.users), ctx=ctx, host=cell, cell=cell, phase="src",
                    w=1.0, rng=np.random.default_rng(int(r.integers(0, 2**31))),
                    int_until=-1.0, mig=None, unsynced=0, syncing=False, carry=0,
                    pending_send=False, g_pending=0, busy=False, n_left=0, reqs=[],
                    cur=None, plan=plan, known=known, kind=kind, ptoken=0,
                    wait_start=None, sled_on=False)

    def _make_users(self):
        M, r = self.N_SERVERS, self.rng
        self.users = []
        for (d, t0, n) in self.TRAINS:
            start = 0 if d > 0 else M - 1
            cells = [start + d * j for j in range(M)]
            for j in range(1, M):
                self.train_arrivals.append((cells[j], t0 + j * self.CELL_TIME))
            for _ in range(n):
                plan = [(t0 + j * self.CELL_TIME + r.uniform(-self.HO_JITTER, self.HO_JITTER),
                         cells[j]) for j in range(1, M)]
                self.users.append(self._new_user(start, plan, True, "train"))
        for kind, n, dwell in (("car", self.N_CARS, self.CAR_DWELL),
                               ("ped", self.N_PEDS, self.PED_DWELL)):
            for _ in range(n):
                c = int(r.integers(0, M))
                d = 1 if r.random() < 0.5 else -1
                t, plan, cur = 0.0, [], c
                while True:
                    t += dwell * r.uniform(0.7, 1.3) if kind == "car" else r.exponential(dwell)
                    if t >= self.horizon:
                        break
                    if kind == "ped":
                        d = 1 if r.random() < 0.5 else -1
                    if not 0 <= cur + d < M:
                        d = -d
                    cur += d
                    plan.append((t, cur))
                self.users.append(self._new_user(c, plan, False, kind))

    def push(self, t, kind, *data):
        self.seq += 1
        heapq.heappush(self.ev, (t, self.seq, kind, data))

    def srv_term(self, m):
        s = self.srv[m]
        cv2 = max(s["m2"] / (s["mu"] ** 2) - 1.0, 0.0)
        return s["mu"] / 2 * (3 + cv2)

    def omega_at(self, u, m):
        return self.RTT_RADIO + self.RTT_BH * abs(u["cell"] - m) + self.srv_term(m)

    def batch_size(self, m):
        return self.srv[m]["bg"] + sum(1 for x in self.users if x["host"] == m and x["busy"])

    def gamma_at(self, u, m):
        if not self.cfg["sd"]:
            return 0
        if self.cfg["gamma"] == "fixed":
            return self.GAMMA_FIXED
        return gamma_star(round(self.omega_at(u, m), 4),
                          round(self.B_TOK * self.batch_size(m), 5),
                          self.ALPHA, self.T_D, self.GAMMA_MAX)

    def theta_at(self, u, m):
        om = self.omega_at(u, m)
        if not self.cfg["sd"]:
            return 1.0 / (om + self.A_ITER)
        g = self.gamma_at(u, m)
        return (1 - self.ALPHA ** (g + 1)) / (1 - self.ALPHA) / (g * self.T_D + om)

    def pf_rate(self, m):
        if self.cfg["rho"] == "grasp":
            return self.srv[m]["pf_hat"]
        base = self.srv[m]["base"]
        per_iter = self.PI_MAX if self.cfg["pf"] == "wf" else self.PF_CHUNK
        if self.cfg["guard"]:
            per_iter = min(per_iter, max(self.THETA_SLO - base, 0.0) / self.B_PF)
        return per_iter / (base + self.B_PF * per_iter)

    def n_mig(self):
        return 1 + sum(1 for x in self.users if x["mig"] is not None)

    def n_mig_to(self, m):
        return 1 + sum(1 for x in self.users if x["mig"] is not None and x["mig"]["target"] == m)

    def rho_for(self, m):
        mode = self.cfg["rho"]
        if mode == "full":
            return 1.0
        if mode == "balanced":
            c_t = self.KAPPA * 8 / (self.BACKHAUL_GBPS * 1e9)
            return self.B_PF / (c_t + self.B_PF)
        varpi = self.pf_rate(m) / self.n_mig_to(m)
        r_hat = self.R / self.n_mig()
        return r_hat / (r_hat + self.KAPPA * varpi) if varpi > 0 else 1.0

    def cohort(self, m, a):
        w = 0.5 * self.CELL_TIME
        return sum(1 for x in self.users if x["known"] and
                   any(c == m and abs(a2 - a) < w for (a2, c) in x["plan"]))

    def t_mig_hat(self, u, m, a=None):
        coh = self.cohort(m, a) if a is not None else 0
        n_bh = max(self.n_mig(), coh)
        n_pf = max(self.n_mig_to(m), coh)
        r_hat = self.R / n_bh
        varpi = max(self.pf_rate(m) / n_pf, 1e-9)
        if self.cfg["rho"] == "full":
            rho = 1.0
        elif self.cfg["rho"] == "balanced":
            rho = self.rho_for(m)
        else:
            rho = r_hat / (r_hat + self.KAPPA * varpi)
        L = u["ctx"]
        return max(rho * self.KAPPA * L / r_hat, (1 - rho) * L / varpi)

    def arrival(self, u, m, t):
        for (a, c) in u["plan"]:
            if a > t and c == m:
                return a
        return None

    def eta(self, job):
        u = job["user"]
        if job["kind"] == "sync" or u["phase"] == "wait":
            return 1.0
        mg = u["mig"]
        if mg is not None and mg["target"] != u["cell"]:
            a = self.arrival(u, mg["target"], self.now)
            if a is not None:
                t_rem = job["left"] / max(self.pf_rate(mg["target"]), 1.0)
                return float(np.clip(t_rem / max(a - self.now, 1e-3), self.ETA_MIN, 1.0))
        if u["phase"] == "soft":
            return max(1 - self.theta_at(u, u["host"]) / self.theta_at(u, u["cell"]),
                       self.ETA_MIN)
        return 1.0

    def prefill_alloc(self, m):
        s = self.srv[m]
        jobs = s["pf_jobs"]
        if not jobs:
            return []
        if self.cfg["pf"] == "fifo":
            budget, alloc = self.PF_CHUNK, []
            for job in jobs:
                if budget <= 0:
                    break
                take = min(budget, job["left"])
                alloc.append((job, take))
                budget -= take
            return alloc
        t0 = time.perf_counter()
        zt = s["Z"] * self.B_PF if self.cfg["guard"] else 0.0
        a = np.array([(self.V * j["user"]["w"] * self.eta(j) / j["left"] - zt) / self.EPS
                      for j in jobs])
        ell = np.array([j["left"] for j in jobs], dtype=float)
        f = lambda mu: np.clip(a - mu, 0.0, ell)
        if f(0.0).sum() > self.PI_MAX:
            lo, hi = 0.0, float(a.max())
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if f(mid).sum() > self.PI_MAX else (lo, mid)
            pi = f(hi)
        else:
            pi = f(0.0)
        pi = np.floor(pi + 1e-9).astype(int)
        self.stats["ctrl_time"] += time.perf_counter() - t0
        self.stats["ctrl_calls"] += 1
        return [(j, int(p)) for j, p in zip(jobs, pi) if p > 0]

    def kick(self, m, t):
        s = self.srv[m]
        if s["busy"] or (s["bg"] == 0 and not s["waiting"] and not s["pf_jobs"]):
            return
        batch, s["waiting"] = s["waiting"], []
        tok = s["bg"] + sum(r["tok"] for r in batch)
        ctx = s["bg"] * self.BG_CTX + sum(r["ctx"] for r in batch)
        alloc = self.prefill_alloc(m)
        pf = sum(x for _, x in alloc)
        dur = self.A_ITER + self.B_TOK * tok + self.B_CTX * ctx / 1000 + self.B_PF * pf
        s["busy"] = True
        s["log"].append((t, dur))
        self.push(t + dur, "iter_end", m, batch, alloc, dur)

    def iter_end(self, t, m, batch, alloc, dur):
        s = self.srv[m]
        s["busy"] = False
        s["Z"] = max(s["Z"] + dur - self.THETA_SLO, 0.0)
        s["mu"] = (1 - self.EWMA) * s["mu"] + self.EWMA * dur
        s["m2"] = (1 - self.EWMA) * s["m2"] + self.EWMA * dur * dur
        for r in batch:
            self.push(t + r["back"], "result", r)
        if alloc or s["pf_jobs"]:
            granted = sum(x for _, x in alloc) / dur
            s["pf_hat"] = (1 - self.EWMA) * s["pf_hat"] + self.EWMA * granted
        for job, take in alloc:
            if job.get("dead"):
                continue
            job["left"] -= take
            if job["left"] <= 0:
                remove_id(s["pf_jobs"], job)
                self.job_done(t, job)
        if self.cfg["bh"] == "weighted" and self.bh_left and s["pf_jobs"]:
            self.bh_update(t)
            for k in self.bh_left:
                u = self.users[k]
                self.bh_w[k] = u["w"] * self.eta(dict(user=u, kind="mig", left=1))
            self.bh_schedule(t)
        self.kick(m, t)

    def rates(self):
        tot = sum(self.bh_w[k] for k in self.bh_left)
        return {k: self.R * self.bh_w[k] / tot for k in self.bh_left}

    def bh_update(self, t):
        if self.bh_left:
            rt = self.rates()
            for k in self.bh_left:
                self.bh_left[k] -= rt[k] * (t - self.bh_t)
        self.bh_t = t

    def bh_schedule(self, t):
        self.bh_ver += 1
        if self.bh_left:
            rt = self.rates()
            dt = min(max(0.0, v) / rt[k] for k, v in self.bh_left.items())
            self.push(t + dt, "bh_done", self.bh_ver)

    def bh_done(self, t, ver):
        if ver != self.bh_ver:
            return
        self.bh_update(t)
        for k in [k for k, v in self.bh_left.items() if v <= 1e-3]:
            del self.bh_left[k]
            del self.bh_w[k]
            u = self.users[k]
            if u["mig"] is not None:
                u["mig"]["tx_done"] = True
                self.check_mig(t, u)
        self.bh_schedule(t)

    def cancel_mig(self, t, u):
        if u["mig"] is None:
            return
        self.stats["mig_canceled"] += 1
        self.bh_update(t)
        if u["id"] in self.bh_left:
            del self.bh_left[u["id"]]
            del self.bh_w[u["id"]]
        for s in self.srv:
            for j in [j for j in s["pf_jobs"] if j["user"] is u]:
                j["dead"] = True
                remove_id(s["pf_jobs"], j)
        u["mig"], u["syncing"] = None, False
        self.bh_schedule(t)

    def start_mig(self, t, u, target):
        rho = self.rho_for(target)
        self.stats["mig_started"] += 1
        u["mig"] = dict(target=target, tx_done=rho <= 0, pf_done=False, ready=False)
        u["unsynced"] = 0
        self.bh_update(t)
        if rho > 0:
            b = rho * u["ctx"] * self.KAPPA
            self.bh_left[u["id"]] = b
            self.bh_w[u["id"]] = u["w"]
            self.stats["bh_bytes"] += b
        pf = int(round((1 - rho) * u["ctx"]))
        if pf > 0:
            self.srv[target]["pf_jobs"].append(dict(user=u, left=pf, kind="mig"))
        else:
            u["mig"]["pf_done"] = True
        self.bh_schedule(t)
        self.check_mig(t, u)
        self.kick(target, t)

    def future_cells(self, u, t):
        return [c for (a, c) in u["plan"] if a > t]

    def plan_next(self, t, u):
        if self.cfg["predict"] == "none" or not u["known"] or u["mig"] is not None:
            return
        t0 = time.perf_counter()
        fut = [(a, c) for (a, c) in u["plan"] if a > t]
        if not fut:
            return
        cand = []
        for i, (a, c) in enumerate(fut):
            dep = fut[i + 1][0] if i + 1 < len(fut) else self.horizon
            cand.append((a, c, dep))
        if self.cfg["predict"] == "next":
            a, c, dep = cand[0]
        else:
            choice = None
            for (a, c, dep) in cand:
                if t + self.t_mig_hat(u, c, a) + self.MARGIN <= dep - self.MIN_STAY:
                    choice = (a, c, dep)
                    break
            a, c, dep = choice if choice else cand[-1]
        start = max(t, a - self.t_mig_hat(u, c, a) - self.MARGIN)
        u["ptoken"] += 1
        self.push(start, "premig", u, c, u["ptoken"])
        self.stats["ctrl_time"] += time.perf_counter() - t0
        self.stats["ctrl_calls"] += 1

    def premig(self, t, u, target, tok):
        if tok != u["ptoken"] or u["mig"] is not None or u["host"] == target:
            return
        if target not in self.future_cells(u, t) and target != u["cell"]:
            return
        self.start_mig(t, u, target)

    def handover(self, t, u, new_cell):
        u["cell"] = new_cell
        u["int_until"] = t + self.T_INT
        mg = u["mig"]
        keep = (mg is not None and self.cfg["predict"] != "none" and u["known"] and
                (mg["target"] == new_cell or mg["target"] in self.future_cells(u, t)))
        if not keep:
            self.cancel_mig(t, u)
        if u["host"] == new_cell:
            u["phase"] = "src"
            u["wait_start"] = None
            if u["pending_send"]:
                u["pending_send"] = False
                self.push(t, "send", u, u["g_pending"])
            self.plan_next(t, u)
            return
        if self.cfg["soft"]:
            u["phase"] = "soft"
            if u["mig"] is None:
                if self.cfg["predict"] != "none" and u["known"]:
                    self.plan_next(t, u)
                    if u["mig"] is None and not self.future_cells(u, t):
                        self.start_mig(t, u, new_cell)
                else:
                    self.start_mig(t, u, new_cell)
            elif u["mig"]["ready"] and not u["busy"]:
                self.maybe_switch(t, u)
        else:
            if u["mig"] is not None and u["mig"]["target"] == new_cell and u["mig"]["ready"]:
                self.do_switch(t, u)
                self.plan_next(t, u)
                return
            if u["mig"] is None or u["mig"]["target"] != new_cell:
                self.cancel_mig(t, u)
                self.start_mig(t, u, new_cell)
            if u["mig"] is not None:
                u["phase"] = "wait"
                u["wait_start"] = t

    def job_done(self, t, job):
        u = job["user"]
        if u["mig"] is None:
            return
        if job["kind"] == "mig":
            u["mig"]["pf_done"] = True
            self.check_mig(t, u)
        else:
            u["syncing"] = False
            if not u["busy"]:
                self.maybe_switch(t, u)

    def check_mig(self, t, u):
        mg = u["mig"]
        if mg is None or mg["ready"] or not (mg["tx_done"] and mg["pf_done"]):
            return
        mg["ready"] = True
        if u["phase"] == "wait" and mg["target"] == u["cell"]:
            self.do_switch(t, u)
            if u["pending_send"]:
                u["pending_send"] = False
                self.push(t, "send", u, u["g_pending"])
            self.plan_next(t, u)
        elif not u["busy"]:
            self.maybe_switch(t, u)

    def do_switch(self, t, u):
        u["host"] = u["mig"]["target"]
        u["phase"] = "src" if u["host"] == u["cell"] else "soft"
        u["carry"] += u["unsynced"]
        u["unsynced"] = 0
        u["mig"] = None
        u["syncing"] = False
        u["wait_start"] = None
        self.stats["switches"] += 1

    def want_switch(self, u):
        if self.cfg["switch"] == "asap":
            return u["mig"]["target"] == u["cell"] or u["host"] != u["cell"]
        t0 = time.perf_counter()
        h, c = u["host"], u["mig"]["target"]
        g = max(self.gamma_at(u, h), 0)
        d = self.B_TOK * (g + 1) + self.B_CTX * u["ctx"] / 1000
        val = (self.V * u["w"] * (self.theta_at(u, c) - self.theta_at(u, h))
               + self.srv[h]["Z"] * d - self.srv[c]["Z"] * d)
        self.stats["ctrl_time"] += time.perf_counter() - t0
        self.stats["ctrl_calls"] += 1
        return val >= 0

    def maybe_switch(self, t, u):
        mg = u["mig"]
        if u["phase"] == "wait" or mg is None or not mg["ready"] or u["syncing"]:
            return
        if u["unsynced"] > self.SYNC_THRESH:
            self.srv[mg["target"]]["pf_jobs"].append(dict(user=u, left=u["unsynced"],
                                                          kind="sync"))
            u["unsynced"], u["syncing"] = 0, True
            self.kick(mg["target"], t)
        elif self.want_switch(u):
            self.do_switch(t, u)
            self.plan_next(t, u)

    def lengths(self, r):
        if self.TRACE is not None:
            p, o = self.TRACE[int(r.integers(0, len(self.TRACE)))]
            return int(p), int(o)
        return (lognorm_int(r, self.PROMPT_MEDIAN, self.PROMPT_SIGMA, 5, self.PROMPT_MAX),
                lognorm_int(r, self.OUT_MEDIAN, self.OUT_SIGMA, 10, self.OUT_MAX))

    def new_request(self, t, u):
        if t > self.horizon:
            return
        p, o = self.lengths(u["rng"])
        u["ctx"] += p
        u["carry"] += p
        if u["mig"] is not None and u["phase"] != "wait":
            u["unsynced"] += p
        u["busy"] = True
        u["n_left"] = o
        u["cur"] = dict(start=t, commits=[], unver=0, n=o)
        self.maybe_switch(t, u)
        self.ready(t, u)

    def finish_request(self, t, u):
        r = u["cur"]
        r["end"] = t
        u["reqs"].append(r)
        u["busy"] = False
        self.maybe_switch(t, u)
        self.push(t + u["rng"].exponential(self.THINK_MEAN), "request", u)

    def ready(self, t, u):
        if u["n_left"] <= 0:
            self.finish_request(t, u)
            return
        m = u["host"] if u["phase"] != "wait" else u["mig"]["target"]
        g = self.gamma_at(u, m)
        self.push(t + g * self.T_D, "send", u, g)

    def send(self, t, u, g):
        if t < u["int_until"]:
            self.push(u["int_until"], "send", u, g)
            return
        if u["phase"] == "wait":
            u["pending_send"], u["g_pending"] = True, g
            if self.cfg["sled"] and not u["sled_on"]:
                u["sled_on"] = True
                self.push(max(t, u["wait_start"] + self.SLED_TIMEOUT), "sled", u)
            return
        m = u["host"]
        rtt = self.RTT_RADIO + self.RTT_BH * abs(u["cell"] - m)
        tok = ((g + 1) if self.cfg["sd"] else 1) + u["carry"]
        u["carry"] = 0
        self.push(t + rtt / 2, "arrive", m, dict(user=u, g=g, tok=tok, ctx=u["ctx"],
                                                  back=rtt / 2))

    def sled_tick(self, t, u):
        if u["phase"] != "wait" or not u["busy"]:
            u["sled_on"] = False
            return
        k = min(self.GAMMA_FIXED, u["n_left"])
        u["n_left"] -= k
        u["ctx"] += k
        u["carry"] += k
        u["cur"]["commits"].append(t)
        u["cur"]["unver"] += k
        if u["n_left"] <= 0:
            u["pending_send"] = False
            u["sled_on"] = False
            self.finish_request(t, u)
            return
        self.push(t + self.GAMMA_FIXED * self.T_D, "sled", u)

    def result(self, t, r):
        u = r["user"]
        if t < u["int_until"]:
            self.push(u["int_until"], "result", r)
            return
        if not u["busy"]:
            return
        if self.cfg["sd"]:
            acc = 0
            while acc < r["g"] and u["rng"].random() < self.ALPHA:
                acc += 1
            k = acc + 1
        else:
            k = 1
        k = min(k, u["n_left"])
        u["n_left"] -= k
        u["ctx"] += k
        u["cur"]["commits"].append(t)
        if u["phase"] == "wait":
            u["carry"] += k
        elif u["mig"] is not None:
            u["unsynced"] += k
        self.maybe_switch(t, u)
        self.ready(t, u)

    def run(self):
        for u in self.users:
            self.push(float(u["rng"].uniform(0, 2.0)), "request", u)
            for (th, c) in u["plan"]:
                self.push(th, "ho", u, c)
            self.plan_next(0.0, u)
        for m in range(len(self.srv)):
            self.kick(m, 0.0)
        while self.ev:
            t, _, kind, data = heapq.heappop(self.ev)
            self.now = t
            if t > self.horizon and not any(u["busy"] for u in self.users):
                break
            if t > self.horizon + 900:
                self.stuck = sum(1 for u in self.users if u["busy"])
                break
            if kind == "iter_end":
                self.iter_end(t, *data)
            elif kind == "arrive":
                m, r = data
                self.srv[m]["waiting"].append(r)
                self.kick(m, t)
            elif kind == "result":
                self.result(t, *data)
            elif kind == "send":
                self.send(t, *data)
            elif kind == "request":
                self.new_request(t, *data)
            elif kind == "ho":
                self.handover(t, *data)
            elif kind == "bh_done":
                self.bh_done(t, *data)
            elif kind == "premig":
                self.premig(t, *data)
            elif kind == "sled":
                self.sled_tick(t, *data)
        return self

    def metrics(self):
        resp, resp_ho, stall, stall_ho, unver, tok = [], [], [], [], 0, 0
        by_kind = {}
        for u in self.users:
            hos = [a for a, _ in u["plan"]]
            for r in u["reqs"]:
                times = [r["start"]] + r["commits"]
                ms = float(np.max(np.diff(times))) if len(times) > 1 else 0.0
                rt = r["end"] - r["start"]
                resp.append(rt)
                stall.append(ms)
                unver += r["unver"]
                tok += r["n"]
                if any(r["start"] <= h <= r["end"] for h in hos):
                    resp_ho.append(rt)
                    stall_ho.append(ms)
                    by_kind.setdefault(u["kind"], []).append(rt)
        burst, burst_it = [], []
        for (m, a) in self.train_arrivals:
            d = [x for (ts, x) in self.srv[m]["log"]
                 if a - self.HO_JITTER <= ts < a + self.BURST_WIN]
            if d:
                burst.append(np.mean(d))
                burst_it.extend(d)
        allit = np.array([x for s in self.srv for (ts, x) in s["log"] if ts <= self.horizon])
        return dict(
            resp=np.mean(resp), resp_ho=np.mean(resp_ho) if resp_ho else np.nan,
            resp_ho_p95=np.percentile(resp_ho, 95) if resp_ho else np.nan,
            resp_train=np.mean(by_kind.get("train", [np.nan])),
            stall_ho=np.mean(stall_ho) if stall_ho else np.nan,
            stall_p95=np.percentile(stall, 95),
            tpot_burst=np.mean(burst) if burst else np.nan,
            tpot_burst_p95=np.percentile(burst_it, 95) if burst_it else np.nan,
            tpot_mean=allit.mean(),
            slo_viol_burst=float(np.mean(np.array(burst_it) > self.THETA_SLO)) if burst_it else np.nan,
            unverified_pct=100.0 * unver / max(tok, 1),
            mig_started=self.stats["mig_started"], mig_canceled=self.stats["mig_canceled"],
            backhaul_GB=self.stats["bh_bytes"] / 1e9, switches=self.stats["switches"],
            ctrl_us=1e6 * self.stats["ctrl_time"] / max(self.stats["ctrl_calls"], 1),
            n_requests=len(resp), theta_slo_ms=1000 * self.THETA_SLO, stuck=self.stuck)


def run_one(task):
    scheme, seed, overrides = task
    P = make_params(overrides)
    t0 = time.perf_counter()
    m = Sim(scheme, seed, P).run().metrics()
    m["wall_s"] = time.perf_counter() - t0
    return m
