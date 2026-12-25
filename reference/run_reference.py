import os
import sys
import csv
import json
import time
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reference_model as core

N_SEEDS       = 10
N_WORKERS     = int(os.environ.get("GRASP_WORKERS", "4"))
QUICK         = False
SKIP_EXISTING = True
OUT_DIR       = os.path.join(os.environ.get("GRASP_RESULTS", os.path.join(os.path.dirname(__file__), "..", "runs")), "reference")
BASE_OVERRIDES = {}

RUN = dict(
    main=True,
    ablation=True,
    tradeoff=False,
    scale=False,
    speed=False,
    alpha=False,
    backhaul=False,
    rtt=False,
    context=False,
    hetero=False,
    V=False,
    model70b=False,
    servers=False,
    timeline=False,
    overhead=False,
    asym=False,
)

MAIN = ["HardHO-AD", "ctHO-SD", "SLED-SD", "Pallas-SD", "SoftHO-SD", "GRASP"]
SWEEP = ["ctHO-SD", "Pallas-SD", "SoftHO-SD", "GRASP"]
ABL = ["GRASP", "w/o route prediction", "w/o lookahead", "w/o soft handover", "w/o SLO guard",
       "w/o adaptive draft length", "w/o switch rule", "w/o benefit-weighted backhaul"]
COL = {"HardHO-AD": "#9e9e9e", "ctHO-SD": "#e6a23c", "SLED-SD": "#8e44ad",
       "Pallas-SD": "#27ae60", "SoftHO-SD": "#2a6fdb", "GRASP": "#c0392b"}
MARK = {"HardHO-AD": "v", "ctHO-SD": "s", "SLED-SD": "D", "Pallas-SD": "^",
        "SoftHO-SD": "o", "GRASP": "*"}
METRICS = ["resp", "resp_ho", "resp_ho_p95", "resp_train", "stall_ho", "stall_p95",
           "tpot_burst", "tpot_burst_p95", "tpot_mean", "slo_viol_burst",
           "unverified_pct", "mig_started", "mig_canceled", "backhaul_GB", "switches",
           "ctrl_us", "n_requests", "theta_slo_ms", "stuck", "wall_s"]
LABEL = {"resp_ho": "Response time of requests\ncrossing a handover (s)",
         "stall_ho": "Longest stall of requests\ncrossing a handover (s)",
         "tpot_burst": "Static users' TPOT after the\ntrain enters a cell (ms)",
         "unverified_pct": "Unverified (lossy) tokens (%)",
         "backhaul_GB": "Backhaul traffic (GB)",
         "mig_canceled": "Cancelled migrations"}
SCALE = {"tpot_burst": 1000, "tpot_burst_p95": 1000, "tpot_mean": 1000}

if QUICK:
    N_SEEDS = 3
try:
    from scipy.stats import t as student_t
    TQ = lambda n: float(student_t.ppf(0.975, n - 1)) if n > 1 else 0.0
except ImportError:
    TQ = lambda n: 1.96 if n > 1 else 0.0

os.makedirs(OUT_DIR, exist_ok=True)
LOG = open(os.path.join(OUT_DIR, "log.txt"), "a", encoding="utf-8")


def say(msg=""):
    print(msg, flush=True)
    LOG.write(msg + "\n")
    LOG.flush()


def execute(tasks, name):
    t0 = time.time()
    results = None
    if N_WORKERS > 1:
        try:
            from concurrent.futures import ProcessPoolExecutor
            results = [None] * len(tasks)
            with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
                futs = {ex.submit(core.run_one, tk): i for i, tk in enumerate(tasks)}
                done = 0
                from concurrent.futures import as_completed
                for f in as_completed(futs):
                    results[futs[f]] = f.result()
                    done += 1
                    if done % max(1, len(tasks) // 10) == 0 or done == len(tasks):
                        el = time.time() - t0
                        print(f"   [{name}] {done}/{len(tasks)} runs, "
                              f"{el:.0f}s elapsed, ~{el / done * (len(tasks) - done):.0f}s left",
                              flush=True)
        except Exception as e:
            say(f"   parallel execution failed ({type(e).__name__}: {e}); running serially")
            results = None
    if results is None:
        results = []
        for i, tk in enumerate(tasks):
            results.append(core.run_one(tk))
            if (i + 1) % max(1, len(tasks) // 10) == 0:
                el = time.time() - t0
                print(f"   [{name}] {i + 1}/{len(tasks)} runs, {el:.0f}s elapsed", flush=True)
    return results


def ov(**kw):
    d = dict(BASE_OVERRIDES)
    d.update(kw)
    return d


def experiment(name, points, schemes, title):
    raw_path = os.path.join(OUT_DIR, f"raw_{name}.csv")
    if SKIP_EXISTING and os.path.exists(raw_path):
        say(f"\n[{name}] found {raw_path} - skipped (delete it to recompute)")
        return load_summary(name)
    say(f"\n=== {title} ===")
    tasks, keys = [], []
    for (xl, xv, o) in points:
        for sc in schemes:
            for s in range(N_SEEDS):
                tasks.append((sc, s, o))
                keys.append((xl, xv, sc, s))
    res = execute(tasks, name)
    with open(raw_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "x_name", "x_value", "scheme", "seed"] + METRICS)
        for (xl, xv, sc, s), m in zip(keys, res):
            w.writerow([name, xl, xv, sc, s] + [m[k] for k in METRICS])
    summ = summarize(name, keys, res)
    print_table(summ, title)
    return summ


def summarize(name, keys, res):
    groups = {}
    for (xl, xv, sc, s), m in zip(keys, res):
        groups.setdefault((xl, xv, sc), []).append(m)
    summ = {}
    path = os.path.join(OUT_DIR, f"summary_{name}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        hdr = ["experiment", "x_name", "x_value", "scheme", "n"]
        for k in METRICS:
            hdr += [k + "_mean", k + "_ci95"]
        w.writerow(hdr)
        for (xl, xv, sc), ms in groups.items():
            row = [name, xl, xv, sc, len(ms)]
            d = {}
            for k in METRICS:
                v = np.array([m[k] for m in ms], dtype=float)
                v = v[~np.isnan(v)]
                mean = float(v.mean()) if v.size else np.nan
                ci = float(TQ(v.size) * v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0
                d[k] = (mean, ci)
                row += [mean, ci]
            summ[(xv, sc)] = d
            w.writerow(row)
    return summ


def load_summary(name):
    path = os.path.join(OUT_DIR, f"summary_{name}.csv")
    summ = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            try:
                xv = float(r["x_value"])
            except ValueError:
                xv = r["x_value"]
            summ[(xv, r["scheme"])] = {k: (float(r[k + "_mean"]), float(r[k + "_ci95"]))
                                       for k in METRICS}
    return summ


def print_table(summ, title):
    say(f"{'x':>10s} {'scheme':16s}{'resp@HO':>14s}{'stall@HO':>14s}{'burst TPOT':>15s}"
        f"{'unverif%':>9s}{'bh GB':>8s}{'cancel':>8s}")
    for (xv, sc), d in summ.items():
        f = lambda k, s=1: f"{d[k][0]*s:7.2f}+-{d[k][1]*s:4.2f}"
        say(f"{str(xv):>10s} {sc:16s}{f('resp_ho'):>14s}{f('stall_ho'):>14s}"
            f"{f('tpot_burst', 1000):>15s}{d['unverified_pct'][0]:9.1f}"
            f"{d['backhaul_GB'][0]:8.0f}{d['mig_canceled'][0]:8.0f}")


def style(ax):
    ax.grid(alpha=0.3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"fig_{name}.png"), dpi=300)
    fig.savefig(os.path.join(OUT_DIR, f"fig_{name}.pdf"))
    plt.close(fig)


def bars(summ, schemes, metrics, name, xv=0, colors=None):
    fig, ax = plt.subplots(1, len(metrics), figsize=(4.3 * len(metrics), 4.0))
    x = np.arange(len(schemes))
    for a, k in zip(np.atleast_1d(ax), metrics):
        s = SCALE.get(k, 1)
        mu = [summ[(xv, sc)][k][0] * s for sc in schemes]
        ci = [summ[(xv, sc)][k][1] * s for sc in schemes]
        cols = colors or [COL.get(sc, "#95a5a6") for sc in schemes]
        a.bar(x, mu, yerr=ci, capsize=3, color=cols)
        if k == "tpot_burst":
            a.axhline(summ[(xv, schemes[0])]["theta_slo_ms"][0], ls="--", color="k", lw=1)
        a.set_ylabel(LABEL.get(k, k))
        a.set_xticks(x)
        a.set_xticklabels(schemes, rotation=35, ha="right", fontsize=8)
        style(a)
    save(fig, name)


def lines(summ, schemes, xs, xlabel, metrics, name, logx=False):
    fig, ax = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics), 4.0))
    for a, k in zip(np.atleast_1d(ax), metrics):
        s = SCALE.get(k, 1)
        for sc in schemes:
            mu = np.array([summ[(x, sc)][k][0] for x in xs]) * s
            ci = np.array([summ[(x, sc)][k][1] for x in xs]) * s
            a.plot(xs, mu, marker=MARK.get(sc, "o"), color=COL.get(sc), label=sc)
            a.fill_between(xs, mu - ci, mu + ci, color=COL.get(sc), alpha=0.15)
        if k == "tpot_burst":
            a.plot(xs, [summ[(x, schemes[0])]["theta_slo_ms"][0] for x in xs],
                   ls="--", color="k", lw=1, label="TPOT SLO")
        if logx:
            a.set_xscale("log")
        a.set_xlabel(xlabel)
        a.set_ylabel(LABEL.get(k, k))
        style(a)
    np.atleast_1d(ax)[0].legend(fontsize=8)
    save(fig, name)


def sweep(name, xname, xs, key, title, schemes=SWEEP, xlabel=None, logx=False, extra=None):
    if not RUN[name]:
        return
    pts = [(xname, x, ov(**{key: x}, **(extra or {}))) for x in xs]
    summ = experiment(name, pts, schemes, title)
    lines(summ, schemes, xs, xlabel or xname, ["resp_ho", "stall_ho", "tpot_burst"],
          name, logx)


if __name__ == "__main__":
    P0 = core.make_params(BASE_OVERRIDES)
    with open(os.path.join(OUT_DIR, "params.json"), "w") as f:
        json.dump({k: (v if not isinstance(v, np.ndarray) else "array") for k, v in P0.items()},
                  f, indent=2, default=str)
    say(f"\n##### GRASP evaluation started {time.ctime()} | seeds={N_SEEDS} "
        f"workers={N_WORKERS} quick={QUICK}")
    T0 = time.time()

    if RUN["main"]:
        s = experiment("main", [("default", 0, ov())], MAIN,
                       "E1 main comparison (10 servers, 2 trains x 20 + 20 cars + 20 pedestrians)")
        bars(s, MAIN, ["resp_ho", "stall_ho", "tpot_burst", "unverified_pct"], "main")

    if RUN["ablation"]:
        scen = [("default", "default", ov()),
                ("heavy", "heavy", ov(TRAINS=((+1, 0.0, 40), (-1, 0.0, 40)))),
                ("hetero", "hetero", ov(BG_PATTERN="alternating"))]
        s = experiment("ablation", scen, ABL, "E2 ablation (default / heavy / heterogeneous)")
        mets = ["resp_ho", "tpot_burst", "backhaul_GB", "mig_canceled"]
        fig, ax = plt.subplots(len(scen), len(mets), figsize=(4.3 * len(mets), 3.6 * len(scen)))
        x = np.arange(len(ABL))
        for i, (_, sv, _) in enumerate(scen):
            for j, k in enumerate(mets):
                a = ax[i][j]
                sc_ = SCALE.get(k, 1)
                a.bar(x, [s[(sv, sc)][k][0] * sc_ for sc in ABL],
                      yerr=[s[(sv, sc)][k][1] * sc_ for sc in ABL], capsize=3,
                      color=["#c0392b"] + ["#95a5a6"] * (len(ABL) - 1))
                if k == "tpot_burst":
                    a.axhline(s[(sv, "GRASP")]["theta_slo_ms"][0], ls="--", color="k", lw=1)
                a.set_title(f"{sv} scenario", fontsize=9)
                a.set_ylabel(LABEL.get(k, k), fontsize=8)
                a.set_xticks(x)
                a.set_xticklabels(ABL, rotation=40, ha="right", fontsize=7)
                style(a)
        save(fig, "ablation")

    if RUN["tradeoff"]:
        slos = [1.3, 1.5, 1.7, 2.2, 3.0] if not QUICK else [1.4, 1.7, 3.0]
        chunks = [512, 256, 128, 64] if not QUICK else [512, 128]
        pts_g = [("SLO_FACTOR", f, ov(SLO_FACTOR=f)) for f in slos]
        pts_b = [("PF_CHUNK", c, ov(PF_CHUNK=c)) for c in chunks]
        sg = experiment("tradeoff_grasp", pts_g, ["GRASP"], "E3a GRASP vs TPOT target")
        sb = experiment("tradeoff_base", pts_b, ["ctHO-SD", "Pallas-SD", "SoftHO-SD"],
                        "E3b baselines vs prefill chunk")
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for sc, summ, xs in (("ctHO-SD", sb, chunks), ("Pallas-SD", sb, chunks),
                             ("SoftHO-SD", sb, chunks), ("GRASP", sg, slos)):
            tp = [summ[(x, sc)]["tpot_burst"][0] * 1000 for x in xs]
            for a, k in zip(ax, ["resp_ho", "stall_ho"]):
                a.errorbar(tp, [summ[(x, sc)][k][0] for x in xs],
                           yerr=[summ[(x, sc)][k][1] for x in xs], marker=MARK[sc],
                           color=COL[sc], label=sc, capsize=3)
        for a, k in zip(ax, ["resp_ho", "stall_ho"]):
            a.set_xlabel("Static users' TPOT after the train enters a cell (ms)")
            a.set_ylabel(LABEL[k])
            style(a)
        ax[0].legend(fontsize=8)
        save(fig, "tradeoff")

    pax = [10, 20, 40, 60, 80] if not QUICK else [10, 40, 80]
    if RUN["scale"]:
        pts = [("passengers_per_train", n, ov(TRAINS=((+1, 0.0, n), (-1, 0.0, n)))) for n in pax]
        s = experiment("scale", pts, SWEEP, "E4 passengers per train")
        lines(s, SWEEP, pax, "Passengers per train (2 trains)",
              ["resp_ho", "stall_ho", "tpot_burst"], "scale")
    sweep("speed", "CELL_TIME", [10.0, 15.0, 25.0, 40.0, 60.0] if not QUICK else [10.0, 25.0, 60.0],
          "CELL_TIME", "E5 cell crossing time (train speed)",
          xlabel="Cell crossing time (s)  (smaller = faster train)")
    sweep("alpha", "ALPHA", [0.6, 0.7, 0.8, 0.9] if not QUICK else [0.6, 0.9], "ALPHA",
          "E6 acceptance probability", xlabel="Draft acceptance probability")
    sweep("backhaul", "BACKHAUL_GBPS", [2.5, 5.0, 10.0, 25.0, 40.0] if not QUICK else [2.5, 10.0, 40.0],
          "BACKHAUL_GBPS", "E7 backhaul capacity", xlabel="Backhaul capacity (Gbit/s)", logx=True)
    sweep("rtt", "RTT_BH", [0.01, 0.03, 0.06, 0.10] if not QUICK else [0.01, 0.10], "RTT_BH",
          "E8 backhaul RTT per hop", xlabel="Backhaul RTT per hop (s)")
    sweep("context", "CTX_SCALE", [0.5, 1.0, 2.0, 4.0] if not QUICK else [0.5, 4.0], "CTX_SCALE",
          "E9 conversation length", xlabel="Context length multiplier", logx=True)

    if RUN["hetero"]:
        sch = MAIN + ["w/o switch rule"]
        s = experiment("hetero", [("pattern", "alternating", ov(BG_PATTERN="alternating"))],
                       sch, "E10 heterogeneous static load (15/75 alternating)")
        bars(s, sch, ["resp_ho", "stall_ho", "tpot_burst"], "hetero", xv="alternating")

    if RUN["V"]:
        vs = [0.1, 0.3, 1.0, 3.0, 10.0, 100.0] if not QUICK else [0.1, 1.0, 100.0]
        s = experiment("V", [("V", v, ov(V=v)) for v in vs], ["GRASP"], "E11 Lyapunov parameter V")
        fig, a1 = plt.subplots(figsize=(6.2, 4.2))
        mu = [s[(v, "GRASP")]["resp_ho"][0] for v in vs]
        ci = [s[(v, "GRASP")]["resp_ho"][1] for v in vs]
        a1.errorbar(vs, mu, yerr=ci, marker="o", color="#c0392b", capsize=3)
        a1.set_xscale("log")
        a1.set_xlabel("Lyapunov parameter V")
        a1.set_ylabel(LABEL["resp_ho"], color="#c0392b")
        a2 = a1.twinx()
        mu = [s[(v, "GRASP")]["tpot_burst"][0] * 1000 for v in vs]
        ci = [s[(v, "GRASP")]["tpot_burst"][1] * 1000 for v in vs]
        a2.errorbar(vs, mu, yerr=ci, marker="s", color="#2a6fdb", capsize=3)
        a2.axhline(s[(vs[0], "GRASP")]["theta_slo_ms"][0], ls="--", color="#2a6fdb", lw=1)
        a2.set_ylabel(LABEL["tpot_burst"], color="#2a6fdb")
        style(a1)
        save(fig, "V")

    if RUN["model70b"]:
        s = experiment("model70b", [("model", "70B", ov(MODEL="70B"))], MAIN,
                       "E12 70B target model")
        bars(s, MAIN, ["resp_ho", "stall_ho", "tpot_burst", "unverified_pct"], "model70b",
             xv="70B")

    if RUN["servers"]:
        ms = [5, 10, 20] if not QUICK else [5, 20]
        pts = [("N_SERVERS", m, ov(N_SERVERS=m)) for m in ms]
        s = experiment("servers", pts, SWEEP, "E13 number of edge servers")
        lines(s, SWEEP, ms, "Number of edge servers", ["resp_ho", "stall_ho", "tpot_burst"],
              "servers")

    if RUN["timeline"]:
        say("\n=== E14 timeline of one run ===")
        P = core.make_params(ov())
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.2), sharey=True)
        for a, sc in zip(ax, ["ctHO-SD", "Pallas-SD", "GRASP"]):
            sim = core.Sim(sc, 0, P).run()
            for m, srv in enumerate(sim.srv):
                ts = np.array([p[0] for p in srv["log"]])
                ds = np.array([p[1] for p in srv["log"]])
                k = 25
                if len(ds) > k:
                    a.plot(ts[k - 1:], np.convolve(ds, np.ones(k) / k, "valid") * 1000, lw=0.9)
            a.axhline(P["THETA_SLO"] * 1000, color="k", ls="--", lw=1)
            a.set_title(f"{sc}: static users' TPOT on all servers", fontsize=10)
            a.set_xlabel("Time (s)")
            style(a)
        ax[0].set_ylabel("TPOT, moving average (ms)")
        save(fig, "timeline")

    if RUN["asym"]:
        two = dict(N_SERVERS=2, TRAINS=((+1, 0.0, 40),), N_CARS=0, N_PEDS=0, CELL_TIME=40.0)
        pts = [("direction", "light->heavy", ov(BG_LIST=(10, 90), **two)),
               ("direction", "heavy->light", ov(BG_LIST=(90, 10), **two))]
        sch = ["Pallas-SD", "SoftHO-SD", "GRASP", "w/o switch rule"]
        s = experiment("asym", pts, sch, "E16 two servers, asymmetric static load (10 vs 90 users)")
        mets = ["resp", "resp_ho", "tpot_burst"]
        labs = ["Response time, all requests (s)", LABEL["resp_ho"],
                "Target server: static users' TPOT\nafter the train arrives (ms)"]
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        xx = np.arange(2)
        wd = 0.2
        cols = {"Pallas-SD": COL["Pallas-SD"], "SoftHO-SD": COL["SoftHO-SD"],
                "GRASP": COL["GRASP"], "w/o switch rule": "#f1948a"}
        for a, k, lb in zip(ax, mets, labs):
            sc_ = SCALE.get(k, 1)
            for i, sc in enumerate(sch):
                a.bar(xx + (i - 1.5) * wd, [s[(d, sc)][k][0] * sc_ for d in ("light->heavy", "heavy->light")],
                      wd, yerr=[s[(d, sc)][k][1] * sc_ for d in ("light->heavy", "heavy->light")],
                      capsize=3, color=cols[sc], label=sc)
            a.set_xticks(xx)
            a.set_xticklabels(["light source -> heavy target", "heavy source -> light target"],
                              fontsize=8)
            a.set_ylabel(lb)
            style(a)
        ax[0].legend(fontsize=8)
        save(fig, "asym")

    if RUN["overhead"]:
        path = os.path.join(OUT_DIR, "summary_main.csv")
        if os.path.exists(path):
            s = load_summary("main")
            d = s[(0.0, "GRASP")] if (0.0, "GRASP") in s else s[(0, "GRASP")]
            say(f"\nE15 GRASP controller time per decision: {d['ctrl_us'][0]:.1f} "
                f"+- {d['ctrl_us'][1]:.1f} microseconds (Python; per iteration boundary)")

    say(f"\n##### finished in {(time.time() - T0) / 60:.1f} min. Results in folder: "
        f"{os.path.abspath(OUT_DIR)}")
    LOG.close()
