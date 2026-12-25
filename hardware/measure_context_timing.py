"""GRASP context-dependent local timing measurements.
Run once in Spyder, F5. Standard library only, installed Ollama models only.
"""
import csv
import json
import math
import platform
import random
import statistics as st
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler
from zipfile import ZipFile, ZIP_DEFLATED

import os
ROOT = Path(os.environ.get("GRASP_HARDWARE_RESULTS", str(Path(__file__).resolve().parents[1] / "runs" / "hardware")))
ROOT.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:11434"
SEED = 23711
REPEATS = 4
OUTPUT_TOKENS = 32
# configuration label, installed model, allocated context, nominal input words
PROFILES = [
    ("3b_ctx4096", "qwen2.5:3b", 4096, (128, 512, 1024, 2048, 3072)),
    ("7b_ctx1024", "qwen2.5:7b", 1024, (128, 384, 768)),
    ("7b_ctx2048", "qwen2.5:7b", 2048, (128, 512, 1024, 1536)),
]
WORDS = ("river forest mountain blue green red white black cloud road train water "
         "stone grass light night day moon sun star house bridge book chair table "
         "window garden wind rain snow bird tree field lake town city map paper "
         "clock glass sand hill path street door sky").split()

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

OPENER = build_opener(ProxyHandler({}), NoRedirect())

def api(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request(BASE + path, data=data,
                  headers={"Content-Type": "application/json"} if data is not None else {})
    with OPENER.open(req, timeout=600) as response:
        obj = json.load(response)
    if "error" in obj:
        raise RuntimeError(obj["error"])
    return obj

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

def command(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=20, errors="replace")
        return {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except Exception as exc:
        return {"error": str(exc)}

def make_prompt(words, seed):
    rng = random.Random(seed)
    # Unique leading text reduces prefix-cache reuse; no external data.
    return (" ".join(rng.sample(WORDS, 8)) + "\n" +
            " ".join(rng.choice(WORDS) for _ in range(words)) +
            "\nContinue this list with many more common English words:\n")

def generate(name, ctx, prompt, seed, predict=OUTPUT_TOKENS):
    start = time.perf_counter()
    res = api("/api/generate", dict(model=name, prompt=prompt, raw=True, stream=False,
              keep_alive="5m", options=dict(num_ctx=ctx, num_batch=256, num_predict=predict,
              temperature=0, seed=seed)))
    if not res.get("done"):
        raise RuntimeError("Generation did not complete")
    return res, 1000*(time.perf_counter()-start)

def running(name):
    rows = api("/api/ps").get("models", [])
    return next((r for r in rows if name in (r.get("name"), r.get("model"))), {})

def parse(profile, name, ctx, words, rep, res, wall, ps, info):
    p = int(res.get("prompt_eval_count", 0) or 0)
    d = int(res.get("eval_count", 0) or 0)
    pf = float(res.get("prompt_eval_duration", 0) or 0)/1e6
    dec = float(res.get("eval_duration", 0) or 0)/1e6
    size, vram = ps.get("size"), ps.get("size_vram")
    frac = vram/size if isinstance(size,(int,float)) and size>0 and isinstance(vram,(int,float)) else None
    active_ctx = ps.get("context_length")
    # Keep every measurement. A short decode, context mismatch or likely
    # truncation is flagged and excluded from the separate fit, not erased.
    reasons=[]
    if p <= 0 or pf <= 0 or d != OUTPUT_TOKENS or dec <= 0:
        reasons.append("incomplete_timing_or_output")
    if p+d > ctx or p < words:
        reasons.append("possible_truncation_or_prefix_reuse")
    if isinstance(active_ctx,int) and active_ctx != ctx:
        reasons.append("reported_context_mismatch")
    if frac is None:
        reasons.append("missing_residency")
    detail=info.get("details",{})
    return dict(profile=profile, model=name, digest=info.get("digest",""),
        parameter_size=detail.get("parameter_size",""), quantization=detail.get("quantization_level",""),
        requested_context=ctx, reported_context=active_ctx, nominal_words=words, replicate=rep,
        prompt_eval_tokens=p, generated_eval_tokens=d, prefill_ms=pf, eval_ms=dec,
        decode_ms_per_token=dec/d if d>0 else None,
        prefill_ms_per_token=pf/p if p>0 else None, wall_ms=wall,
        load_ms=float(res.get("load_duration",0) or 0)/1e6,
        done_reason=res.get("done_reason",""), memory_bytes=size, vram_bytes=vram,
        reported_vram_fraction=frac, residency=("unknown" if frac is None else
        "all_reported_allocation_in_vram" if frac>=0.999 else "partial_vram"),
        status="ok" if not reasons else ";".join(reasons))

def summarize(raw):
    groups={}
    for r in raw:
        groups.setdefault((r["profile"],r["nominal_words"],r["residency"]),[]).append(r)
    out=[]
    for (profile,words,residency), rr in sorted(groups.items()):
        valid=[x for x in rr if x["status"]=="ok"]
        def med(k):
            a=[r[k] for r in valid if r[k] is not None]
            return st.median(a) if a else None
        out.append(dict(profile=profile,nominal_words=words,residency=residency,
                        n_total=len(rr),n_valid=len(valid),median_prompt_tokens=med("prompt_eval_tokens"),
                        median_prefill_ms=med("prefill_ms"),median_decode_ms_per_token=med("decode_ms_per_token"),
                        median_reported_vram_fraction=med("reported_vram_fraction")))
    return out

def linear(x,y):
    mx,my=st.mean(x),st.mean(y)
    denom=sum((v-mx)**2 for v in x)
    if denom<=0:
        raise ValueError("No variation in actual input length")
    b=sum((a-mx)*(c-my) for a,c in zip(x,y))/denom
    return my-b*mx,b

def fits(summary):
    """Leave-one-input-length-out; never mix different allocated contexts or
    GPU residency classes. Descriptive proxy, not a fit of Eq. 9 jointly."""
    rows=[]; predictions=[]
    groups={}
    for r in summary:
        if r["n_valid"]>=2:
            groups.setdefault((r["profile"],r["residency"]),[]).append(r)
    for (profile,residency),rr in sorted(groups.items()):
        if len(rr)<3:
            continue
        for outcome,scale in (("median_prefill_ms",1),("median_decode_ms_per_token",1000)):
            x=[r["median_prompt_tokens"]/scale for r in rr]
            y=[r[outcome] for r in rr]
            a,b=linear(x,y)
            errs=[]
            for i,r in enumerate(rr):
                aa,bb=linear(x[:i]+x[i+1:],y[:i]+y[i+1:])
                pred=aa+bb*x[i]
                err=pred-y[i]
                errs.append(err)
                predictions.append(dict(profile=profile,residency=residency,outcome=outcome,
                         heldout_nominal_words=r["nominal_words"],actual_prompt_tokens=r["median_prompt_tokens"],
                         measured_ms=y[i],predicted_ms=pred,absolute_error_ms=abs(err),
                         absolute_pct_error=100*abs(err)/y[i]))
            rows.append(dict(profile=profile,residency=residency,outcome=outcome,n_lengths=len(rr),
                        fitted_intercept_ms=a,slope_ms_per_token_or_1k_context=b,
                        slope_unit="ms/token" if scale==1 else "ms/1000_prompt_tokens",
                        loo_MAE_ms=st.mean(abs(e) for e in errs),
                        loo_RMSE_ms=math.sqrt(st.mean(e*e for e in errs)),
                        loo_MAPE_pct=st.mean(100*abs(e)/v for e,v in zip(errs,y))))
    return rows,predictions

def run(out):
    models=api("/api/tags").get("models",[])
    inventory={m.get("name") or m.get("model"):m for m in models}
    selected=[p for p in PROFILES if p[1] in inventory]
    if not selected:
        raise RuntimeError("Neither configured model is installed. No models will be downloaded.")
    try:
        version=api("/api/version")
    except Exception:
        version={}
    metadata=dict(status="running",platform=platform.platform(),python=sys.version,ollama_version=version,
        profiles=PROFILES,selected=selected,model_inventory={p[1]:inventory[p[1]] for p in selected},
        gpu=command(["nvidia-smi","--query-gpu=name,memory.total,memory.free,driver_version","--format=csv"]),
        seed=SEED,repeats=REPEATS,output_tokens=OUTPUT_TOKENS,
        scope="Single-request reported Ollama timings; no direct verification, mixed batching or 70B measurement. VRAM fraction is allocation, not fraction of computation.")
    write_json(out/"metadata.json",metadata)
    raw=[]; errors=[]; pslog=[]; k=0
    total=sum(len(p[3])*REPEATS for p in selected)
    for label,name,ctx,lengths in selected:
        print("\nProfile:",label,"|",name,"| context",ctx,flush=True)
        try:
            # Warm the requested context; no pulls, no model changes.
            generate(name,ctx,make_prompt(48,SEED+ctx),SEED+ctx,8)
            pslog.append(dict(profile=label,phase="warmup",running=running(name),
                              ollama_ps=command(["ollama","ps"])))
        except Exception as e:
            errors.append(dict(profile=label,nominal_words=0,replicate=-1,error=str(e)))
            k+=len(lengths)*REPEATS
            write_csv(out/"errors.csv",errors)
            print("Warmup failed:",e,flush=True)
            continue
        order=[(w,r) for w in lengths for r in range(REPEATS)]
        random.Random(SEED+ctx).shuffle(order)
        for w,r in order:
            k+=1
            seed=SEED+ctx*10000+w*10+r
            print(f"[{k}/{total}] {label} words={w} repeat={r+1}/{REPEATS}",flush=True)
            try:
                result,wall=generate(name,ctx,make_prompt(w,seed),seed)
                ps=running(name)
                row=parse(label,name,ctx,w,r,result,wall,ps,inventory[name])
                raw.append(row)
                pslog.append(dict(profile=label,phase="measure",words=w,replicate=r,running=ps))
                print("  tokens:",row["prompt_eval_tokens"],"prefill ms:",round(row["prefill_ms"],2),
                      "decode ms/token:",round(row["decode_ms_per_token"] or 0,3),
                      "VRAM fraction:",row["reported_vram_fraction"],row["status"],flush=True)
            except Exception as e:
                errors.append(dict(profile=label,nominal_words=w,replicate=r,error=str(e)))
                print("  failed:",e,flush=True)
            write_csv(out/"raw.csv",raw)
            write_csv(out/"errors.csv",errors)
            write_json(out/"residency_log.json",pslog)
        pslog.append(dict(profile=label,phase="end",ollama_ps=command(["ollama","ps"])))
        # Only unload the benchmark's own model so next context allocation is
        # not silently reusing the previous runner. No other model is touched.
        try:
            api("/api/generate",dict(model=name,keep_alive=0))
        except Exception as e:
            pslog.append(dict(profile=label,phase="unload",error=str(e)))
        write_json(out/"residency_log.json",pslog)
    summary=summarize(raw)
    fit,pred=fits(summary)
    write_csv(out/"summary.csv",summary)
    write_csv(out/"proxy_fits.csv",fit)
    write_csv(out/"heldout_predictions.csv",pred)
    metadata.update(status="complete" if len(raw)==total and all(r["status"]=="ok" for r in raw) and not errors else "partial",
        scheduled=total,collected=len(raw),valid=sum(r["status"]=="ok" for r in raw),errors=len(errors),
        proxy_fit_count=len(fit))
    write_json(out/"metadata.json",metadata)
    print("Measurements:",metadata["valid"],"/",total,flush=True)
    return metadata["status"]

def self_test():
    rr=[]
    for i,w in enumerate((128,384,768)):
        for r in range(2):
            row=parse("test","local",1024,w,r,dict(prompt_eval_count=w+16,eval_count=32,
                prompt_eval_duration=(10+(w+16)*0.2)*1e6,eval_duration=(8+(w+16)*0.0001)*32*1e6),
                100,dict(size=100,size_vram=100,context_length=1024),{})
            assert row["status"]=="ok"
            rr.append(row)
    result,pred=fits(summarize(rr))
    assert len(result)==2 and len(pred)==6
    assert max(r["loo_MAPE_pct"] for r in result)<1e-8
    test=parse("test","local",1024,128,0,dict(prompt_eval_count=144,eval_count=2),
               100,dict(size=100,size_vram=80,context_length=2048),{})
    assert test["status"]!="ok" and test["residency"]=="partial_vram"
    print("PASS: synthetic timing units, residency, exclusion flags, held-out fit. No GPU data.")

def main():
    if "--self-test" in sys.argv:
        self_test()
        return
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out=ROOT/f"context_timing_{stamp}"
    out.mkdir()
    status="failed"
    try:
        status=run(out)
    except Exception:
        msg=traceback.format_exc()
        (out/"error.txt").write_text(msg,encoding="utf-8")
        print(msg,flush=True)
    finally:
        zpath=ROOT/f"GRASP_Context_Timing_{stamp}.zip"
        with ZipFile(zpath,"w",ZIP_DEFLATED) as z:
            for p in sorted(out.iterdir()):
                if p.is_file():
                    z.write(p,p.name)
        print("\nStatus:",status,"\nResults archive:",zpath,flush=True)

if __name__=="__main__":
    main()
