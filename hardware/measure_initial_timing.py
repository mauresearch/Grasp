"""GRASP: local Ollama prefill and generation timing.
Run once in Spyder (F5). Uses standard Python only; never pulls models.
"""
import csv
import json
import platform
import random
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler
from zipfile import ZipFile, ZIP_DEFLATED

MODELS = ("llama3.2:1b-instruct-fp16", "qwen2.5:1.5b", "qwen2.5:7b")
PROMPT_WORDS = (96, 256, 512, 1024)
REPEATS = 3
NUM_PREDICT = 32
NUM_CTX = 2048
NUM_BATCH = 256
SEED = 237
import os
ROOT = Path(os.environ.get("GRASP_HARDWARE_RESULTS", str(Path(__file__).resolve().parents[1] / "runs" / "hardware")))
ROOT.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:11434"
WORDS = ("river forest mountain blue green red white black cloud road train "
         "water stone grass light night day moon sun star house bridge book "
         "chair table window garden wind rain snow bird tree field lake town "
         "city map paper clock glass sand hill path street door sky").split()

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

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

def command_output(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=20,
                           errors="replace")
        return {"returncode":p.returncode,"stdout":p.stdout,"stderr":p.stderr}
    except Exception as e:
        return {"error":str(e)}

def make_prompt(n, seed):
    rng = random.Random(seed)
    # Different prefix and content for each repetition reduce prefix-cache reuse.
    prefix = " ".join(rng.sample(WORDS, 8))
    body = " ".join(rng.choice(WORDS) for _ in range(n))
    return prefix + "\n" + body + "\nContinue this list with many more common English words:\n"

def request_model(name, prompt, seed, predict=NUM_PREDICT):
    start = time.perf_counter()
    response = api("/api/generate", {
        "model": name, "prompt": prompt, "stream": False, "raw": True,
        "keep_alive": "5m",
        "options": {"num_ctx":NUM_CTX, "num_batch":NUM_BATCH,
                    "num_predict":predict, "temperature":0, "seed":seed}
    })
    wall = (time.perf_counter() - start) * 1000
    if not response.get("done"):
        raise RuntimeError("Incomplete generation response")
    return response, wall

def get_running(name):
    try:
        rows = api("/api/ps").get("models", [])
        row = next((r for r in rows if name in (r.get("name"),r.get("model"))), {})
        return row
    except Exception:
        return {}

def measure_row(name, words, rep, result, wall, ps, metadata):
    p = int(result.get("prompt_eval_count", 0) or 0)
    d = int(result.get("eval_count", 0) or 0)
    pd = float(result.get("prompt_eval_duration", 0) or 0)/1e6
    dd = float(result.get("eval_duration", 0) or 0)/1e6
    size = ps.get("size")
    vram = ps.get("size_vram")
    fraction = vram/size if isinstance(size,(float,int)) and size>0 and isinstance(vram,(float,int)) else None
    status = "ok" if p>0 and pd>0 and d>=8 and dd>0 else "inspect_short_or_missing"
    details=metadata.get("details",{})
    return dict(model=name, digest=metadata.get("digest",""),
        parameter_size=details.get("parameter_size",""), quantization=details.get("quantization_level",""),
        target_words=words, replicate=rep, actual_prompt_eval_tokens=p,
        actual_generated_eval_tokens=d, prompt_eval_ms=pd, eval_ms=dd,
        prompt_tokens_per_s=1000*p/pd if pd>0 else None,
        decode_ms_per_token=dd/d if d>0 else None,
        decode_tokens_per_s=1000*d/dd if dd>0 else None,
        wall_ms=wall, total_duration_ms=float(result.get("total_duration",0) or 0)/1e6,
        load_duration_ms=float(result.get("load_duration",0) or 0)/1e6,
        done_reason=result.get("done_reason",""), model_memory_bytes=size,
        vram_bytes=vram, vram_fraction=fraction, context_limit=ps.get("context_length"),
        status=status)

def summary(rows):
    groups={}
    for r in rows:
        groups.setdefault((r["model"],r["target_words"]),[]).append(r)
    results=[]
    for (name,words),rr in groups.items():
        valid=[x for x in rr if x["status"]=="ok"]
        def med(k):
            values=[r[k] for r in valid if r[k] is not None]
            return statistics.median(values) if values else None
        results.append(dict(model=name,target_words=words,n_total=len(rr),n_valid=len(valid),
            median_prompt_tokens=med("actual_prompt_eval_tokens"),median_output_tokens=med("actual_generated_eval_tokens"),
            median_prefill_ms=med("prompt_eval_ms"),median_decode_ms_per_token=med("decode_ms_per_token"),
            median_prompt_tokens_per_s=med("prompt_tokens_per_s"),median_decode_tokens_per_s=med("decode_tokens_per_s"),
            median_vram_fraction=med("vram_fraction")))
    return results

def run(out):
    inventory=api("/api/tags").get("models",[])
    installed={m.get("name") or m.get("model"):m for m in inventory}
    selected=[m for m in MODELS if m in installed]
    missing=[m for m in MODELS if m not in installed]
    if not selected:
        raise RuntimeError("None of the configured model names are installed. Edit MODELS using ollama list.")
    try:
        version=api("/api/version")
    except Exception:
        version={}
    meta=dict(status="running", python=sys.version,platform=platform.platform(),ollama_version=version,
              model_metadata={m:installed[m] for m in selected}, missing_models=missing,
              nvidia_smi=command_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv"]),
              requested_prompt_words=list(PROMPT_WORDS), repeats=REPEATS, generated_token_limit=NUM_PREDICT,
              num_ctx=NUM_CTX,num_batch=NUM_BATCH,base_seed=SEED,
              measurement_scope="Ollama per-request reported prompt and generation timing; no direct mixed iteration or speculative verification measurements.")
    write_json(out/"metadata.json",meta)
    print("Using installed models only:",", ".join(selected),flush=True)
    if missing:
        print("Skipping models not installed:",", ".join(missing),flush=True)
    rows=[]; errors=[]; ps_log=[]; total=len(selected)*len(PROMPT_WORDS)*REPEATS; k=0
    order=[(w,r) for w in PROMPT_WORDS for r in range(REPEATS)]
    random.Random(SEED).shuffle(order)
    for model in selected:
        print("\nWarm-up:",model,flush=True)
        try:
            request_model(model,make_prompt(48,SEED+99999),SEED+99999,predict=8)
        except Exception as exc:
            errors.append(dict(model=model,target_words=0,replicate=-1,error=str(exc)))
            write_csv(out/"errors.csv",errors)
            k+=len(order)
            print("Warm-up failed; skipping model:",exc,flush=True)
            continue
        for words,rep in order:
            k+=1
            seed=SEED+1000*words+rep
            print(f"[{k}/{total}] {model} | {words} words | rep {rep+1}/{REPEATS}",flush=True)
            try:
                result,wall=request_model(model,make_prompt(words,seed),seed)
                ps=get_running(model)
                ps_log.append({"model":model,"target_words":words,"replicate":rep,"running":ps})
                row=measure_row(model,words,rep,result,wall,ps,installed[model])
                rows.append(row)
                print("  prompt tokens:",row["actual_prompt_eval_tokens"],
                      "decode ms/token:",round(row["decode_ms_per_token"] or 0,2),
                      "VRAM fraction:",row["vram_fraction"],row["status"],flush=True)
            except Exception as exc:
                errors.append(dict(model=model,target_words=words,replicate=rep,error=str(exc)))
                print("  measurement failed:",exc,flush=True)
            write_csv(out/"raw_ollama.csv",rows)
            write_csv(out/"summary_ollama.csv",summary(rows))
            write_csv(out/"errors.csv",errors)
            write_json(out/"running_models.json",ps_log)
        write_json(out/(model.replace(":","_").replace("/","_")+"_processor.json"),
                   command_output(["ollama","ps"]))
    meta.update(status="complete" if rows and not errors and all(r["status"]=="ok" for r in rows) else "partial",
                scheduled_runs=total, collected_runs=len(rows), valid_runs=sum(r["status"]=="ok" for r in rows),
                errors=len(errors))
    write_json(out/"metadata.json",meta)
    if not rows:
        raise RuntimeError("No measured results; inspect errors.csv and metadata.json.")
    return meta["status"]

def self_test():
    result={"prompt_eval_count":200,"prompt_eval_duration":100_000_000,
            "eval_count":20,"eval_duration":400_000_000,"done":True}
    r=measure_row("test",100,0,result,500,{"size":200,"size_vram":150},{"details":{}})
    assert r["prompt_tokens_per_s"]==2000
    assert r["decode_ms_per_token"]==20
    assert r["decode_tokens_per_s"]==50
    assert r["vram_fraction"]==0.75
    assert r["status"]=="ok"
    assert summary([r])[0]["median_decode_ms_per_token"]==20
    assert make_prompt(96,1)!=make_prompt(96,2)
    print("PASS: synthetic measurement parsing, unit conversion, aggregation; no GPU data produced.")

def main():
    if "--self-test" in sys.argv:
        self_test()
        return
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out=ROOT/f"ollama_results_{stamp}"
    out.mkdir()
    status="failed"
    try:
        status=run(out)
    except Exception:
        msg=traceback.format_exc()
        (out/"error.txt").write_text(msg,encoding="utf-8")
        print(msg,flush=True)
        print("If Ollama is not running, open Ollama or run 'ollama serve' in CMD.",flush=True)
    finally:
        zip_path=ROOT/f"GRASP_Ollama_Results_{stamp}.zip"
        with ZipFile(zip_path,"w",ZIP_DEFLATED) as z:
            for p in sorted(out.iterdir()):
                if p.is_file():
                    z.write(p,p.name)
        print("\nStatus:",status,flush=True)
        print("Results archive:",zip_path,flush=True)

if __name__=="__main__":
    main()
