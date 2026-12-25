"""GRASP — matched-prefix greedy agreement probe (Ollama).
Run in Spyder with F5. No model downloads; standard library only.
This measures greedy token agreement, not the stochastic acceptance probability.
"""
import csv
import hashlib
import json
import random
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler
from zipfile import ZipFile, ZIP_DEFLATED

DRAFT = "qwen2.5:1.5b"
TARGET = "qwen2.5:7b"
GAMMA = 8
OFFSETS = (0, 8, 16, 24)
REFERENCE_TOKENS = 48
NUM_CTX = 2048
SEED = 237
import os
ROOT = Path(os.environ.get("GRASP_HARDWARE_RESULTS", str(Path(__file__).resolve().parents[1] / "runs" / "hardware")))
ROOT.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:11434"
TASKS = {
    "explanation": [
        "Explain why caching improves web server response times. Include an example and a limitation.",
        "Explain the relationship between bandwidth, delay, and throughput in packet networks. Give an example.",
        "Describe the main steps in training and testing a machine learning classifier. Explain why the steps matter."
    ],
    "reasoning": [
        "A train travels 150 km in 2 hours and then 90 km in 1.5 hours. Compute its average speed for the entire trip and explain the calculation.",
        "A store reduces a 120 dollar price by 15 percent and then adds 8 percent tax. Calculate the final price and explain each step.",
        "A server processes 40 requests per second and receives 30 requests per second. Explain utilization and how a sudden burst can affect waiting time."
    ],
    "coding": [
        "Write a Python function that returns the first index of a target in a sorted list using binary search. Include the code and explanation.",
        "Write a Python function that counts word frequencies in a list of strings using a dictionary. Explain time complexity.",
        "Write a Python function that merges two sorted lists into a sorted list without using sort. Explain the algorithm."
    ]
}
BACKGROUND = {
    "explanation": [
        "Computer systems use layered abstractions to organize computation, communication and storage. A client submits a request and receives a response after one or more services perform their work.",
        "A useful performance study separates resource utilization, latency, throughput and variability. A latency measure describes the time required to complete a specific operation.",
        "Caching retains reusable intermediate results so that repeated operations can sometimes avoid redundant work. A cache consumes storage and needs a policy for replacement and consistency.",
        "A network transports information between endpoints. Its performance depends on transmission capacity, propagation, processing delays, queueing, and the behavior of competing traffic.",
        "Learning systems use training examples to estimate parameters and validation examples to select hyperparameters. Independent test examples provide evidence about generalization.",
        "Experimental comparisons should specify the workload, resources, metrics and measurement procedure. Results can change with workload composition or the level of resource contention."
    ],
    "reasoning": [
        "Quantitative reasoning begins by identifying the quantities, their units and the relationship between them. Written calculations are easier to check when every intermediate value has a defined meaning.",
        "An average rate over several intervals is the total amount divided by the total time. An arithmetic average of rates is not always appropriate when interval lengths differ.",
        "Percentages represent ratios relative to a reference value. When a process changes a reference value in multiple steps, the percentage in a later step uses the updated amount.",
        "A capacity constraint limits the amount of work that can be processed during a time interval. Traffic intensity compares an input rate to an available processing rate.",
        "Queues form when arriving work temporarily exceeds available service. They can persist even after arrivals return to a lower rate if there is substantial unfinished work.",
        "A solution should state assumptions and preserve units. Numerical results should be rounded only after the main calculation unless a question explicitly requires a different convention."
    ],
    "coding": [
        "Programming algorithms describe a sequence of operations to solve a problem under specified assumptions. The inputs, outputs, and behavior on special cases are important parts of a function contract.",
        "A sorted collection supports searching by repeatedly restricting the candidate range. An algorithm must specify what happens when values repeat or the requested element is absent.",
        "A dictionary associates keys with values. Updating a count is a common operation when aggregating observations. The choice of representation affects memory usage and execution time.",
        "Two sorted sequences can be combined using separate positions in the sequences. An implementation should carefully handle the case where one sequence is exhausted before the other.",
        "Asymptotic complexity summarizes how computational work grows with input size. Runtime on a particular machine also depends on constant factors and memory access patterns.",
        "A clear test suite contains typical examples, empty inputs and boundary cases. Explanations should distinguish properties that follow from a stated precondition from assumptions that must be checked."
    ]
}

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

OPENER = build_opener(ProxyHandler({}), NoRedirect())

def api(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request(BASE+path, data=data,
                  headers={"Content-Type":"application/json"} if data is not None else {})
    with OPENER.open(req, timeout=600) as r:
        obj=json.load(r)
    if "error" in obj:
        raise RuntimeError(obj["error"])
    return obj

def write_json(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")

def write_csv(path, rows):
    if rows:
        with path.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)

def tokenizer_fingerprint(name):
    result=api("/api/show",{"model":name,"verbose":True})
    info=result.get("model_info",{})
    keys=("tokenizer.ggml.tokens","tokenizer.ggml.merges","tokenizer.ggml.token_type")
    data={}
    for k in keys:
        v=info.get(k)
        if isinstance(v,list) and v:
            data[k]=dict(length=len(v),sha256=hashlib.sha256(
                json.dumps(v,ensure_ascii=True,separators=(",",":")).encode()).hexdigest())
    special={k:v for k,v in info.items() if k.startswith("tokenizer.ggml.") and
             not isinstance(v,(list,dict)) and v is not None}
    return dict(arrays=data,special=special,details=result.get("details",{}))

def prompts():
    rows=[]
    for category,questions in TASKS.items():
        for j,q in enumerate(questions):
            for context in ("short","long"):
                pid=f"{category}_{j+1}_{context}"
                # Same task across short/long. Long context is controlled synthetic background.
                bg=""
                if context=="long":
                    blocks=BACKGROUND[category][:]
                    rng=random.Random(SEED+j)
                    chunks=[]
                    for rep in range(3):
                        shuffled=blocks[:];rng.shuffle(shuffled)
                        chunks.extend(shuffled)
                    bg="Background material (use only if helpful):\n"+"\n".join(chunks)+"\n\n"
                text=("<|im_start|>system\nYou are a clear and accurate assistant. "
                      "Use English and provide a detailed answer.<|im_end|>\n"
                      "<|im_start|>user\n"+bg+q+"<|im_end|>\n"
                      "<|im_start|>assistant\n")
                rows.append(dict(prompt_id=pid,category=category,context=context,prompt=text))
    return rows

def generate(name,prompt,n):
    start=time.perf_counter()
    r=api("/api/generate",{"model":name,"prompt":prompt,"raw":True,"stream":False,
        "logprobs":True,"keep_alive":"5m",
        "options":{"temperature":0,"seed":SEED,"num_predict":n,"num_ctx":NUM_CTX,
                   "repeat_penalty":1.0}})
    if not r.get("done"):
        raise RuntimeError("Incomplete generation response")
    r["wall_ms"]=1000*(time.perf_counter()-start)
    return r

def parts_from_response(r):
    # Logprob entries, not whitespace or streaming chunks, define token boundaries.
    text=r.get("response","")
    lp=r.get("logprobs")
    if not isinstance(lp,list):
        raise ValueError("This Ollama response does not expose token logprobs")
    parts=[]
    for obj in lp:
        value=obj.get("bytes")
        token=obj.get("token")
        if isinstance(value,list) and value:
            part=bytes(value)
        elif isinstance(token,str):
            part=token.encode("utf-8")
        else:
            raise ValueError("Missing token bytes and token string")
        parts.append(part)
    # Some engines include an unprinted EOS; only strip known terminal markers.
    target=text.encode("utf-8")
    while parts and parts[-1] in (b"",b"<|im_end|>",b"<|endoftext|>") and b"".join(parts)!=target:
        parts.pop()
    if any(not p for p in parts) or b"".join(parts)!=target:
        raise ValueError("Visible text does not reconstruct from reported token boundaries")
    return parts

def compare(target,draft,g):
    n=min(len(target),len(draft),g); matched=0
    while matched<n and target[matched]==draft[matched]:
        matched+=1
    mismatch=matched<n
    complete=mismatch or n==g
    tested=matched+int(mismatch)
    return dict(visible_target_tokens=len(target),visible_draft_tokens=len(draft),
        matched_prefix=matched,observed_trials=tested,observed_successes=matched,
        outcome="mismatch" if mismatch else ("all_match" if complete else "censored"),
        first_token_match=int(matched>0) if n else None,
        complete_round=complete)

def summaries(rows):
    groups={}
    for row in rows:
        if row.get("status")=="ok":
            for key in (("all","all"),(row["category"],"all"),
                        ("all",row["context"]),(row["category"],row["context"])):
                groups.setdefault(key,[]).append(row)
    summary=[]; survival=[]
    for (category,context),rr in groups.items():
        hits=sum(r["observed_successes"] for r in rr)
        trial=sum(r["observed_trials"] for r in rr)
        first=[r["first_token_match"] for r in rr if r["first_token_match"] is not None]
        complete=[r for r in rr if r["complete_round"]]
        summary.append(dict(category=category,context=context,rounds=len(rr),
            complete_rounds=len(complete),censored_rounds=len(rr)-len(complete),
            observed_successes=hits,observed_trials=trial,
            pooled_greedy_agreement=hits/trial if trial else None,
            first_token_agreement=sum(first)/len(first) if first else None,
            mean_matched_prefix_complete=sum(r["matched_prefix"] for r in complete)/len(complete) if complete else None))
        for pos in range(1,GAMMA+1):
            # At-risk positions are those actually compared before the first mismatch.
            at_risk=sum(r["observed_trials"]>=pos for r in rr)
            success=sum(r["matched_prefix"]>=pos for r in rr)
            survival.append(dict(category=category,context=context,position=pos,
                observed_at_risk=at_risk,matched=success,
                conditional_greedy_agreement=success/at_risk if at_risk else None))
    return summary,survival

def run(out):
    inventory=api("/api/tags").get("models",[])
    model_index={m.get("name") or m.get("model"):m for m in inventory}
    if not all(name in model_index for name in (DRAFT,TARGET)):
        raise RuntimeError("Both configured models must already be installed; check ollama list.")
    try:
        version=api("/api/version")
    except Exception:
        version={}
    meta=dict(status="running",ollama_version=version,seed=SEED,draft=DRAFT,target=TARGET,
        model_metadata={m:model_index[m] for m in (DRAFT,TARGET)},gamma=GAMMA,offsets=list(OFFSETS),
        reference_tokens=REFERENCE_TOKENS,num_ctx=NUM_CTX,
        scope="Exploratory greedy matched-prefix agreement. Not stochastic speculative decoding or full-distribution overlap. Synthetic paired contexts.")
    write_json(out/"metadata.json",meta)
    fps={}
    for name in (TARGET,DRAFT):
        try:
            fps[name]=tokenizer_fingerprint(name)
        except Exception as exc:
            fps[name]={"error":str(exc)}
    arrays=[fps[name].get("arrays",{}) for name in (TARGET,DRAFT)]
    vocab_match=(arrays[0].get("tokenizer.ggml.tokens")==arrays[1].get("tokenizer.ggml.tokens")
                 if all("tokenizer.ggml.tokens" in x for x in arrays) else None)
    merges_match=(arrays[0].get("tokenizer.ggml.merges")==arrays[1].get("tokenizer.ggml.merges")
                 if all("tokenizer.ggml.merges" in x for x in arrays) else None)
    meta.update(tokenizer_fingerprints=fps,vocab_hash_match=vocab_match,merges_hash_match=merges_match)
    write_json(out/"metadata.json",meta)
    print("Tokenizer vocab match:",vocab_match,"merges match:",merges_match,flush=True)
    # Different or unavailable vocab hashes permit only the narrower visible-byte-piece proxy.
    meta["tokenizer_verification"] = ("matched_vocab_and_merges" if vocab_match is True and merges_match is True
        else "byte_piece_proxy_only")
    write_json(out/"metadata.json",meta)
    if vocab_match is not True or merges_match is not True:
        print("Tokenizer identity not established; reporting visible byte-piece agreement only.",flush=True)
    for name in (TARGET,DRAFT):
        result=generate(name,prompts()[0]["prompt"],4)
        write_json(out/("probe_target.json" if name==TARGET else "probe_draft.json"),result)
        if not parts_from_response(result):
            raise RuntimeError("No visible token-level evidence in probe for "+name)
    corpus=prompts()
    write_json(out/"prompts.json",corpus)
    references=[]; target_probes=[]; errors=[]; evidence=[]; rows=[]
    for i,p in enumerate(corpus,1):
        print(f"Target reference [{i}/{len(corpus)}] {p['prompt_id']}",flush=True)
        try:
            response=generate(TARGET,p["prompt"],REFERENCE_TOKENS)
            tokens=parts_from_response(response)
            references.append(dict(prompt_id=p["prompt_id"],response=response,visible_tokens=len(tokens)))
            for offset in OFFSETS:
                # A prefix must end on a valid UTF-8 token boundary.
                if offset>len(tokens):
                    errors.append(dict(prompt_id=p["prompt_id"],offset=offset,
                                       stage="target_reference",error="reference ended before offset"))
                    continue
                try:
                    prefix=b"".join(tokens[:offset]).decode("utf-8")
                    target=generate(TARGET,p["prompt"]+prefix,GAMMA)
                    tparts=parts_from_response(target)
                    target_probes.append(dict(**p,offset=offset,prefix=prefix,target_response=target,
                                              target_parts=tparts))
                except Exception as exc:
                    errors.append(dict(prompt_id=p["prompt_id"],offset=offset,stage="target_probe",error=str(exc)))
        except Exception as exc:
            errors.append(dict(prompt_id=p["prompt_id"],offset=-1,stage="target_reference",error=str(exc)))
        write_json(out/"target_references.json",references)
        write_json(out/"target_probes.json",[{k:v for k,v in r.items() if k!="target_parts"} for r in target_probes])
        write_csv(out/"errors.csv",errors)
    for i,p in enumerate(target_probes,1):
        print(f"Draft probe [{i}/{len(target_probes)}] {p['prompt_id']} offset {p['offset']}",flush=True)
        try:
            draft=generate(DRAFT,p["prompt"]+p["prefix"],GAMMA)
            dparts=parts_from_response(draft)
            stats=compare(p["target_parts"],dparts,GAMMA)
            row=dict(prompt_id=p["prompt_id"],category=p["category"],context=p["context"],offset=p["offset"],
                target_prompt_eval_count=p["target_response"].get("prompt_eval_count"),
                draft_prompt_eval_count=draft.get("prompt_eval_count"),
                status="ok",**stats)
            rows.append(row)
            evidence.append(dict(prompt_id=p["prompt_id"],offset=p["offset"],draft_response=draft))
            print("  matched:",row["matched_prefix"],"outcome:",row["outcome"],flush=True)
        except Exception as exc:
            errors.append(dict(prompt_id=p["prompt_id"],offset=p["offset"],stage="draft_probe",error=str(exc)))
        write_csv(out/"rounds.csv",rows)
        a,b=summaries(rows);write_csv(out/"agreement_summary.csv",a);write_csv(out/"position_summary.csv",b)
        write_json(out/"draft_evidence.json",evidence)
        write_csv(out/"errors.csv",errors)
    a,b=summaries(rows)
    complete=bool(rows) and len(rows)==len(corpus)*len(OFFSETS) and not errors
    meta.update(status="complete" if complete else "partial",planned_rounds=len(corpus)*len(OFFSETS),
                measured_rounds=len(rows),errors=len(errors),summary=a)
    write_json(out/"metadata.json",meta)
    if not rows:
        raise RuntimeError("No usable matched-prefix rounds; inspect errors and probes.")
    return meta["status"]

def self_test():
    r={"response":"hello world","logprobs":[{"bytes":list(b"hello")},{"token":" world"},{"token":"<|im_end|>"}]}
    assert parts_from_response(r)==[b"hello",b" world"]
    a=compare([b"a",b"b",b"c"],[b"a",b"x",b"c"],3)
    assert a["matched_prefix"]==1 and a["observed_trials"]==2 and a["outcome"]=="mismatch"
    a=compare([b"a",b"b"],[b"a"],3)
    assert a["outcome"]=="censored" and a["observed_trials"]==1
    a=compare([b"a",b"b"],[b"a",b"b"],2)
    assert a["outcome"]=="all_match" and a["complete_round"]
    assert len(prompts())==18
    print("PASS: synthetic token parsing, mismatch and censoring unit tests; no model measurements.")

def main():
    if "--self-test" in sys.argv:
        self_test();return
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out=ROOT/f"acceptance_results_{stamp}";out.mkdir()
    status="failed"
    try:
        status=run(out)
    except Exception:
        error=traceback.format_exc()
        (out/"error.txt").write_text(error,encoding="utf-8")
        print(error,flush=True)
    finally:
        archive=ROOT/f"GRASP_Acceptance_Results_{stamp}.zip"
        with ZipFile(archive,"w",ZIP_DEFLATED) as z:
            for p in sorted(out.iterdir()):
                if p.is_file():z.write(p,p.name)
        print("Status:",status,"\nResults archive:",archive,flush=True)

if __name__=="__main__":
    main()
