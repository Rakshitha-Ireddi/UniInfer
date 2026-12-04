"""Throughput under a fixed KV-memory cap, with a different KV budget per request (GPU).

Every policy was fixed earlier: per-task ratios and cascades come from results/v0.3-escalation (fit on the v0.2
requests). The requests are the 300 held-out ones of the escalation run. Prompt KV is computed once, compressed,
and kept in host memory; what is timed is the decode side (admission, copy to the GPU, batched decode).

    python experiments/serving/run.py --check     # batched answers vs batch-1 answers
    python experiments/serving/run.py             # results/v0.3-serving/{runs.jsonl,runs_meta.json}
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import transformers

from uniinfer.data import MAX_NEW_TOKENS, iter_samples
from uniinfer.metrics import SCORERS
from uniinfer.runtime import QwenVLRunner
from uniinfer.runtime.qwen25vl import DEFAULT_MODEL
from uniinfer.runtime.serving import Job, KVPool, serve, stack_cache

REPO = Path(__file__).resolve().parents[2]
ESC = REPO / "results" / "v0.3-escalation"
OUT = REPO / "results" / "v0.3-serving"
TASKS = ("textvqa", "docvqa", "mmbench")
STATIC = (1.0, 0.25, 0.15, 0.10, 0.07, 0.05)
GATE = 0.95                                      # share of batched answers that must equal batch 1


def load_policies(esc: Path) -> dict:
    """{policy: {task: (r1, r2 or None, threshold)}}. cascade-early stops an attempt once its retry is certain."""
    none = float("-inf")
    pol = {("full" if r == 1.0 else f"static@{r:g}"): {t: (r, None, none) for t in TASKS} for r in STATIC}
    plan, transfer = json.load(open(esc / "plan.json")), json.load(open(esc / "transfer.json"))
    for B, e in plan["budgets"].items():
        ta = transfer["budgets"][B]["task-aware"]["ratios"]
        pol[f"task-aware@{B}"] = {t: (ta[t], None, none) for t in TASKS}
        pol[f"cascade@{B}"] = pol[f"cascade-early@{B}"] = {t: (e["tasks"][t]["r1"], e["tasks"][t]["r2"],
                                   none if e["tasks"][t]["threshold"] is None else e["tasks"][t]["threshold"])
                               for t in TASKS}
    return pol


def prepare(runner, ids: set, seed: int, ratios: dict, ref_ratios: tuple, n: int | None):
    """Prefill every request once; keep one host cache per ratio and the batch-1 answer for `ref_ratios`."""
    reqs = []
    for task in TASKS:
        want = {i for i in ids if i.startswith(task)}
        want = set(sorted(want)[:n]) if n else want
        for s in iter_samples(task, 100_000, seed):
            if not want:
                break
            if s["id"] not in want:
                continue
            want.remove(s["id"])
            t0 = time.perf_counter()
            enc = runner.encode(s["image"], s["prompt"])
            pre = runner.prefill(enc, torch.ones_like(enc.image_mask), capture=True)
            prefill_s = time.perf_counter() - t0
            caches, ref = {}, {}
            for r in sorted(ratios[task]):
                c = runner.compress(pre, "snapkv", r)
                caches[r] = stack_cache(c, pin=True)
                if r in ref_ratios:
                    ref[r] = runner.decode(pre, c, enc.next_position, MAX_NEW_TOKENS[task]).text
            reqs.append(dict(id=s["id"], task=task, answers=list(s["answers"]), first=pre.first_token,
                             first_lp=pre.first_conf["logprob"], pos=enc.next_position, caches=caches, ref=ref,
                             prefill_s=prefill_s, L=pre.seq_len))
            if len(reqs) % 25 == 0:
                print(f"prepared {len(reqs)}", flush=True)
    return reqs


def make_jobs(reqs, policy, gen, early=False, copies=1):
    jobs = []
    for r in reqs:
        r1, r2, thr = policy[r["task"]]
        stages = [r["caches"][r1]] + ([r["caches"][r2]] if r2 is not None else [])
        amax = MAX_NEW_TOKENS[r["task"]]
        for k in range(copies):                   # more load than 300 requests; only copy 0 is scored
            jobs.append(Job(r["id"] + (f"#{k}" if k else ""), r["first"], r["first_lp"], r["pos"], gen or amax,
                            stages, thr, amax, early))
    return jobs


def text(runner, toks):
    return runner.proc.tokenizer.decode([t for t in toks if t not in runner.eos], skip_special_tokens=True).strip()


def new_pool(runner, reqs, capacity):
    k = next(iter(reqs[0]["caches"].values()))[0]
    return KVPool(k.shape[0], k.shape[1], k.shape[3], capacity, dtype=k.dtype, device=runner.dev)


def check(runner, reqs, policies) -> bool:
    ok = True
    for name in ("full", "static@0.1", "static@0.05"):
        r0 = policies[name]["textvqa"][0]
        st = serve(runner.model, new_pool(runner, reqs, 16384), make_jobs(reqs, policies[name], None), runner.eos)
        preds = {r["id"]: text(runner, st.results[r["id"]].tokens) for r in reqs}
        same = np.mean([preds[r["id"]] == r["ref"][r0] for r in reqs])
        sc = [(SCORERS[r["task"]](preds[r["id"]], r["answers"]), SCORERS[r["task"]](r["ref"][r0], r["answers"]))
              for r in reqs]
        a, b = np.mean(sc, 0)
        ok &= bool(same >= GATE)
        print(f"{name:12s} batched = batch-1 on {same:.1%} of {len(reqs)} answers; score {a:.3f} vs {b:.3f} "
              f"(mean batch {st.mean_active:.1f})", flush=True)
    print("SERVING", "PASS" if ok else "FAIL", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only run the gate")
    ap.add_argument("--n", type=int, default=None, help="requests per task (default: all 100)")
    ap.add_argument("--caps", default="4096,8192", help="KV pool sizes in tokens")
    ap.add_argument("--gen", type=int, default=64, help="tokens per request in the fixed-length workload")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--copies", type=int, default=3, help="times each request is sent, for a steady load")
    ap.add_argument("--max-batch", type=int, default=256)
    ap.add_argument("--esc", default=str(ESC))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()
    policies = load_policies(Path(a.esc))
    ids = {json.loads(line)["id"] for line in open(Path(a.esc) / "runs.jsonl")}
    ratios = {t: {r for p in policies.values() for r in p[t][:2] if r is not None} for t in TASKS}
    runner = QwenVLRunner(a.model)
    reqs = prepare(runner, ids, 1, ratios, (1.0, 0.10, 0.05), a.n)
    print(f"{len(reqs)} requests, mean prompt {np.mean([r['L'] for r in reqs]):.0f} tokens", flush=True)
    if not check(runner, reqs, policies):
        raise SystemExit(1)
    if a.check:
        return

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bytes_per_token = new_pool(runner, reqs, 1).bytes()
    json.dump(dict(model=a.model, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                   transformers=transformers.__version__, n=len(reqs), copies=a.copies,
                   gen=a.gen, max_batch=a.max_batch,
                   kv_bytes_per_token=bytes_per_token, policies=policies,
                   prompt_tokens_mean=float(np.mean([r["L"] for r in reqs])),
                   encode_prefill_s_median=float(np.median([r["prefill_s"] for r in reqs]))),
              open(out / "runs_meta.json", "w"), indent=2)
    grid = [(w, int(c), p) for w in ("short", "long") for c in a.caps.split(",") for p in policies]
    serve(runner.model, new_pool(runner, reqs, 8192), make_jobs(reqs, policies["static@0.1"], None), runner.eos)
    with (out / "runs.jsonl").open("w") as f:
        for rep in range(a.repeats):
            order = grid[:]
            random.Random(rep).shuffle(order)     # other jobs on the host must not favour one policy
            for w, cap, p in order:
                jobs = make_jobs(reqs, policies[p], a.gen if w == "long" else None, "early" in p, a.copies)
                random.Random(0).shuffle(jobs)    # same mixed arrival order for every policy
                st = serve(runner.model, new_pool(runner, reqs, cap), jobs, runner.eos, a.max_batch,
                           ignore_eos=w == "long")
                fin = np.array([x.finished_s for x in st.results.values()])
                preds = {r["id"]: text(runner, st.results[r["id"]].tokens) for r in reqs}
                score = {r["id"]: SCORERS[r["task"]](preds[r["id"]], r["answers"]) for r in reqs}
                rec = dict(workload=w, cap=cap, policy=p, repeat=rep, seconds=st.seconds, steps=st.steps,
                           jobs=len(jobs), req_per_s=len(jobs) / st.seconds, decoded_tokens=st.decoded_tokens,
                           mean_active=st.mean_active, peak_slots=st.peak_slots, slot_steps=st.slot_steps,
                           p50_s=float(np.median(fin)), p95_s=float(np.percentile(fin, 95)),
                           escalated=float(np.mean([x.stage > 0 for x in st.results.values()])),
                           score=float(np.mean(list(score.values()))))
                if rep == 0:
                    rec["scores"] = {k: round(v, 4) for k, v in score.items()}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"rep{rep} {w:5s} cap={cap:5d} {p:17s} {rec['req_per_s']:7.2f} req/s  score "
                      f"{rec['score']:.3f}  batch {st.mean_active:5.1f}  {st.seconds:6.1f}s", flush=True)
    print("RUN_DONE", flush=True)


if __name__ == "__main__":
    main()
