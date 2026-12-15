"""Throughput under the same KV-memory cap for three models (GPU).

The pool has a fixed size in bytes, so it holds a different number of tokens per model (Qwen2.5-VL-3B stores 36 KB
of KV per token, Idefics3-8B 128 KB, SmolVLM2-2.2B 192 KB). Policies are single SnapKV ratios. Requests: 50 per task
from the 300 held-out ones of the escalation run. Caches stay in ordinary (unpinned) host memory, because Idefics3's
uncompressed caches are large. As in run.py, only the decode side is timed.

    python experiments/serving/models.py --model Qwen/Qwen2.5-VL-3B-Instruct --check
    python experiments/serving/models.py --model Qwen/Qwen2.5-VL-3B-Instruct  # results/v0.3-serving-models/<name>.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import ESC, TASKS, new_pool, text  # noqa: E402

from uniinfer.data import MAX_NEW_TOKENS, iter_samples  # noqa: E402
from uniinfer.metrics import SCORERS  # noqa: E402
from uniinfer.runtime import load_runner  # noqa: E402
from uniinfer.runtime.serving import Job, serve, stack_cache  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "v0.3-serving-models"
RATIOS = (1.0, 0.25, 0.1, 0.05, 0.03)
GATE = 0.95


def score(task, pred, answers):
    if task == "docvqa":                          # some models end every answer with a period (experiments/models)
        pred = pred.rstrip().removesuffix(".")
    return SCORERS[task](pred, answers)


def prepare(runner, ids, n, ratios):
    reqs = []
    for task in TASKS:
        want = set(sorted(i for i in ids if i.startswith(task))[:n])
        for s in iter_samples(task, 100_000, 1):
            if not want:
                break
            if s["id"] not in want:
                continue
            want.remove(s["id"])
            enc = runner.encode(s["image"], s["prompt"])
            pre = runner.prefill(enc, torch.ones_like(enc.image_mask), capture=True)
            caches, ref = {}, {}
            for r in ratios:
                c = runner.compress(pre, "snapkv", r)
                caches[r] = stack_cache(c)
                if r in (1.0, min(ratios)):
                    ref[r] = runner.decode(pre, c, enc.next_position, MAX_NEW_TOKENS[task]).text
            reqs.append(dict(id=s["id"], task=task, answers=list(s["answers"]), first=pre.first_token,
                             first_lp=pre.first_conf["logprob"], pos=enc.next_position, caches=caches, ref=ref,
                             L=pre.seq_len))
            del pre, enc
            torch.cuda.empty_cache()
        print(f"prepared {len(reqs)}", flush=True)
    return reqs


def jobs_for(reqs, r, gen, copies):
    return [Job(q["id"] + (f"#{k}" if k else ""), q["first"], q["first_lp"], q["pos"], gen or MAX_NEW_TOKENS[q["task"]],
                [q["caches"][r]], answer_max=MAX_NEW_TOKENS[q["task"]]) for q in reqs for k in range(copies)]


def check(runner, reqs, ratios) -> bool:
    ok = True
    for r in (1.0, min(ratios)):
        cap = max(q["caches"][r][0].shape[2] + MAX_NEW_TOKENS[q["task"]] for q in reqs) * 8
        st = serve(runner.model, new_pool(runner, reqs, cap), jobs_for(reqs, r, None, 1), runner.eos)
        pred = {q["id"]: text(runner, st.results[q["id"]].tokens) for q in reqs}
        same = np.mean([pred[q["id"]] == q["ref"][r] for q in reqs])
        a = np.mean([score(q["task"], pred[q["id"]], q["answers"]) for q in reqs])
        b = np.mean([score(q["task"], q["ref"][r], q["answers"]) for q in reqs])
        ok &= bool(same >= GATE)
        print(f"KV {r:.0%}: batched = batch-1 on {same:.1%} of {len(reqs)} answers; score {a:.3f} vs {b:.3f} "
              f"(mean batch {st.mean_active:.1f})", flush=True)
    print("SERVING", "PASS" if ok else "FAIL", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--n", type=int, default=50, help="requests per task")
    ap.add_argument("--pool-mb", type=int, default=1024, help="KV pool size in MB, the same for every model")
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--copies", type=int, default=4)
    ap.add_argument("--max-batch", type=int, default=256)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    ids = {json.loads(line)["id"] for line in open(ESC / "runs.jsonl")}
    runner = load_runner(a.model)
    t0 = time.perf_counter()
    reqs = prepare(runner, ids, a.n, RATIOS)
    prep_s = (time.perf_counter() - t0) / len(reqs)
    if not check(runner, reqs, RATIOS):
        raise SystemExit(1)
    if a.check:
        return
    name = a.model.split("/")[-1]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bpt = new_pool(runner, reqs, 1).bytes()
    cap = a.pool_mb * 2**20 // bpt
    full = [q["caches"][1.0][0].shape[2] for q in reqs]
    json.dump(dict(model=a.model, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                   transformers=transformers.__version__, n=len(reqs), copies=a.copies, gen=a.gen,
                   max_batch=a.max_batch, pool_mb=a.pool_mb, pool_tokens=int(cap), kv_bytes_per_token=bpt,
                   prompt_tokens_mean=float(np.mean(full)), prepare_s_per_request=prep_s, ratios=RATIOS),
              open(out / f"{name}_meta.json", "w"), indent=2)
    grid = [(w, r) for w in ("short", "long") for r in RATIOS]
    serve(runner.model, new_pool(runner, reqs, cap), jobs_for(reqs, 0.1, None, 1), runner.eos)   # warm-up
    with (out / f"{name}.jsonl").open("w") as f:
        for rep in range(a.repeats):
            order = grid[:]
            random.Random(rep).shuffle(order)
            for w, r in order:
                jobs = jobs_for(reqs, r, a.gen if w == "long" else None, a.copies)
                random.Random(0).shuffle(jobs)
                st = serve(runner.model, new_pool(runner, reqs, cap), jobs, runner.eos, a.max_batch,
                           ignore_eos=w == "long")
                sc = {q["id"]: score(q["task"], text(runner, st.results[q["id"]].tokens), q["answers"]) for q in reqs}
                rec = dict(workload=w, ratio=r, repeat=rep, seconds=st.seconds, jobs=len(jobs),
                           req_per_s=len(jobs) / st.seconds, tok_per_s=st.decoded_tokens / st.seconds,
                           mean_active=st.mean_active, peak_slots=st.peak_slots,
                           score=float(np.mean(list(sc.values()))))
                if rep == 0:
                    rec["scores"] = {k: round(v, 4) for k, v in sc.items()}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"rep{rep} {w:5s} KV {r:4.0%} {rec['req_per_s']:8.2f} req/s  score {rec['score']:.3f}  "
                      f"batch {st.mean_active:5.1f}", flush=True)
    print("RUN_DONE", flush=True)


if __name__ == "__main__":
    main()
