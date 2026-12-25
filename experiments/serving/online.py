"""End-to-end serving: Poisson arrivals, prefill on the same GPU, packed decode in a fixed KV pool (GPU).

The earlier serving runs (run.py, models.py) time only the decode side. Here every admitted request runs its real
prefill (processor, vision encoder, language-model prefill, compression) between decode steps, so a configuration
is judged on what a user sees: time to first token (TTFT), time per output token (TPOT) and end-to-end latency.
Four configurations per model:

    full      no compression
    snapkv    SnapKV at the model's ratio from Finding 23 (saves decode memory; prefill is unchanged)
    visual    'dissim' visual-token pruning to 50% before prefill (saves prefill compute and KV)
    both      visual 50% + SnapKV

Load: first all requests at once (capacity), then Poisson arrivals at multiples of the uncompressed capacity.
Requests: 40 per task from the 300 held-out ones of the escalation run. Per-request timings are stored, so the
latency target can be chosen in the analysis.

    python experiments/serving/online.py --model Qwen/Qwen2.5-VL-3B-Instruct --check
    python experiments/serving/online.py --model Qwen/Qwen2.5-VL-3B-Instruct   # results/v0.3-online/<name>.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import score  # noqa: E402
from run import ESC, TASKS, text  # noqa: E402

from uniinfer.data import MAX_NEW_TOKENS, iter_samples  # noqa: E402
from uniinfer.runtime import load_runner  # noqa: E402
from uniinfer.runtime.serving import KVPool, OnlineJob, poisson_arrivals, serve_online, stack_cache  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "v0.3-online"
KV_RATIO = {"Qwen2.5-VL-3B-Instruct": 0.25, "SmolVLM2-2.2B-Instruct": 0.25, "Idefics3-8B-Llama3": 0.05}
V_RATIO = 0.5
LOADS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)      # Poisson rate as a multiple of the uncompressed capacity
GATE = 0.95


def configs(kv):
    return {"full": (1.0, 1.0), "snapkv": (1.0, kv), "visual": (V_RATIO, 1.0), "both": (V_RATIO, kv)}


def run_prefill(runner, s, vr, kr):
    """The whole prompt side of one request; returns what serve_online needs, caches on the GPU."""
    enc = runner.encode(s["image"], s["prompt"])
    keep = runner.keep_mask(enc, vr, "dissim")
    pre = runner.prefill(enc, keep, capture=kr < 1.0)
    k, v = stack_cache(runner.compress(pre, "snapkv", kr), host=False)
    return pre.first_token, pre.first_conf["logprob"], enc.next_position, k, v


def prepare(runner, ids, n, cfgs):
    """Load the samples; per config, the compressed KV length, the batch-1 answer and the unloaded prefill time."""
    reqs = []
    for task in TASKS:
        want = set(sorted(i for i in ids if i.startswith(task))[:n])
        for s in iter_samples(task, 100_000, 1):
            if not want:
                break
            if s["id"] not in want:
                continue
            want.remove(s["id"])
            q = dict(id=s["id"], task=task, answers=list(s["answers"]), sample=s, kv_len={}, ref={}, prefill_s={})
            for name, (vr, kr) in cfgs.items():
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                enc = runner.encode(s["image"], s["prompt"])
                pre = runner.prefill(enc, runner.keep_mask(enc, vr, "dissim"), capture=kr < 1.0)
                cache = runner.compress(pre, "snapkv", kr)
                torch.cuda.synchronize()
                q["prefill_s"][name] = time.perf_counter() - t0
                q["kv_len"][name] = cache.key_cache[0].shape[2]
                q["ref"][name] = runner.decode(pre, cache, enc.next_position, MAX_NEW_TOKENS[task]).text
                del enc, pre, cache
            reqs.append(q)
            torch.cuda.empty_cache()
        print(f"prepared {len(reqs)}", flush=True)
    return reqs


def new_pool(k, capacity, dev):
    return KVPool(k.shape[0], k.shape[1], k.shape[3], capacity, dtype=k.dtype, device=dev)


def jobs_for(runner, reqs, cfg, name, arrivals, gen):
    vr, kr = cfg
    return [OnlineJob(q["id"], t, q["kv_len"][name], gen or MAX_NEW_TOKENS[q["task"]],
                      lambda s=q["sample"]: run_prefill(runner, s, vr, kr), answer_max=MAX_NEW_TOKENS[q["task"]])
            for q, t in zip(reqs, arrivals)]


def run_once(runner, reqs, cfgs, name, arrivals, cap, gen, max_batch, shape):
    st = serve_online(runner.model, new_pool(shape, cap, runner.dev), jobs_for(runner, reqs, cfgs[name], name,
                      arrivals, gen), runner.eos, max_batch, ignore_eos=gen is not None)
    return st


def check(runner, reqs, cfgs, shape) -> bool:
    """Online answers (staggered arrivals, a small pool, so requests queue) must equal batch-1 answers."""
    ok = True
    arrivals = poisson_arrivals(len(reqs), rate=20.0, seed=0)
    for name in cfgs:
        cap = max(q["kv_len"][name] + MAX_NEW_TOKENS[q["task"]] for q in reqs) * 4
        st = run_once(runner, reqs, cfgs, name, arrivals, cap, None, 64, shape)
        same = np.mean([text(runner, st.results[q["id"]].tokens) == q["ref"][name] for q in reqs])
        ok &= bool(same >= GATE)
        print(f"{name:7s}: online = batch-1 on {same:.1%} of {len(reqs)} answers (mean batch {st.mean_active:.1f})",
              flush=True)
    print("ONLINE", "PASS" if ok else "FAIL", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--n", type=int, default=40, help="requests per task")
    ap.add_argument("--kv-ratio", type=float, default=None, help="SnapKV ratio (default: the model's from Finding 23)")
    ap.add_argument("--pool-mb", type=int, default=1024, help="KV pool size in MB")
    ap.add_argument("--gen", type=int, default=128, help="tokens per answer in the 'long' workload")
    ap.add_argument("--max-batch", type=int, default=256)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    name = a.model.split("/")[-1]
    cfgs = configs(a.kv_ratio or KV_RATIO[name])
    ids = {json.loads(line)["id"] for line in open(ESC / "runs.jsonl")}
    runner = load_runner(a.model)
    reqs = prepare(runner, ids, a.n, cfgs)
    shape = run_prefill(runner, reqs[0]["sample"], 1.0, 1.0)[3][:, :, :1].clone()   # (layers, heads, 1, dim)
    if not check(runner, reqs, cfgs, shape):
        raise SystemExit(1)
    if a.check:
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bpt = new_pool(shape, 1, runner.dev).bytes()
    cap = a.pool_mb * 2**20 // bpt
    json.dump(dict(model=a.model, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                   transformers=transformers.__version__, n=len(reqs), gen=a.gen, max_batch=a.max_batch,
                   pool_mb=a.pool_mb, pool_tokens=int(cap), kv_bytes_per_token=bpt, configs=cfgs, loads=LOADS,
                   kv_len_mean={c: float(np.mean([q["kv_len"][c] for q in reqs])) for c in cfgs},
                   prefill_s_median={c: float(np.median([q["prefill_s"][c] for q in reqs])) for c in cfgs}),
              open(out / f"{name}_meta.json", "w"), indent=2)
    run_once(runner, reqs, cfgs, "full", [0.0] * len(reqs), cap, None, a.max_batch, shape)       # warm-up
    with (out / f"{name}.jsonl").open("w") as f:
        for w, gen in (("short", None), ("long", a.gen)):
            capacity = {}
            for c in cfgs:                         # closed load: everything at t = 0
                st = run_once(runner, reqs, cfgs, c, [0.0] * len(reqs), cap, gen, a.max_batch, shape)
                capacity[c] = len(reqs) / st.seconds
                f.write(json.dumps(record(runner, reqs, w, c, "closed", None, st)) + "\n")
                f.flush()
                print(f"{w:5s} {c:7s} closed  {capacity[c]:6.2f} req/s  batch {st.mean_active:5.1f}", flush=True)
            for load in LOADS:
                rate = load * capacity["full"]
                times = poisson_arrivals(len(reqs), rate, seed=int(load * 100))
                arr = [0.0] * len(reqs)            # the same times for every config, in a shuffled request order
                for t, i in zip(times, np.random.default_rng(int(load * 100)).permutation(len(reqs))):
                    arr[i] = t
                for c in cfgs:
                    st = run_once(runner, reqs, cfgs, c, arr, cap, gen, a.max_batch, shape)
                    rec = record(runner, reqs, w, c, load, rate, st)
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    print(f"{w:5s} {c:7s} x{load:<4g} {rate:6.2f}/s  TTFT p90 {rec['ttft_p90']:7.2f}s  "
                          f"TPOT p50 {rec['tpot_p50'] * 1e3:6.1f}ms  done {rec['throughput']:6.2f}/s", flush=True)
    print("RUN_DONE", flush=True)


def record(runner, reqs, workload, cfg, load, rate, st):
    res = [st.results[q["id"]] for q in reqs]
    ttft, tpot, lat = (np.array([getattr(r, k) for r in res]) for k in ("ttft", "tpot", "latency"))
    sc = [score(q["task"], text(runner, r.tokens), q["answers"]) for q, r in zip(reqs, res)]
    return dict(workload=workload, config=cfg, load=load, rate=rate, seconds=st.seconds,
                throughput=len(res) / st.seconds, mean_active=st.mean_active, peak_slots=st.peak_slots,
                prefill_share=st.prefill_s / st.seconds, score=float(np.mean(sc)),
                ttft_p50=float(np.median(ttft)), ttft_p90=float(np.quantile(ttft, 0.9)),
                tpot_p50=float(np.median(tpot)), tpot_p90=float(np.quantile(tpot, 0.9)),
                latency_p50=float(np.median(lat)), latency_p90=float(np.quantile(lat, 0.9)),
                requests={q["id"]: [round(r.arrival, 4), round(r.ttft, 4), round(r.tpot, 5), round(r.latency, 4), s]
                          for q, r, s in zip(reqs, res, sc)})


if __name__ == "__main__":
    main()
