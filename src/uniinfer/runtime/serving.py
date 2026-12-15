"""Batched decode with a different KV length per request, inside one fixed KV pool (ADR-0011).

Padding every cache to the longest one in the batch would give back the memory that per-request compression
saves. Instead the batch is decoded as ONE packed sequence: the pool is a fixed array of KV slots, each request
owns exactly the slots it needs (scattered, any order), and a 4-D attention mask hides everyone else's.
Positions are already baked into the cached keys (RoPE), so slot order does not matter. Any model whose forward
takes `input_ids`, `position_ids` and a 4-D mask works: Qwen2.5-VL (3-D M-RoPE ids) and Idefics3-style models
(ordinary 1-D ids).

`serve` is a small continuous-batching loop on top: first come first served, a request is admitted once its
prompt KV plus its maximum answer length fit in the pool, and it may carry a second, larger cache to retry with
when the first answer is unsure (a cascade). Prompt caches arrive from host memory, as on the decode side of a
disaggregated prefill/decode deployment.
"""
from __future__ import annotations

import heapq
import time
from collections import deque
from dataclasses import dataclass, field

import torch
from transformers.cache_utils import Cache, DynamicCache


class KVPool(Cache):
    """`capacity` KV slots shared by all requests. Quacks like a transformers cache during a decode step."""

    def __init__(self, n_layers: int, n_kv_heads: int, head_dim: int, capacity: int, dtype=torch.bfloat16,
                 device="cpu"):
        super().__init__()
        shape = (n_layers, n_kv_heads, capacity, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.capacity = capacity
        self._free = list(range(capacity))      # heap: lowest slots first, so the used prefix stays short
        self._used: set[int] = set()
        self.high = 0                           # slots [0, high) cover every allocated slot
        self._cur = None                        # slots written by the current step, one per request

    @property
    def used(self) -> int:
        return len(self._used)

    def bytes(self) -> int:
        return 2 * self.k.numel() * self.k.element_size()

    def alloc(self, n: int) -> list[int] | None:
        if n > len(self._free):
            return None
        slots = [heapq.heappop(self._free) for _ in range(n)]
        self._used.update(slots)
        self.high = max(self.high, slots[-1] + 1)
        return slots

    def free(self, slots: list[int]) -> None:
        for s in slots:
            self._used.remove(s)
            heapq.heappush(self._free, s)
        self.high = max(self._used) + 1 if self._used else 0

    def write(self, slots: list[int], k: torch.Tensor, v: torch.Tensor) -> None:
        """Copy a stacked prompt cache, (layers, kv_heads, n, head_dim), into `slots`."""
        ix = torch.tensor(slots, device=self.k.device)
        self.k[:, :, ix] = k.to(self.k.device, non_blocking=True)
        self.v[:, :, ix] = v.to(self.v.device, non_blocking=True)

    # ---- the part of the transformers cache interface that a decode step uses
    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.high

    def update(self, k, v, layer_idx, cache_kwargs=None):
        self.k[layer_idx][:, self._cur] = k[0]
        self.v[layer_idx][:, self._cur] = v[0]
        return self.k[layer_idx][None, :, :self.high], self.v[layer_idx][None, :, :self.high]


def stack_cache(cache: DynamicCache, pin: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Host copy of a compressed cache as two tensors (layers, kv_heads, n, head_dim). Needs equal layer lengths."""
    out = []
    for parts in (cache.key_cache, cache.value_cache):
        t = torch.stack([p[0] for p in parts]).cpu()
        out.append(t.pin_memory() if pin else t)
    return out[0], out[1]


@dataclass
class Job:
    id: str
    first_token: int
    first_logprob: float
    next_position: int
    max_new: int                                 # tokens to generate at most (first token included)
    stages: list                                 # [(K, V), ...] from stack_cache, cheapest first
    threshold: float = float("-inf")             # retry with the next stage if min log-prob < threshold
    answer_max: int | None = None                # the answer is the first `answer_max` tokens (default max_new)
    early_stop: bool = False                     # drop an attempt as soon as its retry is certain (same answers)


@dataclass
class Served:
    tokens: list                                 # answer tokens, cut after the first EOS
    min_logprob: float
    stage: int
    finished_s: float                            # since the start of the run


@dataclass
class ServeStats:
    seconds: float
    steps: int = 0
    decoded_tokens: int = 0
    peak_slots: int = 0
    mean_active: float = 0.0
    slot_steps: int = 0                          # reserved slots summed over steps: memory x time actually held
    results: dict = field(default_factory=dict)


@dataclass
class _Active:
    job: Job
    stage: int
    slots: list
    n_prompt: int
    row: int
    tokens: list
    logprobs: list


def _position_ids(model, pos: torch.Tensor) -> torch.Tensor:
    """(n,) positions of the packed tokens -> the model's layout: (3, 1, n) for M-RoPE, else (1, n)."""
    return pos.view(1, 1, -1).expand(3, 1, -1) if hasattr(model, "get_rope_index") else pos.view(1, -1)


def _answer(a: _Active, eos: set) -> tuple[list, float]:
    n = min(len(a.tokens), a.job.answer_max or a.job.max_new)
    for i in range(n):
        if a.tokens[i] in eos:
            n = i + 1
            break
    return a.tokens[:n], min(a.logprobs[:n])


@torch.inference_mode()
def serve(model, pool: KVPool, jobs: list[Job], eos: set, max_batch: int = 128,
          ignore_eos: bool = False) -> ServeStats:
    """Decode all jobs (greedy), all arriving at time 0, never holding more KV than the pool has slots.

    ignore_eos=True always generates `max_new` tokens (a fixed-length load test); answers are still cut at EOS.
    """
    dev, dtype = pool.k.device, pool.k.dtype
    hidden = torch.finfo(dtype).min
    mask = torch.full((max_batch, pool.capacity), hidden, dtype=dtype, device=dev)
    rows = list(range(max_batch))
    queue = deque((j, 0) for j in jobs)
    active: list[_Active] = []
    st = ServeStats(0.0)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    def doomed(a: _Active) -> bool:
        """The retry rule is on the MINIMUM log-prob, so one answer token below the threshold settles it."""
        j = a.job
        return (j.early_stop and a.stage + 1 < len(j.stages) and a.logprobs[-1] < j.threshold
                and len(a.tokens) <= (j.answer_max or j.max_new) and not eos.intersection(a.tokens[:-1]))

    def done(a: _Active) -> bool:
        return len(a.tokens) >= a.job.max_new or (not ignore_eos and a.tokens[-1] in eos) or doomed(a)

    def finish(a: _Active) -> None:
        pool.free(a.slots)
        rows.append(a.row)
        toks, conf = _answer(a, eos)
        if a.stage + 1 < len(a.job.stages) and conf < a.job.threshold:
            queue.appendleft((a.job, a.stage + 1))     # retries go first: the request has already waited
        else:
            st.results[a.job.id] = Served(toks, conf, a.stage, time.perf_counter() - t0)

    while queue or active:
        while queue and rows:
            job, s = queue[0]
            if job.early_stop and s + 1 < len(job.stages) and job.first_logprob < job.threshold:
                queue[0] = (job, s + 1)                # the prefill's own first token already settles it
                continue
            k, v = job.stages[s]
            need = k.shape[2] + job.max_new - 1        # the last generated token is never fed back
            if need > pool.capacity:
                raise ValueError(f"{job.id} needs {need} KV slots, the pool has {pool.capacity}")
            slots = pool.alloc(need)
            if slots is None:
                break
            queue.popleft()
            n, row = k.shape[2], rows.pop()
            pool.write(slots[:n], k, v)
            mask[row] = hidden
            mask[row, torch.tensor(slots[:n], device=dev)] = 0
            a = _Active(job, s, slots, n, row, [job.first_token], [job.first_logprob])
            st.peak_slots = max(st.peak_slots, pool.used)
            if done(a):
                finish(a)
            else:
                active.append(a)
        if not active:
            continue
        # one packed decode step: a "sequence" of one new token per request
        ids = torch.tensor([[a.tokens[-1] for a in active]], device=dev)
        pos = torch.tensor([a.job.next_position + len(a.tokens) - 1 for a in active], device=dev)
        cur = torch.tensor([a.slots[a.n_prompt + len(a.tokens) - 1] for a in active], device=dev)
        rix = torch.tensor([a.row for a in active], device=dev)
        mask[rix, cur] = 0
        pool._cur = cur
        out = model(input_ids=ids, position_ids=_position_ids(model, pos),
                    attention_mask=mask[rix, :pool.high][None, None], past_key_values=pool, use_cache=True)
        logits = out.logits[0].float()
        nxt = logits.argmax(-1)
        lp = torch.log_softmax(logits, -1).gather(-1, nxt[:, None])[:, 0]
        st.steps += 1
        st.decoded_tokens += len(active)
        st.slot_steps += pool.used
        for a, t, p in zip(active, nxt.tolist(), lp.tolist()):
            a.tokens.append(t)
            a.logprobs.append(p)
        still = []
        for a in active:
            if done(a):
                finish(a)
            else:
                still.append(a)
        active = still
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    st.seconds = time.perf_counter() - t0
    st.mean_active = st.decoded_tokens / max(st.steps, 1)
    return st
