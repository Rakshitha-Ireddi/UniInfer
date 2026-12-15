"""Packed decoding in a shared KV pool must give each request exactly its own batch-1 answer (CPU, float32)."""
import pytest
import torch
from transformers import (
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
    SmolVLMConfig,
    SmolVLMForConditionalGeneration,
)
from transformers.cache_utils import DynamicCache

from uniinfer.runtime.serving import Job, KVPool, serve, stack_cache

LAYERS, HKV, D, VOCAB = 3, 2, 8, 97


def _qwen():
    torch.manual_seed(0)
    cfg = Qwen2_5_VLConfig(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=LAYERS, num_attention_heads=4,
        num_key_value_heads=HKV, max_position_embeddings=512,
        rope_scaling={"type": "mrope", "mrope_section": [2, 1, 1]},
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=32),
        image_token_id=VOCAB - 1, video_token_id=VOCAB - 2, vision_start_token_id=VOCAB - 3,
        bos_token_id=None, eos_token_id=None, pad_token_id=None)
    return Qwen2_5_VLForConditionalGeneration._from_config(cfg, attn_implementation="sdpa").float().eval()


def _smolvlm():
    """Idefics3-style: Llama language model with ordinary 1-D positions."""
    torch.manual_seed(0)
    cfg = SmolVLMConfig(
        image_token_id=VOCAB - 1, scale_factor=2, pad_token_id=0,
        vision_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                           image_size=28, patch_size=7),
        text_config=dict(model_type="llama", vocab_size=VOCAB, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=HKV, pad_token_id=0,
                         bos_token_id=None, eos_token_id=None))
    return SmolVLMForConditionalGeneration._from_config(cfg, attn_implementation="sdpa").float().eval()


@pytest.fixture(scope="module")
def model():
    return _qwen()


def _pos(model, p, n=1):
    """Position ids for n tokens starting at p, in the model's layout."""
    ar = torch.arange(p, p + n)
    return ar.view(1, 1, -1).expand(3, 1, -1) if hasattr(model, "get_rope_index") else ar.view(1, -1)


@torch.inference_mode()
def _prompt(model, L, keep, seed):
    """Prefill L random tokens, keep only some KV entries (different per head, like SnapKV)."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, VOCAB - 5, (1, L), generator=g)
    out = model(input_ids=ids, position_ids=_pos(model, 0, L), attention_mask=torch.ones(1, L, dtype=torch.long),
                past_key_values=DynamicCache(), use_cache=True)
    c = DynamicCache()
    for li, (k, v) in enumerate(zip(out.past_key_values.key_cache, out.past_key_values.value_cache)):
        ix = torch.stack([torch.randperm(L, generator=g)[:keep].sort().values for _ in range(HKV)])
        ix = ix[None, :, :, None].expand(1, HKV, keep, D)
        c.update(k.gather(2, ix), v.gather(2, ix), li)
    last = torch.log_softmax(out.logits[0, -1], -1)
    return c, int(last.argmax()), float(last.max())


@torch.inference_mode()
def _alone(model, cache, first, L, n_new):
    c = DynamicCache()
    for li, (k, v) in enumerate(zip(cache.key_cache, cache.value_cache)):
        c.update(k.clone(), v.clone(), li)
    toks, lps = [first], []
    for t in range(n_new - 1):
        n = c.get_seq_length()
        o = model(input_ids=torch.tensor([[toks[-1]]]), position_ids=_pos(model, L + t),
                  attention_mask=torch.ones(1, n + 1, dtype=torch.long), past_key_values=c, use_cache=True)
        lp = torch.log_softmax(o.logits[0, -1], -1)
        toks.append(int(lp.argmax()))
        lps.append(float(lp.max()))
    return toks, lps


def _jobs(model, n_new=9):
    specs = [(40, 5), (31, 31), (60, 12), (25, 3), (50, 20), (44, 8)]
    jobs, ref = [], {}
    for i, (L, keep) in enumerate(specs):
        c, first, lp = _prompt(model, L, keep, seed=i)
        jobs.append(Job(str(i), first, lp, L, n_new, [stack_cache(c)]))
        toks, lps = _alone(model, c, first, L, n_new)
        ref[str(i)] = (toks, min([lp] + lps))
    return jobs, ref


# 45 slots: tight, so requests queue and slots are recycled; 400: all six decode together
@pytest.mark.parametrize("capacity", [45, 80, 400])
def test_packed_decode_matches_batch_one(model, capacity):
    jobs, ref = _jobs(model)
    pool = KVPool(LAYERS, HKV, D, capacity, dtype=torch.float32)
    pool.k.normal_(0, 50)                        # garbage in unowned slots must never be seen
    pool.v.normal_(0, 50)
    st = serve(model, pool, jobs, eos=set())
    for i, (toks, conf) in ref.items():
        assert st.results[i].tokens == toks
        assert st.results[i].min_logprob == pytest.approx(conf, abs=1e-4)
    assert st.peak_slots <= capacity and pool.used == 0 and pool.high == 0
    if capacity == 400:
        assert st.mean_active == len(jobs)


def test_packed_decode_with_1d_positions():
    m = _smolvlm()
    jobs, ref = _jobs(m)
    st = serve(m, KVPool(LAYERS, HKV, D, 80, dtype=torch.float32), jobs, eos=set())
    for i, (toks, conf) in ref.items():
        assert st.results[i].tokens == toks
        assert st.results[i].min_logprob == pytest.approx(conf, abs=1e-4)


def test_retry_uses_the_second_cache(model):
    cheap, first, lp = _prompt(model, 40, 4, seed=1)
    big, _, _ = _prompt(model, 40, 30, seed=1)
    ref_cheap, ref_big = (_alone(model, c, first, 40, 9)[0] for c in (cheap, big))
    for thr, stage, ref in ((float("-inf"), 0, ref_cheap), (float("inf"), 1, ref_big)):
        job = Job("a", first, lp, 40, 9, [stack_cache(cheap), stack_cache(big)], threshold=thr)
        res = serve(model, KVPool(LAYERS, HKV, D, 64, dtype=torch.float32), [job], eos=set()).results["a"]
        assert res.stage == stage and res.tokens == ref


def test_early_stop_changes_the_work_not_the_answers(model):
    jobs = []
    for i in range(8):
        cheap, first, lp = _prompt(model, 40, 4, seed=i)
        big, _, _ = _prompt(model, 40, 30, seed=i)
        jobs.append(Job(str(i), first, lp, 40, 9, [stack_cache(cheap), stack_cache(big)], answer_max=6))
    confs = [serve(model, KVPool(LAYERS, HKV, D, 400, dtype=torch.float32), [j], eos=set()).results[j.id].min_logprob
             for j in jobs]
    thr = sorted(confs)[4]                       # half of the requests retry
    runs = []
    for early in (False, True):
        for j in jobs:
            j.threshold, j.early_stop = thr, early
        runs.append(serve(model, KVPool(LAYERS, HKV, D, 400, dtype=torch.float32), jobs, eos=set(), ignore_eos=True))
    plain, early = runs
    same = [{i: (r.tokens, r.stage) for i, r in st.results.items()} for st in runs]
    assert same[0] == same[1]
    assert sum(r.stage for r in plain.results.values()) == 4
    assert early.decoded_tokens < plain.decoded_tokens


def test_eos_and_fixed_length_load(model):
    jobs, ref = _jobs(model)
    toks = ref["0"][0]
    eos = {toks[2]}
    cut = toks[:toks.index(toks[2]) + 1]
    short = serve(model, KVPool(LAYERS, HKV, D, 400, dtype=torch.float32), jobs[:1], eos=eos)
    full = serve(model, KVPool(LAYERS, HKV, D, 400, dtype=torch.float32), jobs[:1], eos=eos, ignore_eos=True)
    assert short.results["0"].tokens == full.results["0"].tokens == cut
    assert full.steps == 8 and short.steps == len(cut) - 1


def test_request_larger_than_the_pool_is_rejected(model):
    jobs, _ = _jobs(model)
    with pytest.raises(ValueError, match="KV slots"):
        serve(model, KVPool(LAYERS, HKV, D, 20, dtype=torch.float32), jobs, eos=set())
