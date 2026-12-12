"""The Idefics3/SmolVLM2 runner on a tiny random model (CPU, float32)."""
import pytest
import torch
from transformers import SmolVLMConfig, SmolVLMForConditionalGeneration

from uniinfer.compression import kv_tokens
from uniinfer.runtime import Idefics3Runner

VOCAB, IMG, TILES, PER_TILE = 120, 119, 3, 4   # 28 px tiles, 7 px patches, pixel shuffle 2: 4 tokens per tile


@pytest.fixture(scope="module")
def runner():
    torch.manual_seed(0)
    cfg = SmolVLMConfig(
        image_token_id=IMG, scale_factor=2, pad_token_id=0,
        vision_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                           image_size=28, patch_size=7),
        text_config=dict(model_type="llama", vocab_size=VOCAB, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, pad_token_id=0,
                         bos_token_id=None, eos_token_id=None))
    r = Idefics3Runner.__new__(Idefics3Runner)  # no checkpoint, no processor
    r.dev = torch.device("cpu")
    r.model = SmolVLMForConditionalGeneration._from_config(cfg, attn_implementation="sdpa").float().eval()
    r.image_token_id, r.eos = IMG, set()

    class Tok:
        @staticmethod
        def decode(ids, **kw):
            return " ".join(str(int(i)) for i in ids)
    r.proc = type("Proc", (), {"tokenizer": Tok})
    g = torch.Generator().manual_seed(1)
    ids = torch.cat([torch.randint(1, 100, (5,), generator=g), torch.full((TILES * PER_TILE,), IMG),
                     torch.randint(1, 100, (24,), generator=g)])[None]
    inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                  pixel_values=torch.randn(1, TILES, 3, 28, 28, generator=g),
                  pixel_attention_mask=torch.ones(1, TILES, 28, 28, dtype=torch.long))
    r.processor_inputs = lambda image, prompt: inputs
    return r


def test_uncompressed_run_equals_generate(runner):
    ref, ours = runner.check_equivalence(dict(image=None, prompt="", dataset="docvqa"))
    assert len(ref.split()) == 24 and ref == ours


def test_rebuilt_attention_matches_the_model(runner):
    errs = runner.check_attention(None, "")
    assert len(errs) == 3 and max(errs) < 1e-5


@pytest.mark.parametrize("method", ["l2norm", "snapkv", "pyramid"])
def test_compressed_decode_runs_with_the_right_budget(runner, method):
    enc = runner.encode(None, "")
    assert int(enc.image_mask.sum()) == TILES * PER_TILE and enc.next_position == 41
    pre = runner.prefill(enc, torch.ones_like(enc.image_mask), capture=True)
    cache = runner.compress(pre, method, 0.6)
    assert kv_tokens(cache) == pytest.approx(0.6 * 41, abs=1)
    assert runner.decode(pre, cache, enc.next_position, 5).n_tokens == 5
    assert kv_tokens(pre.cache) == 41            # the prefill cache is reusable


def test_pruned_visual_tokens_keep_their_positions(runner):
    enc = runner.encode(None, "")
    keep = runner.keep_mask(enc, 0.5, "uniform")
    pre = runner.prefill(enc, keep)
    assert pre.seq_len == 41 - TILES * PER_TILE // 2
    assert enc.position_ids[..., keep].max() == 40


def test_refed_last_token_reads_the_compressed_cache(runner):
    enc = runner.encode(None, "")
    pre = runner.prefill(enc, torch.ones_like(enc.image_mask), capture=True)
    full = runner.compress(pre, "snapkv", 1.0)
    again = runner.refeed_last(enc, pre, full)
    assert again.first_token == pre.first_token  # nothing dropped: same token
    assert again.first_conf["logprob"] == pytest.approx(pre.first_conf["logprob"], abs=1e-4)
    for k, ref in zip(full.key_cache, pre.cache.key_cache):
        assert torch.allclose(k, ref, atol=1e-4)  # the dropped slot was rebuilt
    small = runner.compress(pre, "pyramid", 0.6)  # a different length per layer
    n = kv_tokens(small)
    conf = runner.refeed_last(enc, pre, small).first_conf["logprob"]
    assert kv_tokens(small) == n and conf != pytest.approx(pre.first_conf["logprob"], abs=1e-4)
