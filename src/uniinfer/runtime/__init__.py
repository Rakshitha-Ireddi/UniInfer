from .base import VLMRunner
from .idefics3 import Idefics3Runner
from .qwen25vl import DEFAULT_MODEL, QwenVLRunner

__all__ = ["Idefics3Runner", "QwenVLRunner", "VLMRunner", "load_runner"]


def load_runner(model_id: str = DEFAULT_MODEL, **kwargs) -> VLMRunner:
    """The runner for a Hugging Face model id, chosen by its `model_type`."""
    from transformers import AutoConfig

    kind = AutoConfig.from_pretrained(model_id).model_type
    runners = {"qwen2_5_vl": QwenVLRunner, "smolvlm": Idefics3Runner, "idefics3": Idefics3Runner}
    if kind not in runners:
        raise ValueError(f"no runner for model type {kind!r} (have: {', '.join(runners)})")
    return runners[kind](model_id, **kwargs)
