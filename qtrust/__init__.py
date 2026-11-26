"""Q-Trust and every baseline of the paper as one transformers-v5 attention plugin.

    from qtrust import load_pipeline_model, CompressionConfig
    model = load_pipeline_model("meta-llama/Llama-3.1-8B-Instruct")
    model.init_cache(CompressionConfig(compression_method="qtrust", observation_window=16, total_budget=128,
                                       recent_budget=16, tau=1.0, kernel=True))
    out = model.generate(input_ids, max_new_tokens=64)

See compress.py for the mechanism, scorers/ (Q-Trust: twohop.py) and selectors/ for the methods, and kernels.py for
the Triton kernels of the two Q-Trust score passes.
"""
from .compress import CompressedCache, CompressionConfig, attach_pipeline_api, load_pipeline_model, make_cache

__all__ = ["CompressedCache", "CompressionConfig", "attach_pipeline_api", "load_pipeline_model", "make_cache"]
