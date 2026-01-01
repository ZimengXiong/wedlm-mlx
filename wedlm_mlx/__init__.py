"""WeDLM-MLX: MLX implementation of WeDLM for Apple Silicon."""

from .wedlm_generate import wedlm_generate
from .wedlm_decoder import WeDLMDecoder, WeDLMState, create_decoder
from .wedlm_sampler import WeDLMSampler, WeDLMSamplerParams, create_sampler
from .models.wedlm import Model, ModelArgs
from .models.wedlm_cache import WeDLMKVCache, make_wedlm_cache

__version__ = "0.1.0"

__all__ = [
    "wedlm_generate",
    "WeDLMDecoder",
    "WeDLMState",
    "create_decoder",
    "WeDLMSampler",
    "WeDLMSamplerParams",
    "create_sampler",
    "Model",
    "ModelArgs",
    "WeDLMKVCache",
    "make_wedlm_cache",
]
