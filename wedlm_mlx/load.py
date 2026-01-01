"""Load WeDLM models with MLX."""

import sys
from pathlib import Path
from typing import Optional, Tuple

import mlx.core as mx
from mlx_lm import utils as mlx_utils
from transformers import AutoTokenizer


def load(
    path_or_hf_repo: str,
    tokenizer_config: dict = {},
    model_config: dict = {},
    lazy: bool = False,
) -> Tuple:
    """Load a WeDLM model.

    This function registers the wedlm model type with mlx-lm before loading.

    Args:
        path_or_hf_repo: Local path or HuggingFace repo ID
        tokenizer_config: Tokenizer configuration overrides
        model_config: Model configuration overrides
        lazy: Whether to lazy-load weights

    Returns:
        Tuple of (model, tokenizer)
    """
    # Import our model classes
    from .models import wedlm

    # Register wedlm model type with mlx-lm
    # This patches the model lookup so mlx_lm.load() finds our model
    sys.modules["mlx_lm.models.wedlm"] = wedlm

    # Now use standard mlx-lm load
    from mlx_lm import load as mlx_load
    return mlx_load(
        path_or_hf_repo,
        tokenizer_config=tokenizer_config,
        model_config=model_config,
        lazy=lazy,
    )


def load_model(
    path_or_hf_repo: str,
    model_config: dict = {},
    lazy: bool = False,
):
    """Load just the model (no tokenizer).

    Args:
        path_or_hf_repo: Local path or HuggingFace repo ID
        model_config: Model configuration overrides
        lazy: Whether to lazy-load weights

    Returns:
        Tuple of (model, config)
    """
    from .models import wedlm
    sys.modules["mlx_lm.models.wedlm"] = wedlm

    from mlx_lm.utils import load_model as mlx_load_model
    return mlx_load_model(path_or_hf_repo, lazy=lazy, model_config=model_config)
