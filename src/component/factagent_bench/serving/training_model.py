"""Loading a backbone for QLoRA training: the same 4-bit NF4 base that serving uses (D-008, D-041).

Serving quantizes in flight inside vLLM; training loads the same pinned checkpoint through
transformers and bitsandbytes instead, with the format taken from the training config. Keeping the
loader here keeps quantization decided in ``serving/`` alone (AGENTS.md §4.1).
"""

from __future__ import annotations

from typing import Any

from ..config import TrainingConfig
from ..logging_utils import get_logger
from .backbones import BackboneSpec
from .base import ServingError

__all__ = ["load_4bit_model", "load_training_model"]

logger = get_logger(__name__)

#: The registry's quantization method this loader reproduces for training.
_BITSANDBYTES = "bitsandbytes"


def load_training_model(backbone: BackboneSpec, cfg: TrainingConfig) -> tuple[Any, Any]:
    """Load a backbone in 4-bit, with its tokenizer, at the registry's pinned revision.

    Args:
        backbone: The registry row to load.
        cfg: Training configuration; supplies the 4-bit format and compute dtype.

    Returns:
        ``(model, tokenizer)``: the quantized causal LM on the current CUDA device, and its
        tokenizer. The LoRA adapter is added later, by the trainer.

    Raises:
        ServingError: If the backbone is not served with bitsandbytes or no GPU is available;
            4-bit bitsandbytes weights need CUDA.
    """
    return load_4bit_model(backbone, cfg.quant_type, cfg.double_quant, cfg.compute_dtype)


def load_4bit_model(
    backbone: BackboneSpec,
    quant_type: str,
    double_quant: bool,
    compute_dtype: str,
    local_dir: str | None = None,
    attn_implementation: str | None = None,
) -> tuple[Any, Any]:
    """Load a backbone, or an edited copy of it, in 4-bit on the current CUDA device.

    Args:
        backbone: The registry row; its quantization must be bitsandbytes.
        quant_type: bitsandbytes 4-bit format, as serving uses (D-008, D-041).
        double_quant: Whether the quantization constants are quantized too.
        compute_dtype: Dtype the 4-bit layers compute in.
        local_dir: A checkpoint directory to load in place of the pinned repository, such as an
            edited checkpoint (T6, D-200); None loads the registry's repository and revision.
        attn_implementation: transformers attention implementation, or None for its default.
            ``eager`` is the one that can return attention weights.

    Returns:
        ``(model, tokenizer)``.

    Raises:
        ServingError: If the backbone is not served with bitsandbytes or no GPU is available.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if backbone.quantization != _BITSANDBYTES:
        raise ServingError(
            f"{backbone.name} is served with {backbone.quantization!r}; only "
            f"{_BITSANDBYTES!r} backbones load in 4-bit here, so the loaded base matches the "
            "served one (D-008)"
        )
    if not torch.cuda.is_available():
        raise ServingError("4-bit loading needs a CUDA device; none is available")
    dtype = getattr(torch, compute_dtype)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=quant_type,
        bnb_4bit_use_double_quant=double_quant,
        bnb_4bit_compute_dtype=dtype,
    )
    source = (
        {"pretrained_model_name_or_path": local_dir}
        if local_dir
        else {
            "pretrained_model_name_or_path": backbone.hf_path,
            "revision": backbone.hf_revision,
        }
    )
    extra = {} if attn_implementation is None else {"attn_implementation": attn_implementation}
    model = AutoModelForCausalLM.from_pretrained(
        **source,
        quantization_config=quantization,
        dtype=dtype,
        device_map={"": torch.cuda.current_device()},
        **extra,
    )
    tokenizer = AutoTokenizer.from_pretrained(**source)
    logger.info(
        "loaded %s @ %s in 4-bit %s, double quant %s, compute %s",
        local_dir or backbone.hf_path,
        "local" if local_dir else backbone.hf_revision,
        quant_type,
        double_quant,
        compute_dtype,
    )
    return model, tokenizer
