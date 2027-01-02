"""Sensible default max-output and context ceiling hints by architecture family."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OutputLimits:
    family: str
    default_context: int
    max_context_hint: int
    max_output_tokens: int
    input_reserve_tokens: int


_FAMILY_LIMITS: tuple[tuple[str, OutputLimits], ...] = (
    (
        "muse-glimmer",
        OutputLimits(
            family="muse-glimmer",
            default_context=32768,
            max_context_hint=1048576,
            max_output_tokens=32768,
            input_reserve_tokens=8192,
        ),
    ),
    (
        "qwen",
        OutputLimits(
            family="qwen",
            default_context=32768,
            max_context_hint=262144,
            max_output_tokens=32768,
            input_reserve_tokens=8192,
        ),
    ),
    (
        "llama",
        OutputLimits(
            family="llama",
            default_context=16384,
            max_context_hint=131072,
            max_output_tokens=16384,
            input_reserve_tokens=4096,
        ),
    ),
    (
        "deepseek",
        OutputLimits(
            family="deepseek",
            default_context=32768,
            max_context_hint=131072,
            max_output_tokens=32768,
            input_reserve_tokens=8192,
        ),
    ),
    (
        "gemma",
        OutputLimits(
            family="gemma",
            default_context=16384,
            max_context_hint=131072,
            max_output_tokens=16384,
            input_reserve_tokens=4096,
        ),
    ),
    (
        "mistral",
        OutputLimits(
            family="mistral",
            default_context=16384,
            max_context_hint=131072,
            max_output_tokens=16384,
            input_reserve_tokens=4096,
        ),
    ),
    (
        "phi",
        OutputLimits(
            family="phi",
            default_context=16384,
            max_context_hint=131072,
            max_output_tokens=8192,
            input_reserve_tokens=2048,
        ),
    ),
)

_DEFAULT_LIMITS = OutputLimits(
    family="generic",
    default_context=16384,
    max_context_hint=65536,
    max_output_tokens=8192,
    input_reserve_tokens=2048,
)


def get_output_limits(architecture: str | None = None, model_context_length: int | None = None) -> OutputLimits:
    """Return conservative output/context hints for a GGUF architecture family."""
    arch = str(architecture or "").strip().lower().replace("_", "-")
    chosen = _DEFAULT_LIMITS
    for prefix, limits in _FAMILY_LIMITS:
        if arch.startswith(prefix) or prefix in arch:
            chosen = limits
            break
    if model_context_length and model_context_length > 0:
        capped_hint = min(chosen.max_context_hint, int(model_context_length))
        capped_default = min(chosen.default_context, int(model_context_length))
        return OutputLimits(
            family=chosen.family,
            default_context=max(2048, capped_default),
            max_context_hint=max(2048, capped_hint),
            max_output_tokens=min(chosen.max_output_tokens, max(1024, capped_hint - chosen.input_reserve_tokens)),
            input_reserve_tokens=chosen.input_reserve_tokens,
        )
    return chosen
