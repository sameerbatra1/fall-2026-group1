"""T6: weight editing; T0's one call, served from a checkpoint the editor wrote (D-200)."""

from __future__ import annotations

from ..registry import TOPOLOGIES
from .t0_single_agent import SingleAgent

__all__ = ["WeightEditAgent"]


@TOPOLOGIES.register("t6_weight_edit")
class WeightEditAgent(SingleAgent):
    """One Generator call with T0's prompt, sent to the backbone whose weights were edited.

    The orchestration is T0's, unchanged: the editor's forward passes summarised practice
    articles with T0's exact prompt (``weightedit/forward.py``), so the edited model sees at
    inference the prompt its edits were checked on. What differs is the model behind the client:
    the topology config sets ``requires_weight_edit``, and serving loads the checkpoint named for
    the backbone in ``serving.weight_edits`` (D-200). Registered under its own name so that every
    T6 result is labelled T6 (AGENTS.md §4.4).
    """
