"""What agent roles and topologies bind at construction."""

from __future__ import annotations

from dataclasses import dataclass

from .validation import ConfigError


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """What one agent role binds at construction.

    Built by the benchmark runner from a resolved ``ExperimentConfig`` rather than read from YAML:
    each value is already decided elsewhere, and repeating it in a file would let the two drift.

    Attributes:
        dataset: Registered dataset name. Selects the role's prompt template (D-016).
        seed: Per-request sampling seed sent with every model call; the run's seed (D-003).
        prompt_template: Name of the Generator's first-generation template, for a prompt other
            than the dataset's, from ``topology.prompt_template`` (D-208). None uses the
            dataset's template, as every evaluation does.
    """

    dataset: str
    seed: int
    prompt_template: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise ConfigError("agent dataset must be a non-empty string")
        if type(self.seed) is not int or self.seed < 0:
            raise ConfigError(f"agent seed must be a non-negative integer, got {self.seed!r}")
        _check_template_name("agent prompt_template", self.prompt_template)


@dataclass(frozen=True, slots=True)
class TopologyConfig:
    """What a topology binds at construction.

    Attributes:
        name: Registered topology name, as selected by ``--topology``.
        max_rounds: Maximum feedback-to-refine iterations for a multi-round topology; None for a
            single-pass topology. A multi-round topology refuses to run without it. Safe range:
            None or >= 1.
        requires_adapter: Whether the topology must be served with a LoRA adapter for the
            backbone (``serving.lora_adapters``). True only for T5, so that T5 can never run as
            the base model and be mistaken for T0 (D-111).
        requires_weight_edit: Whether the topology must be served from an edited checkpoint for
            the backbone (``serving.weight_edits``). True only for T6, so that T6 can never run
            as the base model and be mistaken for T0 (D-200).
        role_backbones: Which backbone fills each role, as ``role=backbone`` entries, for a
            topology whose roles run on different models (T3, D-174). Empty for every other
            topology: all roles then run on the cell's backbone.
        prompt_template: Name of a Generator template to send instead of the dataset's, for a
            prompt control such as D-208's; the run's name then carries it. None for every
            evaluation run.
        role_seed_offsets: Added to the run's seed for a role's requests, as ``role=offset``
            entries (D-242). Empty for every topology but homogeneous T3, whose two debaters
            share one backbone and one prompt and would otherwise sample identical text. Safe
            range: integers >= 0; a role not named gets 0.
    """

    name: str
    max_rounds: int | None = None
    requires_adapter: bool = False
    requires_weight_edit: bool = False
    role_backbones: tuple[str, ...] = ()
    prompt_template: str | None = None
    role_seed_offsets: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigError("topology name must be a non-empty string")
        rounds = self.max_rounds
        if rounds is not None and (type(rounds) is not int or rounds < 1):
            raise ConfigError(
                f"topology.max_rounds must be None or an integer >= 1, got {rounds!r}"
            )
        if not isinstance(self.requires_adapter, bool):
            raise ConfigError("topology.requires_adapter must be true or false")
        if not isinstance(self.requires_weight_edit, bool):
            raise ConfigError("topology.requires_weight_edit must be true or false")
        roles = [_split_role(entry)[0] for entry in self.role_backbones]
        if len(set(roles)) != len(roles):
            raise ConfigError(f"topology.role_backbones names a role twice: {roles}")
        _check_template_name("topology.prompt_template", self.prompt_template)
        offset_roles = list(self.seed_offset_by_role())
        if len(offset_roles) != len(self.role_seed_offsets):
            raise ConfigError(f"topology.role_seed_offsets names a role twice: {offset_roles}")

    def backbone_by_role(self) -> dict[str, str]:
        """``role_backbones`` as role name mapped to backbone name; empty when unset."""
        return dict(_split_role(entry) for entry in self.role_backbones)

    def seed_offset_by_role(self) -> dict[str, int]:
        """``role_seed_offsets`` as role name mapped to offset; empty when unset."""
        return dict(_split_offset(entry) for entry in self.role_seed_offsets)


def _split_offset(entry: str) -> tuple[str, int]:
    """``role=offset`` as the role and a non-negative integer offset."""
    role, sep, value = entry.partition("=") if isinstance(entry, str) else ("", "", "")
    try:
        offset = int(value.strip()) if sep and role.strip() else -1
    except ValueError:
        offset = -1
    if offset < 0:
        raise ConfigError(
            f"topology.role_seed_offsets entries must look like role=offset with an integer "
            f"offset >= 0, got {entry!r}"
        )
    return role.strip(), offset


def _split_role(entry: str) -> tuple[str, str]:
    """``role=backbone`` as its two stripped parts."""
    role, sep, backbone = entry.partition("=") if isinstance(entry, str) else ("", "", "")
    if not sep or not role.strip() or not backbone.strip():
        raise ConfigError(
            f"topology.role_backbones entries must look like role=backbone, got {entry!r}"
        )
    return role.strip(), backbone.strip()


def _check_template_name(field: str, value: str | None) -> None:
    """Refuse a template name that is not None or a non-empty string."""
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ConfigError(f"{field} must be None or a template name, got {value!r}")
