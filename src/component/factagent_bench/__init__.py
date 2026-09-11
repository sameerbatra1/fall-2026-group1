"""FactAgent-Bench: do multi-agent critique and debate pipelines improve factual consistency?

The package is organised around six extension points, each an abstract base class with a
registry. All experiment parameters live in ``src/configs/``; every run writes a full
``runs/<run_id>/``.
"""

from __future__ import annotations

from .config import (
    ConfigError,
    DataConfig,
    ExperimentConfig,
    LoggingConfig,
    RunConfig,
    SeedingConfig,
    load_config,
    to_dict,
)
from .datasets import DatasetAdapter, DatasetError
from .logging_utils import configure_logging, get_logger
from .registry import (
    AGENTS,
    DATASETS,
    METRICS,
    REWARDS,
    SERVING,
    TOPOLOGIES,
    Registry,
    RegistryError,
)
from .run import MetricsWriter, RunDirectory, make_run_id
from .seeding import set_seed
from .types import AgentSet, AgentState, Example, Message, TokenCost, TopologyResult

__all__ = [
    "AGENTS",
    "AgentSet",
    "AgentState",
    "ConfigError",
    "DATASETS",
    "DataConfig",
    "DatasetAdapter",
    "DatasetError",
    "Example",
    "ExperimentConfig",
    "LoggingConfig",
    "METRICS",
    "Message",
    "MetricsWriter",
    "REWARDS",
    "Registry",
    "RegistryError",
    "RunConfig",
    "RunDirectory",
    "SERVING",
    "SeedingConfig",
    "TOPOLOGIES",
    "TokenCost",
    "TopologyResult",
    "configure_logging",
    "get_logger",
    "load_config",
    "make_run_id",
    "set_seed",
    "to_dict",
]
