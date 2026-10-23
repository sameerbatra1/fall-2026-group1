"""Metrics: factual consistency and NLG quality, one registered class per metric (D-022).

Importing this package registers every metric it holds. Heavy scorer libraries are imported inside
each metric's constructor, so importing the package loads no models and downloads nothing.
"""

from .alignscore import AlignScore
from .base import Metric, MetricError
from .bertscore import BertScore
from .citation_markers import remove_citations
from .factcc import FactCC
from .minicheck import MiniCheck
from .rouge import RougeL
from .summac import SummaC
from .worked_example_overlap import WorkedExampleOverlap

__all__ = [
    "AlignScore",
    "BertScore",
    "FactCC",
    "Metric",
    "MetricError",
    "MiniCheck",
    "RougeL",
    "SummaC",
    "WorkedExampleOverlap",
    "remove_citations",
]
