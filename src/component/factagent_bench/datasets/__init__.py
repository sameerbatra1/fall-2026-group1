"""Dataset adapters; import implementations so their registry entries are available."""

from .asqa import ASQAAdapter, ASQATrainAdapter
from .base import DatasetAdapter, DatasetError
from .cnndm import CnnDailyMailAdapter
from .ragtruth import (
    RAGTruthAdapter,
    RAGTruthData2txtAdapter,
    RAGTruthFiles,
    RAGTruthQAAdapter,
    RAGTruthSummaryAdapter,
)
from .samsum import SAMSumAdapter
from .xsum import XSumAdapter

__all__ = [
    "ASQAAdapter",
    "ASQATrainAdapter",
    "CnnDailyMailAdapter",
    "DatasetAdapter",
    "DatasetError",
    "RAGTruthAdapter",
    "RAGTruthData2txtAdapter",
    "RAGTruthFiles",
    "RAGTruthQAAdapter",
    "RAGTruthSummaryAdapter",
    "SAMSumAdapter",
    "XSumAdapter",
]
