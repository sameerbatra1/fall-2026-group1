"""Dataset adapters; import implementations so their registry entries are available."""

from .base import DatasetAdapter, DatasetError
from .cnndm import CnnDailyMailAdapter
from .xsum import XSumAdapter

__all__ = ["CnnDailyMailAdapter", "DatasetAdapter", "DatasetError", "XSumAdapter"]
