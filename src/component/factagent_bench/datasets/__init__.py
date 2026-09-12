"""Dataset adapters; import implementations so their registry entries are available."""

from .base import DatasetAdapter, DatasetError
from .xsum import XSumAdapter

__all__ = ["DatasetAdapter", "DatasetError", "XSumAdapter"]
