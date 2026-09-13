"""Agent roles; import implementations so their registry entries are available."""

from .base import Agent, AgentError
from .generator import TEMPLATES, Generator, PromptTemplate

__all__ = ["TEMPLATES", "Agent", "AgentError", "Generator", "PromptTemplate"]
