"""Agent roles; import implementations so their registry entries are available."""

from .base import Agent, AgentError
from .generator import TEMPLATES, Generator, PromptTemplate
from .self_feedback import SelfFeedback

__all__ = ["TEMPLATES", "Agent", "AgentError", "Generator", "PromptTemplate", "SelfFeedback"]
