"""Agent roles; import implementations so their registry entries are available."""

from .base import Agent, AgentError
from .critic import CRITIQUE_TEMPLATES, Critic, CritiquePromptTemplate
from .generator import TEMPLATES, Generator, PromptTemplate

__all__ = [
    "CRITIQUE_TEMPLATES",
    "TEMPLATES",
    "Agent",
    "AgentError",
    "Critic",
    "CritiquePromptTemplate",
    "Generator",
    "PromptTemplate",
]
