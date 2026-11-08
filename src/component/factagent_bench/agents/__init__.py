"""Agent roles; import implementations so their registry entries are available."""

from .base import Agent, AgentError
from .critic import CRITIQUE_TEMPLATES, Critic, CriticNoNLI, CritiquePromptTemplate
from .debater import DEBATE_TEMPLATES, Debater, DebaterA, DebaterB
from .generator import TEMPLATES, Generator, PromptTemplate
from .judge import JUDGE_TEMPLATES, Judge
from .self_feedback import SelfFeedback

__all__ = [
    "CRITIQUE_TEMPLATES",
    "DEBATE_TEMPLATES",
    "JUDGE_TEMPLATES",
    "TEMPLATES",
    "Agent",
    "AgentError",
    "Critic",
    "CriticNoNLI",
    "CritiquePromptTemplate",
    "Debater",
    "DebaterA",
    "DebaterB",
    "Generator",
    "Judge",
    "PromptTemplate",
    "SelfFeedback",
]
