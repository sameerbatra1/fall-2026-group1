"""Agent roles; import implementations so their registry entries are available."""

from .base import Agent, AgentError
from .critic import CRITIQUE_TEMPLATES, Critic, CriticNoNLI, CritiquePromptTemplate
from .debater import DEBATE_TEMPLATES, Debater, DebaterA, DebaterB
from .executor import EXECUTE_TEMPLATES, Executor
from .generator import TEMPLATES, Generator, PromptTemplate
from .judge import JUDGE_TEMPLATES, Judge
from .planner import PLAN_TEMPLATES, Planner
from .self_feedback import SelfFeedback
from .verifier import ATOMIC_FACTS_TEMPLATES, Verifier

__all__ = [
    "ATOMIC_FACTS_TEMPLATES",
    "CRITIQUE_TEMPLATES",
    "DEBATE_TEMPLATES",
    "EXECUTE_TEMPLATES",
    "JUDGE_TEMPLATES",
    "PLAN_TEMPLATES",
    "TEMPLATES",
    "Agent",
    "AgentError",
    "Critic",
    "CriticNoNLI",
    "CritiquePromptTemplate",
    "Debater",
    "DebaterA",
    "DebaterB",
    "Executor",
    "Generator",
    "Judge",
    "Planner",
    "PromptTemplate",
    "SelfFeedback",
    "Verifier",
]
