"""The Generator's prompt and message contract, and T0 end to end against a canned client.

T1's self-feedback, the Generator's refine step and the T1 loop are in ``test_self_refine.py``.
"""

from __future__ import annotations

import pytest
from factagent_bench.agents import TEMPLATES, AgentError, Generator
from factagent_bench.config import (
    AgentConfig,
    ConfigError,
    SamplingConfig,
    ServingConfig,
    TopologyConfig,
)
from factagent_bench.registry import AGENTS, TOPOLOGIES
from factagent_bench.serving import BackboneSpec, ChatClient, Completion
from factagent_bench.topologies import SingleAgent, TopologyError
from factagent_bench.types import AgentState, Example, Message, TokenCost, TopologyResult

BACKBONE = BackboneSpec(
    name="fake-backbone",
    hf_path="org/fake",
    hf_revision="a" * 40,
    gated=False,
    quantization="bitsandbytes",
    max_model_len=2809,
)


class CannedClient(ChatClient):
    """Returns one scripted completion and records every prompt and seed it was sent."""

    def __init__(self, text="A one-sentence summary.", finish_reason="stop"):
        super().__init__(ServingConfig(), SamplingConfig(), BACKBONE)
        self.text = text
        self.finish_reason = finish_reason
        self.calls: list[tuple[str, int | None]] = []

    def complete(self, prompt, seed=None):
        self.calls.append((prompt, seed))
        return Completion(
            text=self.text,
            token_cost=TokenCost(prompt_tokens=120, completion_tokens=18),
            latency_s=0.5,
            finish_reason=self.finish_reason,
        )


def _example(source="The council voted to close the {old} library in Zürich."):
    return Example(
        id="x1",
        tier=1,
        task="summarization",
        source=source,
        evidence=source,
        reference="The library will close.",
    )


def _generator(client, seed=2):
    return Generator(AgentConfig(dataset="tier1_xsum", seed=seed), client)


class TestGenerator:
    def test_prompt_is_exactly_the_d016_wording_then_the_article(self):
        client = CannedClient()
        _generator(client).act(AgentState(example=_example(), history=(), round_index=0))
        prompt, _ = client.calls[0]
        assert prompt == (
            "Summarize the following article in one sentence:\n\n"
            "The council voted to close the {old} library in Zürich."
        )

    def test_cnndm_prompt_is_exactly_the_d037_wording_then_the_article(self):
        client = CannedClient()
        generator = Generator(AgentConfig(dataset="tier1_cnndm", seed=0), client)
        generator.act(AgentState(example=_example(), history=(), round_index=0))
        prompt, _ = client.calls[0]
        assert prompt == (
            "Summarize the following article in three sentences:\n\n"
            "The council voted to close the {old} library in Zürich."
        )
        assert dict(generator.prompt_templates) == {
            "cnndm_three_sentences": "cnndm_three_sentences@v1"
        }

    def test_samsum_prompt_is_exactly_the_d043_wording_then_the_dialogue(self):
        client = CannedClient()
        generator = Generator(AgentConfig(dataset="tier1_samsum", seed=0), client)
        generator.act(AgentState(example=_example(), history=(), round_index=0))
        prompt, _ = client.calls[0]
        assert prompt == (
            "Generate a summary of the following dialogue snippet:\n\n"
            "The council voted to close the {old} library in Zürich."
        )
        assert dict(generator.prompt_templates) == {
            "samsum_dialogue_snippet": "samsum_dialogue_snippet@v1"
        }

    def test_every_call_carries_the_run_seed(self):
        client = CannedClient()
        generator = _generator(client, seed=2)
        for _ in range(2):
            generator.act(AgentState(example=_example(), history=(), round_index=0))
        assert [seed for _, seed in client.calls] == [2, 2]

    def test_message_carries_text_cost_latency_and_finish_reason(self):
        message = _generator(CannedClient(finish_reason="length")).act(
            AgentState(example=_example(), history=(), round_index=0)
        )
        assert message.role == "generator"
        assert message.content == "A one-sentence summary."
        assert message.token_cost == TokenCost(120, 18)
        assert message.latency_s == 0.5
        assert message.finish_reason == "length"

    def test_blank_model_output_is_passed_through_not_hidden(self):
        message = _generator(CannedClient(text="")).act(
            AgentState(example=_example(), history=(), round_index=0)
        )
        assert message.content == ""

    def test_template_versions_are_reported(self):
        assert dict(_generator(CannedClient()).prompt_templates) == {
            "xsum_one_sentence": "xsum_one_sentence@v1",
            "xsum_self_refine": "xsum_self_refine@v1",
        }
        assert TEMPLATES["tier1_xsum"].version == "v1"

    def test_dataset_without_a_template_is_refused(self):
        with pytest.raises(AgentError, match="no Generator prompt template"):
            Generator(AgentConfig(dataset="cnn_dailymail", seed=0), CannedClient())

    @pytest.mark.parametrize("kwargs", [{"dataset": "", "seed": 0}, {"dataset": "x", "seed": -1}])
    def test_agent_config_is_validated(self, kwargs):
        with pytest.raises(ConfigError):
            AgentConfig(**kwargs)


class TestSingleAgent:
    def test_one_call_one_round_and_a_complete_result(self):
        client = CannedClient()
        topology = SingleAgent(TopologyConfig(name="t0_single_agent"))
        result = topology.run(_example(), {"generator": _generator(client)})
        assert isinstance(result, TopologyResult)
        assert len(client.calls) == 1
        assert result.output == "A one-sentence summary."
        assert result.token_cost == TokenCost(120, 18)
        assert result.n_rounds == 1 and result.converged is True
        assert len(result.trace) == 1 and result.trace[0].role == "generator"
        assert result.wall_clock_s >= 0
        assert result.finish_reason == "stop"

    def test_missing_generator_is_an_error(self):
        with pytest.raises(TopologyError, match="generator"):
            SingleAgent(TopologyConfig(name="t0_single_agent")).run(_example(), {})

    def test_assemble_rejects_an_output_message_not_in_the_trace(self):
        topology = SingleAgent(TopologyConfig(name="t0_single_agent"))
        kept, other = _message("generator", "kept"), _message("generator", "not kept")
        with pytest.raises(TopologyError, match="not in the trace"):
            topology._assemble(other, (kept,), n_rounds=1, converged=True, started=0.0)


def _message(role, content, round_index=0):
    return Message(role, content, round_index, TokenCost(1, 1), 0.0, "stop")


def test_roles_and_topologies_are_registered():
    assert AGENTS.get("generator") is Generator
    assert TOPOLOGIES.get("t0_single_agent") is SingleAgent
