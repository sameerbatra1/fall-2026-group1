"""The Generator's prompt and message contract, and T0 end to end against a canned client."""

from __future__ import annotations

import pytest
from factagent_bench.agents import TEMPLATES, AgentError, Generator
from factagent_bench.agents.generator import REFINE_TEMPLATES
from factagent_bench.config import (
    AgentConfig,
    ConfigError,
    SamplingConfig,
    ServingConfig,
    TopologyConfig,
)
from factagent_bench.registry import AGENTS, TOPOLOGIES
from factagent_bench.serving import BackboneSpec, ChatClient, Completion
from factagent_bench.topologies import SelfRefine, SingleAgent, TopologyError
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
            "cnndm_three_sentences": "cnndm_three_sentences@v1",
            "cnndm_self_check_revise": "cnndm_self_check_revise@v1",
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

    def test_template_version_is_reported(self):
        assert TEMPLATES["tier1_xsum"].version == "v1"

    def test_dataset_without_a_template_is_refused(self):
        with pytest.raises(AgentError, match="no Generator prompt template"):
            Generator(AgentConfig(dataset="cnn_dailymail", seed=0), CannedClient())

    @pytest.mark.parametrize("kwargs", [{"dataset": "", "seed": 0}, {"dataset": "x", "seed": -1}])
    def test_agent_config_is_validated(self, kwargs):
        with pytest.raises(ConfigError):
            AgentConfig(**kwargs)

    def test_round_zero_ignores_history_and_uses_the_initial_template(self):
        client = CannedClient()
        draft = Message(
            role="generator",
            content="stale draft",
            round_index=0,
            token_cost=TokenCost(1, 1),
            latency_s=0.0,
        )
        _generator(client).act(AgentState(example=_example(), history=(draft,), round_index=0))
        prompt, _ = client.calls[0]
        assert "Check the summary" not in prompt

    def test_refine_prompt_is_the_d042_wording_with_article_and_previous_output(self):
        client = CannedClient()
        draft = Message(
            role="generator",
            content="A flawed one-sentence summary.",
            round_index=0,
            token_cost=TokenCost(120, 18),
            latency_s=0.5,
        )
        _generator(client).act(AgentState(example=_example(), history=(draft,), round_index=1))
        prompt, _ = client.calls[0]
        assert prompt == (
            "Check the summary below against the article for factual errors, then give a "
            "corrected one-sentence summary. Reply with only the corrected summary.\n\n"
            "Article:\n"
            "The council voted to close the {old} library in Zürich.\n\n"
            "Summary:\n"
            "A flawed one-sentence summary."
        )

    def test_refine_round_without_history_is_an_error(self):
        with pytest.raises(AgentError, match="previous message"):
            _generator(CannedClient()).act(
                AgentState(example=_example(), history=(), round_index=1)
            )

    def test_refine_round_without_a_template_for_the_dataset_is_an_error(self):
        assert "tier1_xsum_no_refine" not in REFINE_TEMPLATES
        generator = Generator(AgentConfig(dataset="tier1_xsum", seed=0), CannedClient())
        generator._dataset = "tier1_xsum_no_refine"
        generator._refine_template = None
        draft = Message(
            role="generator", content="x", round_index=0, token_cost=TokenCost(1, 1), latency_s=0.0
        )
        with pytest.raises(AgentError, match="no Generator refine template"):
            generator.act(AgentState(example=_example(), history=(draft,), round_index=1))

    def test_refine_template_version_is_reported_alongside_the_initial_one(self):
        assert dict(_generator(CannedClient()).prompt_templates) == {
            "xsum_one_sentence": "xsum_one_sentence@v1",
            "xsum_self_check_revise": "xsum_self_check_revise@v1",
        }
        assert REFINE_TEMPLATES["tier1_xsum"].version == "v1"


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

    def test_missing_generator_is_an_error(self):
        with pytest.raises(TopologyError, match="generator"):
            SingleAgent(TopologyConfig(name="t0_single_agent")).run(_example(), {})


class TestSelfRefine:
    def test_two_calls_two_rounds_summed_cost_and_ordered_trace(self):
        client = CannedClient()
        topology = SelfRefine(TopologyConfig(name="t1_self_refine"))
        result = topology.run(_example(), {"generator": _generator(client)})
        assert isinstance(result, TopologyResult)
        assert len(client.calls) == 2
        assert result.output == "A one-sentence summary."
        assert result.token_cost == TokenCost(240, 36)
        assert result.n_rounds == 2 and result.converged is True
        assert [m.round_index for m in result.trace] == [0, 1]
        assert result.wall_clock_s >= 0

    def test_second_call_sends_the_first_calls_output_back(self):
        client = CannedClient(text="draft summary")
        SelfRefine(TopologyConfig(name="t1_self_refine")).run(
            _example(), {"generator": _generator(client)}
        )
        second_prompt, _ = client.calls[1]
        assert "draft summary" in second_prompt

    def test_missing_generator_is_an_error(self):
        with pytest.raises(TopologyError, match="generator"):
            SelfRefine(TopologyConfig(name="t1_self_refine")).run(_example(), {})


def test_generator_and_topologies_are_registered():
    assert AGENTS.get("generator") is Generator
    assert TOPOLOGIES.get("t0_single_agent") is SingleAgent
    assert TOPOLOGIES.get("t1_self_refine") is SelfRefine
