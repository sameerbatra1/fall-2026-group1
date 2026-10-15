"""The Generator, Feedback and Refiner contracts, and T0 and T1 end to end against fake clients."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from factagent_bench.agents import TEMPLATES, AgentError, Generator, Refiner, SelfFeedback
from factagent_bench.agents.self_refine import (
    FEEDBACK_TEMPLATES,
    REFINE_TEMPLATES,
    XSUM_FEW_SHOT,
    XSUM_REFINE,
    XSUM_SELF_FEEDBACK,
    is_no_feedback,
)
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

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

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

    def test_template_version_is_reported(self):
        assert dict(_generator(CannedClient()).prompt_templates) == {
            "xsum_one_sentence": "xsum_one_sentence@v1"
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


class ScriptedClient(ChatClient):
    """Returns the scripted replies in order, each call costing a little more than the last."""

    def __init__(self, replies):
        super().__init__(ServingConfig(), SamplingConfig(), BACKBONE)
        self.replies = list(replies)
        self.calls: list[tuple[str, int | None]] = []

    def complete(self, prompt, seed=None):
        self.calls.append((prompt, seed))
        n = len(self.calls)
        return Completion(
            text=self.replies[n - 1],
            token_cost=TokenCost(prompt_tokens=100 * n, completion_tokens=n),
            latency_s=0.1,
            finish_reason="stop",
        )


def _message(role, content, round_index=0):
    return Message(role, content, round_index, TokenCost(1, 1), 0.0, "stop")


def _self_refine_agents(client, seed=2):
    cfg = AgentConfig(dataset="tier1_xsum", seed=seed)
    return {
        "generator": Generator(cfg, client),
        "feedback": SelfFeedback(cfg, client),
        "refiner": Refiner(cfg, client),
    }


def _self_refine(max_rounds=4):
    return SelfRefine(TopologyConfig(name="t1_self_refine", max_rounds=max_rounds))


class TestSelfRefinePrompts:
    def test_demonstrations_come_from_the_train_split_not_the_eval_sample(self):
        sample = yaml.safe_load((CONFIGS / "data" / "tier1_xsum_sample.yaml").read_text())
        assert not {d.xsum_id for d in XSUM_FEW_SHOT} & set(sample["data"]["sample_ids"])

    def test_feedback_demonstrations_include_a_none_and_refine_ones_do_not(self):
        assert any(is_no_feedback(d.feedback) for d in XSUM_SELF_FEEDBACK.examples)
        assert all(d.rewrite for d in XSUM_REFINE.examples)

    def test_quoted_feedback_phrases_are_in_their_demonstration_summary(self):
        for demo in XSUM_FEW_SHOT:
            if is_no_feedback(demo.feedback):
                continue
            for line in demo.feedback.splitlines():
                assert line.startswith('- "') and line.endswith('"')
                assert line[3:-1] in demo.summary

    def test_feedback_prompt_ends_with_the_article_and_summary_under_review(self):
        prompt = XSUM_SELF_FEEDBACK.render(_example(), "The library closed.")
        assert prompt.startswith(XSUM_SELF_FEEDBACK.instruction + "\n\n")
        assert prompt.endswith(
            "Article:\nThe council voted to close the {old} library in Zürich.\n\n"
            "Summary:\nThe library closed.\n\nFeedback:"
        )
        assert all(d.article in prompt for d in XSUM_FEW_SHOT)

    def test_refine_prompt_carries_every_earlier_summary_and_its_feedback(self):
        prompt = XSUM_REFINE.render(_example(), [("first", '- "a"'), ("second", '- "b"')])
        assert prompt.startswith(
            "Rewrite the summary using the feedback. Reply with only the rewritten one-sentence "
            "summary.\n\n"
        )
        assert prompt.endswith(
            "Article:\nThe council voted to close the {old} library in Zürich.\n\n"
            'Summary 1:\nfirst\n\nFeedback 1:\n- "a"\n\n'
            'Summary 2:\nsecond\n\nFeedback 2:\n- "b"\n\n'
            "Rewritten summary:"
        )
        assert "corrected" not in prompt

    @pytest.mark.parametrize("text", ["NONE", " none. ", "**NONE**", '"None"', "NONE.\n"])
    def test_none_is_recognised_with_light_formatting(self, text):
        assert is_no_feedback(text)

    @pytest.mark.parametrize("text", ['- "Zürich"', 'NONE except "Zürich"', "", "No errors."])
    def test_anything_else_is_feedback(self, text):
        assert not is_no_feedback(text)

    def test_template_versions_are_reported(self):
        cfg = AgentConfig(dataset="tier1_xsum", seed=0)
        assert dict(SelfFeedback(cfg, CannedClient()).prompt_templates) == {
            "xsum_self_feedback": "xsum_self_feedback@v1"
        }
        assert dict(Refiner(cfg, CannedClient()).prompt_templates) == {
            "xsum_self_check_revise": "xsum_self_check_revise@v2"
        }

    def test_dataset_without_demonstrations_is_refused(self):
        cfg = AgentConfig(dataset="tier1_cnndm", seed=0)
        assert "tier1_cnndm" not in FEEDBACK_TEMPLATES and "tier1_cnndm" not in REFINE_TEMPLATES
        with pytest.raises(AgentError, match="no feedback prompt template"):
            SelfFeedback(cfg, CannedClient())
        with pytest.raises(AgentError, match="no refiner prompt template"):
            Refiner(cfg, CannedClient())

    def test_feedback_needs_a_summary_last(self):
        agent = SelfFeedback(AgentConfig(dataset="tier1_xsum", seed=0), CannedClient())
        for history in [(), (_message("generator", "s"), _message("feedback", "f", 1))]:
            with pytest.raises(AgentError, match="summary"):
                agent.act(AgentState(example=_example(), history=history, round_index=1))

    def test_refiner_needs_summary_and_feedback_alternating(self):
        agent = Refiner(AgentConfig(dataset="tier1_xsum", seed=0), CannedClient())
        bad = [
            (),
            (_message("generator", "s"),),
            (_message("generator", "s"), _message("refiner", "r", 1)),
        ]
        for history in bad:
            with pytest.raises(AgentError, match="alternating"):
                agent.act(AgentState(example=_example(), history=history, round_index=1))


class TestSelfRefine:
    def test_stops_on_none_with_the_draft_as_output(self):
        client = ScriptedClient(["the draft", "NONE"])
        result = _self_refine().run(_example(), _self_refine_agents(client))
        assert len(client.calls) == 2
        assert result.output == "the draft"
        assert result.converged is True and result.n_rounds == 1
        assert [(m.role, m.round_index) for m in result.trace] == [
            ("generator", 0),
            ("feedback", 1),
        ]

    def test_stops_on_none_after_a_refine(self):
        client = ScriptedClient(["the draft", '- "draft"', "the rewrite", "NONE"])
        result = _self_refine().run(_example(), _self_refine_agents(client))
        assert result.output == "the rewrite"
        assert result.converged is True and result.n_rounds == 2

    def test_four_rounds_without_none_is_not_converged_and_makes_nine_calls(self):
        replies = ["s0"] + [r for i in range(1, 5) for r in (f'- "s{i - 1}"', f"s{i}")]
        client = ScriptedClient(replies)
        result = _self_refine().run(_example(), _self_refine_agents(client))
        assert len(client.calls) == 9
        assert result.output == "s4"
        assert result.converged is False and result.n_rounds == 4
        assert [m.round_index for m in result.trace] == [0, 1, 1, 2, 2, 3, 3, 4, 4]
        assert [m.role for m in result.trace[-2:]] == ["feedback", "refiner"]

    def test_max_rounds_is_taken_from_the_config(self):
        client = ScriptedClient(["s0", "- x", "s1", "- y", "s2"])
        result = _self_refine(max_rounds=2).run(_example(), _self_refine_agents(client))
        assert len(client.calls) == 5 and result.n_rounds == 2 and result.converged is False

    def test_draft_is_exactly_the_t0_prompt(self):
        t0, t1 = CannedClient(), ScriptedClient(["s0", "NONE"])
        SingleAgent(TopologyConfig(name="t0_single_agent")).run(
            _example(), {"generator": _generator(t0)}
        )
        _self_refine().run(_example(), _self_refine_agents(t1))
        assert t1.calls[0] == t0.calls[0]

    def test_history_is_passed_in(self):
        client = ScriptedClient(["s0", '- "fb1"', "s1", '- "fb2"', "s2", "NONE"])
        _self_refine().run(_example(), _self_refine_agents(client))
        prompts = [prompt for prompt, _ in client.calls]
        assert prompts[1].endswith("Summary:\ns0\n\nFeedback:")
        assert prompts[3].endswith("Summary:\ns1\n\nFeedback:")
        assert prompts[4].endswith(
            'Summary 1:\ns0\n\nFeedback 1:\n- "fb1"\n\n'
            'Summary 2:\ns1\n\nFeedback 2:\n- "fb2"\n\n'
            "Rewritten summary:"
        )
        assert prompts[5].endswith("Summary:\ns2\n\nFeedback:")

    def test_tokens_are_summed_over_all_calls(self):
        client = ScriptedClient(["s0", "- x", "s1", "NONE"])
        result = _self_refine().run(_example(), _self_refine_agents(client))
        assert result.token_cost == TokenCost(100 + 200 + 300 + 400, 1 + 2 + 3 + 4)
        assert result.token_cost == sum(
            (m.token_cost for m in result.trace), start=TokenCost.zero()
        )

    def test_every_call_carries_the_run_seed(self):
        client = ScriptedClient(["s0", "- x", "s1", "NONE"])
        _self_refine().run(_example(), _self_refine_agents(client, seed=7))
        assert {seed for _, seed in client.calls} == {7}

    def test_missing_max_rounds_is_refused(self):
        with pytest.raises(TopologyError, match="max_rounds"):
            SelfRefine(TopologyConfig(name="t1_self_refine"))

    def test_missing_role_is_an_error(self):
        agents = _self_refine_agents(CannedClient())
        del agents["refiner"]
        with pytest.raises(TopologyError, match="refiner"):
            _self_refine().run(_example(), agents)


def test_roles_and_topologies_are_registered():
    assert AGENTS.get("generator") is Generator
    assert AGENTS.get("feedback") is SelfFeedback
    assert AGENTS.get("refiner") is Refiner
    assert TOPOLOGIES.get("t0_single_agent") is SingleAgent
    assert TOPOLOGIES.get("t1_self_refine") is SelfRefine
