"""The Critic's prompt and tool-use contract, T2 end to end, and the NLI tool's pure logic.

Uses a fake NLI tool throughout (injected via Critic's ``tool`` parameter) so nothing here loads
the real DeBERTa checkpoint -- that needs ``transformers``, which real-model tests across this
suite gate behind ``@pytest.mark.gpu`` rather than requiring in the default CPU run.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from factagent_bench.agents import CRITIQUE_TEMPLATES, Critic, CriticNoNLI, Generator
from factagent_bench.agents.critic import (
    CNNDM_CRITIQUE,
    NO_PROBLEMS_PHRASE,
    RAGTRUTH_QA_FALLBACK,
    XSUM_CRITIQUE,
)
from factagent_bench.agents.generator import CRITIQUE_REVISE_TEMPLATES
from factagent_bench.agents.tools import (
    NLIFactCheckTool,
    WeakClaim,
    classify_claim,
    rank_entailment,
)
from factagent_bench.config import AgentConfig, TopologyConfig, load_config
from factagent_bench.registry import AGENTS, TOPOLOGIES
from factagent_bench.serving import BackboneSpec
from factagent_bench.topologies import CritiqueRevise, CritiqueReviseNoNLI, TopologyError
from factagent_bench.types import AgentState, Example, Message, TokenCost, TopologyResult
from test_agents_topologies import CannedClient, _example, _generator, _message
from test_self_refine import ScriptedClient

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

BACKBONE = BackboneSpec(
    name="fake-backbone",
    hf_path="org/fake",
    hf_revision="a" * 40,
    gated=False,
    quantization="bitsandbytes",
    max_model_len=2809,
)


class FakeTool:
    """Returns a scripted list of weak claims and records every (article, draft) it was asked."""

    def __init__(self, weak_claims=()):
        self.weak_claims = list(weak_claims)
        self.calls: list[tuple[str, str]] = []

    def find_weak_claims(self, article, draft):
        self.calls.append((article, draft))
        return self.weak_claims


def _critic(client, tool=None, seed=2, dataset="tier1_xsum"):
    return Critic(AgentConfig(dataset=dataset, seed=seed), client, tool=tool or FakeTool())


def _critic_no_nli(client, seed=2, dataset="tier1_xsum"):
    return CriticNoNLI(AgentConfig(dataset=dataset, seed=seed), client)


def _draft_message(content="A flawed one-sentence summary."):
    from factagent_bench.types import Message

    return Message(
        role="generator",
        content=content,
        round_index=0,
        token_cost=TokenCost(120, 18),
        latency_s=0.5,
    )


class TestCritic:
    def test_critique_prompt_is_the_d043_wording_with_article_and_draft(self):
        client = CannedClient()
        _critic(client).act(
            AgentState(example=_example(), history=(_draft_message(),), round_index=1)
        )
        prompt, _, system = client.calls[0]
        assert system is None
        assert prompt == (
            f"{Critic.SYSTEM_PROMPT}\n\n"
            "List the factual problems in the summary below, using only the article as "
            "evidence. Be brief and specific. If there are none, reply with exactly: No "
            "factual problems found.\n\n"
            "Article:\n"
            "The council voted to close the {old} library in Zürich.\n\n"
            "Summary:\n"
            "A flawed one-sentence summary."
        )

    def test_samsum_prompt_names_the_dialogue_snippet_everywhere_the_article_is_named(self):
        client = CannedClient()
        tool = FakeTool(
            weak_claims=[
                WeakClaim(
                    sentence="Amanda baked a cake.", label="NEUTRAL", best_entailment_prob=0.2
                )
            ]
        )
        dialogue = "Amanda: I baked cookies. Do you want some?\nJerry: Sure!"
        _critic(client, tool=tool, dataset="tier1_samsum").act(
            AgentState(
                example=_example(source=dialogue), history=(_draft_message(),), round_index=1
            )
        )
        prompt, _, _ = client.calls[0]
        assert prompt == (
            f"{Critic.SYSTEM_PROMPT}\n\n"
            "List the factual problems in the summary below, using only the dialogue snippet as "
            "evidence. Be brief and specific. If there are none, reply with exactly: No "
            "factual problems found.\n\n"
            f"Dialogue snippet:\n{dialogue}\n\n"
            "Summary:\n"
            "A flawed one-sentence summary.\n\n"
            "An automatic fact-checker flagged these summary sentences as not clearly supported "
            'by the dialogue snippet:\n- "Amanda baked a cake." (neutral)'
        )
        assert "article" not in prompt.casefold()

    def test_tool_findings_are_spliced_into_the_prompt_when_present(self):
        client = CannedClient()
        tool = FakeTool(
            weak_claims=[
                WeakClaim(
                    sentence="The library closes in June.",
                    label="CONTRADICTION",
                    best_entailment_prob=0.05,
                )
            ]
        )
        _critic(client, tool=tool).act(
            AgentState(example=_example(), history=(_draft_message(),), round_index=1)
        )
        prompt, _, _ = client.calls[0]
        assert "automatic fact-checker flagged" in prompt
        assert '"The library closes in June." (contradiction)' in prompt

    def test_no_tool_findings_means_no_flagged_section(self):
        client = CannedClient()
        _critic(client, tool=FakeTool(weak_claims=[])).act(
            AgentState(example=_example(), history=(_draft_message(),), round_index=1)
        )
        prompt, _, _ = client.calls[0]
        assert "automatic fact-checker" not in prompt

    def test_tool_is_called_with_the_article_and_the_drafts_content(self):
        tool = FakeTool()
        _critic(CannedClient(), tool=tool).act(
            AgentState(
                example=_example(), history=(_draft_message("the draft text"),), round_index=1
            )
        )
        assert tool.calls == [
            ("The council voted to close the {old} library in Zürich.", "the draft text")
        ]

    def test_call_carries_the_d044_persona_in_the_prompt_not_as_a_system_message(self):
        client = CannedClient()
        _critic(client).act(
            AgentState(example=_example(), history=(_draft_message(),), round_index=1)
        )
        prompt, _, system = client.calls[0]
        assert system is None
        assert prompt.startswith(Critic.SYSTEM_PROMPT + "\n\n")
        assert Critic.SYSTEM_PROMPT != Generator.SYSTEM_PROMPT

    def test_message_carries_role_cost_latency_and_finish_reason(self):
        message = _critic(
            CannedClient(text="No factual problems found.", finish_reason="stop")
        ).act(AgentState(example=_example(), history=(_draft_message(),), round_index=1))
        assert message.role == "critic"
        assert message.content == "No factual problems found."
        assert message.token_cost == TokenCost(120, 18)
        assert message.finish_reason == "stop"

    def test_empty_history_is_an_error(self):
        with pytest.raises(Exception, match="prior Generator message"):
            _critic(CannedClient()).act(AgentState(example=_example(), history=(), round_index=1))

    def test_dataset_without_a_template_is_refused(self):
        with pytest.raises(Exception, match="no Critic prompt template"):
            Critic(AgentConfig(dataset="no_such_dataset", seed=0), CannedClient(), tool=FakeTool())

    def test_template_is_reported_and_registered(self):
        assert dict(_critic(CannedClient()).prompt_templates) == {
            "xsum_critique": "xsum_critique@v1"
        }
        assert CRITIQUE_TEMPLATES["tier1_xsum"].version == "v1"
        assert AGENTS.get("critic") is Critic

    def test_does_not_construct_a_real_tool_when_one_is_injected(self):
        """No transformers import happens when a fake tool is given -- confirms the injection
        seam actually bypasses NLIFactCheckTool's constructor."""
        Critic(AgentConfig(dataset="tier1_xsum", seed=0), CannedClient(), tool=FakeTool())


class TestCriticNoNLI:
    """D-253: the no-tool Critic variant. Same wording and persona as Critic; the only
    difference is that no tool ever runs, so ``flagged`` is always empty."""

    def test_builds_without_any_tool_no_transformers_import(self):
        """Confirms _build_tool is actually overridden, not just never consulted -- this would
        hang or fail without network/transformers if NLIFactCheckTool got constructed."""
        assert _critic_no_nli(CannedClient())._tool is None

    def test_critique_prompt_never_carries_tool_findings(self):
        client = CannedClient()
        _critic_no_nli(client).act(
            AgentState(example=_example(), history=(_draft_message(),), round_index=1)
        )
        prompt, _, system = client.calls[0]
        assert system is None
        assert "automatic fact-checker" not in prompt
        assert prompt == (
            f"{CriticNoNLI.SYSTEM_PROMPT}\n\n"
            "List the factual problems in the summary below, using only the article as "
            "evidence. Be brief and specific. If there are none, reply with exactly: No "
            "factual problems found.\n\n"
            "Article:\n"
            "The council voted to close the {old} library in Zürich.\n\n"
            "Summary:\n"
            "A flawed one-sentence summary."
        )

    def test_persona_and_template_are_the_same_as_critic(self):
        assert CriticNoNLI.SYSTEM_PROMPT == Critic.SYSTEM_PROMPT
        assert dict(_critic_no_nli(CannedClient()).prompt_templates) == {
            "xsum_critique": "xsum_critique@v1"
        }

    def test_message_role_is_still_critic_not_critic_no_nli(self):
        """The Generator's critique-revise branch keys off Message.role, not the AGENTS
        registry name -- this has to stay "critic" or CritiqueReviseNoNLI breaks."""
        message = _critic_no_nli(CannedClient()).act(
            AgentState(example=_example(), history=(_draft_message(),), round_index=1)
        )
        assert message.role == "critic"

    def test_is_registered_separately_from_critic(self):
        assert AGENTS.get("critic_no_nli") is CriticNoNLI
        assert AGENTS.get("critic") is Critic
        assert CriticNoNLI is not Critic


STOP = f"{NO_PROBLEMS_PHRASE}."


def _t2(name="t2_critique_revise", max_rounds=4):
    cls = CritiqueRevise if name == "t2_critique_revise" else CritiqueReviseNoNLI
    return cls(TopologyConfig(name=name, max_rounds=max_rounds))


def _never_stopping_replies(max_rounds):
    """Draft, then a critique with a problem and a revision for every round of the budget."""
    replies = ["d0"]
    for n in range(max_rounds):
        replies += [f"c{n}: the date is wrong.", f"d{n + 1}"]
    return replies


class TestCriticIsStop:
    @pytest.mark.parametrize(
        "text",
        [
            "No factual problems found",
            "No factual problems found.",
            "  no factual problems found.\n",
            "NO FACTUAL PROBLEMS FOUND .",
            "No factual problems found..",
            "No factual problems found. The summary is accurate and supported by the article.",
            "No factual problems found.\n\n1. The article states the date.",
            "No factual problems found. However, the article does not state the year.",
            "**No factual problems found**",
            "- No factual problems found.",
            "> `No factual problems found`",
        ],
    )
    def test_a_reply_opening_with_the_no_problems_phrase_is_a_stop(self, text):
        assert _critic(CannedClient()).is_stop(_message("critic", text))

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "- The article says Bern, not Zürich.",
            "There are no factual problems found",
            "There is no factual problem found in the summary.",
            "The summary is accurate; no factual problems found.",
            "Factual problems found: the date is wrong.",
            "1. No factual problems found.",
            "No factual problem found.",
        ],
    )
    def test_anything_else_is_a_critique(self, text):
        assert not _critic(CannedClient()).is_stop(_message("critic", text))

    def test_the_prompt_asks_for_exactly_the_stop_phrase(self):
        assert f"reply with exactly: {NO_PROBLEMS_PHRASE}." in XSUM_CRITIQUE.instruction
        assert f"reply with exactly: {NO_PROBLEMS_PHRASE}." in CNNDM_CRITIQUE.instruction

    def test_no_nli_critic_uses_the_same_rule(self):
        critic = _critic_no_nli(CannedClient())
        assert critic.is_stop(_message("critic", STOP))
        assert not critic.is_stop(_message("critic", "- wrong date"))


class TestCritiqueRevise:
    def test_draft_without_problems_is_the_output_after_one_critique(self):
        client = ScriptedClient(["the draft", STOP])
        result = _t2().run(_example(), {"generator": _generator(client), "critic": _critic(client)})
        assert isinstance(result, TopologyResult)
        assert len(client.calls) == 2
        assert [m.role for m in result.trace] == ["generator", "critic"]
        assert [m.round_index for m in result.trace] == [0, 0]
        assert result.output == "the draft"
        assert result.n_rounds == 1 and result.converged is True
        assert result.token_cost == TokenCost(300, 3)

    def test_revises_until_the_critic_finds_no_problems(self):
        client = ScriptedClient(["d0", "c0: the date is wrong.", "d1", STOP])
        result = _t2().run(_example(), {"generator": _generator(client), "critic": _critic(client)})
        assert len(client.calls) == 4
        assert [m.role for m in result.trace] == ["generator", "critic", "generator", "critic"]
        assert [m.round_index for m in result.trace] == [0, 0, 1, 1]
        assert result.output == "d1"
        assert result.n_rounds == 2 and result.converged is True
        assert result.token_cost == TokenCost(1000, 10)

    def test_budget_cap_takes_the_last_revision_without_critiquing_it(self):
        client = ScriptedClient(_never_stopping_replies(4))
        result = _t2(max_rounds=4).run(
            _example(), {"generator": _generator(client), "critic": _critic(client)}
        )
        assert len(client.calls) == 2 * 4 + 1
        assert [m.role for m in result.trace] == ["generator", "critic"] * 4 + ["generator"]
        assert [m.round_index for m in result.trace] == [0, 0, 1, 1, 2, 2, 3, 3, 4]
        assert result.output == "d4"
        assert result.n_rounds == 5 and result.converged is False

    @pytest.mark.parametrize("max_rounds", [1, 2, 3])
    def test_the_budget_comes_from_config(self, max_rounds):
        client = ScriptedClient(_never_stopping_replies(max_rounds))
        result = _t2(max_rounds=max_rounds).run(
            _example(), {"generator": _generator(client), "critic": _critic(client)}
        )
        assert len(client.calls) == 2 * max_rounds + 1
        assert result.output == f"d{max_rounds}"
        assert result.n_rounds == max_rounds + 1 and result.converged is False

    def test_the_phrase_followed_by_an_explanation_stops_the_loop(self):
        explained = "No factual problems found. The summary is supported by the article."
        client = ScriptedClient(["d0", explained])
        result = _t2().run(_example(), {"generator": _generator(client), "critic": _critic(client)})
        assert len(client.calls) == 2
        assert result.output == "d0" and result.n_rounds == 1 and result.converged is True

    def test_the_phrase_inside_a_sentence_is_revised_from(self):
        near_miss = "There are no factual problems found in the summary."
        client = ScriptedClient(["d0", near_miss, "d1", STOP])
        result = _t2().run(_example(), {"generator": _generator(client), "critic": _critic(client)})
        assert result.output == "d1" and result.n_rounds == 2

    def test_each_call_sees_the_latest_summary_and_critique(self):
        client = ScriptedClient(["d0", "c0", "d1", "c1", "d2", STOP])
        tool = FakeTool()
        _t2().run(
            _example(), {"generator": _generator(client), "critic": _critic(client, tool=tool)}
        )
        article = "The council voted to close the {old} library in Zürich."
        assert tool.calls == [(article, "d0"), (article, "d1"), (article, "d2")]
        second_revise_prompt, _ = client.calls[4]
        assert "Summary:\nd1\n\nCritique:\nc1" in second_revise_prompt
        assert "d0" not in second_revise_prompt and "c0" not in second_revise_prompt

    def test_output_finish_reason_is_the_output_summarys(self):
        client = ScriptedClient(["d0", "c0", "d1", STOP], ["stop", "stop", "length", "stop"])
        result = _t2().run(_example(), {"generator": _generator(client), "critic": _critic(client)})
        assert result.finish_reason == "length"

    def test_max_rounds_is_required(self):
        with pytest.raises(TopologyError, match="max_rounds"):
            CritiqueRevise(TopologyConfig(name="t2_critique_revise"))

    def test_critic_without_a_stop_signal_is_refused(self):
        class NoStop:
            def act(self, state):
                raise AssertionError("never called")

        with pytest.raises(TopologyError, match="is_stop"):
            _t2().run(_example(), {"generator": _generator(CannedClient()), "critic": NoStop()})

    def test_missing_generator_is_an_error(self):
        with pytest.raises(TopologyError, match="generator"):
            _t2().run(_example(), {"critic": _critic(CannedClient())})

    def test_missing_critic_is_an_error(self):
        with pytest.raises(TopologyError, match="critic"):
            _t2().run(_example(), {"generator": _generator(CannedClient())})


class TestCritiqueReviseNoNLI:
    """D-253: CritiqueRevise with CriticNoNLI in the critic slot. Everything but which Critic
    gets built is identical to TestCritiqueRevise -- this class exists to confirm the swap
    actually works end to end, not to re-test CritiqueRevise's own logic."""

    def test_same_loop_with_the_no_tool_critic(self):
        client = ScriptedClient(["d0", "c0", "d1", STOP])
        result = _t2("t2_critique_revise_no_nli").run(
            _example(), {"generator": _generator(client), "critic_no_nli": _critic_no_nli(client)}
        )
        assert len(client.calls) == 4
        # Message.role stays "critic" even though the registry/dict key is "critic_no_nli".
        assert [m.role for m in result.trace] == ["generator", "critic", "generator", "critic"]
        assert result.output == "d1" and result.converged is True

    def test_critique_calls_never_carry_tool_findings(self):
        client = ScriptedClient(_never_stopping_replies(2))
        _t2("t2_critique_revise_no_nli", max_rounds=2).run(
            _example(), {"generator": _generator(client), "critic_no_nli": _critic_no_nli(client)}
        )
        for critique_prompt, _ in (client.calls[1], client.calls[3]):
            assert "automatic fact-checker" not in critique_prompt

    def test_missing_generator_is_an_error(self):
        with pytest.raises(TopologyError, match="generator"):
            _t2("t2_critique_revise_no_nli").run(
                _example(), {"critic_no_nli": _critic_no_nli(CannedClient())}
            )

    def test_missing_critic_no_nli_is_an_error(self):
        with pytest.raises(TopologyError, match="critic_no_nli"):
            _t2("t2_critique_revise_no_nli").run(
                _example(), {"generator": _generator(CannedClient())}
            )


@pytest.mark.parametrize("name", ["t2_critique_revise", "t2_critique_revise_no_nli"])
def test_topology_config_file_names_its_topology_and_sets_four_rounds(name):
    data = yaml.safe_load((CONFIGS / "topology" / f"{name}.yaml").read_text())
    cfg = TopologyConfig(**data["topology"])
    assert cfg.name == name
    assert cfg.max_rounds == 4
    assert isinstance(TOPOLOGIES.build(name, cfg), CritiqueRevise)


def test_t2_with_the_tool_serves_at_a_075_memory_share_and_no_nli_at_the_default():
    """D-228: the Critic's NLI model shares the GPU with vLLM only when it is loaded."""

    def share(name):
        cfg = load_config(
            CONFIGS / "data" / "tier1_xsum.yaml",
            ["run.owner=kartik"],
            extra_paths=[CONFIGS / "topology" / f"{name}.yaml"],
        )
        return cfg.serving.gpu_memory_utilization

    assert share("t2_critique_revise") == 0.75
    assert share("t2_critique_revise_no_nli") is None


def test_critic_and_t2_are_registered():
    assert AGENTS.get("critic") is Critic
    assert TOPOLOGIES.get("t2_critique_revise") is CritiqueRevise
    assert AGENTS.get("critic_no_nli") is CriticNoNLI
    assert TOPOLOGIES.get("t2_critique_revise_no_nli") is CritiqueReviseNoNLI


def test_critique_revise_templates_cover_tier1_asqa_and_ragtruth():
    datasets = {
        "tier1_xsum",
        "tier1_cnndm",
        "tier1_samsum",
        "tier2_asqa",
        "tier3_ragtruth_qa",
        "tier3_ragtruth_summary",
    }
    assert set(CRITIQUE_TEMPLATES) == datasets
    assert set(CRITIQUE_REVISE_TEMPLATES) == datasets
    assert "three-sentence" in CRITIQUE_REVISE_TEMPLATES["tier1_cnndm"].instruction
    assert "one-sentence" in CRITIQUE_REVISE_TEMPLATES["tier1_xsum"].instruction
    # D-227: SAMSum's T0 prompt (D-043) sets no length, so its revision sets none either.
    assert "sentence" not in CRITIQUE_REVISE_TEMPLATES["tier1_samsum"].instruction


def test_news_templates_still_name_the_article():
    """D-227's source noun defaults to the article, so the XSum and CNN/DM prompts are unchanged."""
    for dataset in ("tier1_xsum", "tier1_cnndm"):
        assert CRITIQUE_TEMPLATES[dataset].source_noun == "article"
        assert CRITIQUE_REVISE_TEMPLATES[dataset].source_noun == "article"


def test_samsum_revision_prompt_is_the_d069_wording_with_the_dialogue_snippet():
    client = CannedClient()
    dialogue = "Amanda: I baked cookies. Do you want some?\nJerry: Sure!"
    generator = Generator(AgentConfig(dataset="tier1_samsum", seed=0), client)
    generator.act(
        AgentState(
            example=_example(source=dialogue),
            history=(
                _message("generator", "Amanda baked a cake."),
                _message("critic", "- Amanda baked cookies, not a cake."),
            ),
            round_index=1,
        )
    )
    prompt, _, _ = client.calls[0]
    assert prompt.endswith(
        "Rewrite the summary below to fix the problems raised in the critique, using only the "
        "dialogue snippet as evidence. If the critique found no problems, repeat the summary "
        "unchanged. Reply with only the corrected summary.\n\n"
        f"Dialogue snippet:\n{dialogue}\n\n"
        "Summary:\nAmanda baked a cake.\n\n"
        "Critique:\n- Amanda baked cookies, not a cake."
    )


class TestNLIToolLogic:
    """Pure functions only -- no model, no transformers, CPU and instant."""

    def test_rank_entailment_picks_the_highest_entailment_row(self):
        probs = np.array(
            [
                [0.9, 0.05, 0.05],  # contradiction, entailment index 2 low
                [0.1, 0.1, 0.8],  # highest entailment
                [0.3, 0.6, 0.1],
            ]
        )
        assert rank_entailment(probs, entailment_index=2) == 1

    def test_classify_claim_returns_none_when_entailed(self):
        row = np.array([0.05, 0.05, 0.9])
        assert classify_claim("s", row, entailment_index=2, contradiction_index=0) is None

    def test_classify_claim_flags_contradiction(self):
        row = np.array([0.8, 0.1, 0.1])
        claim = classify_claim("the sky is green", row, entailment_index=2, contradiction_index=0)
        assert claim == WeakClaim(
            sentence="the sky is green", label="CONTRADICTION", best_entailment_prob=0.1
        )

    def test_classify_claim_flags_neutral(self):
        row = np.array([0.1, 0.8, 0.1])
        claim = classify_claim("unrelated claim", row, entailment_index=2, contradiction_index=0)
        assert claim == WeakClaim(
            sentence="unrelated claim", label="NEUTRAL", best_entailment_prob=0.1
        )


class _FakeTokenizer:
    """Encodes each premise as one token id (its index in ``vocab``), padded per batch."""

    def __init__(self, vocab):
        self.vocab = vocab
        self.batches: list[int] = []

    def __call__(self, premises, hypotheses, **kwargs):
        import torch

        self.batches.append(len(premises))
        return {"input_ids": torch.tensor([[self.vocab.index(p)] for p in premises])}


class _FakeNLIModel:
    """Logits fixed per premise, so a premise scores the same in any batch."""

    def __init__(self, logits):
        self.logits = logits

    def __call__(self, input_ids):
        import torch

        return SimpleNamespace(logits=torch.tensor(self.logits)[input_ids[:, 0]])


def _tool_with_fakes(article_sentences, logits, batch_size):
    """An NLIFactCheckTool with no real model loaded: the constructor is skipped."""
    tool = object.__new__(NLIFactCheckTool)
    tool._device = "cpu"
    tool._batch_size = batch_size
    tool._tokenizer = _FakeTokenizer(article_sentences)
    tool._model = _FakeNLIModel(logits)
    tool._entailment, tool._contradiction = 2, 0
    return tool


class TestNLIToolBatching:
    """D-228: the forward pass is split into batches; the probabilities are unchanged."""

    ARTICLE = ["One.", "Two.", "Three.", "Four.", "Five."]
    LOGITS = [[0.1, 2.0, 0.3], [0.5, 0.2, 3.0], [2.5, 0.1, 0.1], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0]]

    @pytest.mark.parametrize("batch_size", [1, 2, 3, 5, 8])
    def test_any_batch_size_gives_the_one_pass_probabilities(self, batch_size):
        whole = _tool_with_fakes(self.ARTICLE, self.LOGITS, batch_size=len(self.ARTICLE))
        batched = _tool_with_fakes(self.ARTICLE, self.LOGITS, batch_size=batch_size)
        expected = whole._sentence_probs(self.ARTICLE, "claim")
        np.testing.assert_allclose(batched._sentence_probs(self.ARTICLE, "claim"), expected)
        assert expected.shape == (5, 3)

    def test_premises_are_sent_at_most_batch_size_at_a_time(self):
        tool = _tool_with_fakes(self.ARTICLE, self.LOGITS, batch_size=2)
        tool._sentence_probs(self.ARTICLE, "claim")
        assert tool._tokenizer.batches == [2, 2, 1]

    def test_batch_size_below_one_is_refused_before_any_model_loads(self):
        with pytest.raises(ValueError, match="batch size must be >= 1"):
            NLIFactCheckTool(device="cpu", batch_size=0)

    def test_the_critic_no_longer_forces_the_cpu(self, monkeypatch):
        built = {}

        def record(self, device=None, batch_size=8):
            built.update(device=device, batch_size=batch_size)

        monkeypatch.setattr(NLIFactCheckTool, "__init__", record)
        Critic(AgentConfig(dataset="tier1_xsum", seed=0), CannedClient())
        assert built == {"device": None, "batch_size": 8}


ASQA_PASSAGES = (
    "Document [1](Title: Cup): Spain won the 2010 final. It was played in Johannesburg\n"
    "Document [2](Title: Team): Iker Casillas captained Spain."
)


def _asqa_example(question="Who won the 2010 World Cup?"):
    return Example(
        id="FAKE_EXAMPLE_asqa1",
        tier=2,
        task="grounded_qa",
        source=ASQA_PASSAGES,
        evidence=ASQA_PASSAGES,
        reference="A human answer.",
        question=question,
    )


class FakeSentenceTool(FakeTool):
    """Records the premise sentences and draft the QA Critic passes to ``check_sentences``."""

    def check_sentences(self, article_sentences, draft):
        self.calls.append((tuple(article_sentences), draft))
        return self.weak_claims


class TestT2OnASQA:
    """D-238: T2's Tier 1 prompts with T0's ALCE nouns, T1's ASQA scope, and its layout."""

    ANSWER = "Spain won in 2010 [1]. Casillas was captain [2][3]."

    def test_critic_prompt_has_the_question_passages_answer_and_flags(self):
        client = CannedClient()
        tool = FakeSentenceTool([WeakClaim("Casillas was captain.", "NEUTRAL", 0.2)])
        critic = Critic(AgentConfig(dataset="tier2_asqa", seed=0), client, tool=tool)
        critic.act(
            AgentState(
                example=_asqa_example(),
                history=(_draft_message(self.ANSWER),),
                round_index=0,
            )
        )
        assert client.calls[0][0] == (
            f"{Critic.SYSTEM_PROMPT}\n\n"
            "List the factual problems in the answer below, using only the search results as "
            "evidence, including any sentence that cites no search result or cites search "
            "results that do not support it. Be brief and specific. If there are none, reply "
            "with exactly: No factual problems found.\n\n"
            f"Question: Who won the 2010 World Cup?\n\n{ASQA_PASSAGES}\n\n"
            f"Answer:\n{self.ANSWER}\n\n"
            "An automatic fact-checker flagged these answer sentences as not clearly supported "
            'by the search results:\n- "Casillas was captain." (neutral)'
        )

    def test_nli_checks_uncited_sentences_against_each_passage_without_headers(self):
        tool = FakeSentenceTool()
        critic = Critic(AgentConfig(dataset="tier2_asqa", seed=0), CannedClient(), tool=tool)
        critic.act(
            AgentState(
                example=_asqa_example(), history=(_draft_message(self.ANSWER),), round_index=0
            )
        )
        premises, draft = tool.calls[0]
        assert premises == (
            "Spain won the 2010 final.",
            "It was played in Johannesburg",
            "Iker Casillas captained Spain.",
        )
        assert draft == "Spain won in 2010. Casillas was captain."

    def test_tier1_critic_still_hands_the_tool_the_whole_article(self):
        tool = FakeSentenceTool()
        _critic(CannedClient(), tool=tool).act(
            AgentState(example=_example(), history=(_draft_message(),), round_index=0)
        )
        assert tool.calls == [(_example().source, _draft_message().content)]

    def test_revision_prompt_restates_alce_and_carries_the_critique(self):
        client = CannedClient()
        generator = Generator(AgentConfig(dataset="tier2_asqa", seed=0), client)
        history = (
            _draft_message(self.ANSWER),
            Message(
                role="critic",
                content="- [3] does not exist.",
                round_index=0,
                token_cost=TokenCost(90, 9),
                latency_s=0.3,
            ),
        )
        generator.act(AgentState(example=_asqa_example(), history=history, round_index=1))
        assert client.calls[0][0] == (
            f"{Generator.QA_SYSTEM_PROMPT}\n\n"
            "Rewrite the answer below to fix the problems raised in the critique, using only the "
            "search results as evidence. Write an accurate, engaging, and concise answer in an "
            "unbiased and journalistic tone. Always cite for any factual claim. When citing "
            "several search results, use [1][2][3]. Cite at least one document and at most "
            "three documents in each sentence. If multiple documents support the sentence, only "
            "cite a minimum sufficient subset of the documents. If the critique found no "
            "problems, repeat the answer unchanged. Reply with only the corrected answer.\n\n"
            f"Question: Who won the 2010 World Cup?\n\n{ASQA_PASSAGES}\n\n"
            f"Answer:\n{self.ANSWER}\n\n"
            "Critique:\n- [3] does not exist."
        )
        assert client.turns[0] == ()

    def test_first_draft_is_t0s_alce_prompt_with_its_examples_and_the_qa_persona(self):
        client = CannedClient()
        generator = Generator(AgentConfig(dataset="tier2_asqa", seed=0), client)
        generator.act(AgentState(example=_asqa_example(), history=(), round_index=0))
        prompt = client.calls[0][0]
        assert prompt.startswith(f"{Generator.QA_SYSTEM_PROMPT}\n\nInstruction: Write an accurate")
        assert len(client.turns[0]) == 2

    def test_summaries_keep_the_summarization_persona(self):
        client = CannedClient()
        Generator(AgentConfig(dataset="tier1_xsum", seed=0), client).act(
            AgentState(example=_example(), history=(), round_index=0)
        )
        assert client.calls[0][0].startswith(Generator.SYSTEM_PROMPT)

    def test_a_question_is_required(self):
        from factagent_bench.agents import AgentError

        with pytest.raises(AgentError, match="needs a question"):
            critic = Critic(
                AgentConfig(dataset="tier2_asqa", seed=0), CannedClient(), tool=FakeSentenceTool()
            )
            critic.act(
                AgentState(
                    example=_asqa_example(question=None),
                    history=(_draft_message(),),
                    round_index=0,
                )
            )

    def test_templates_are_reported(self):
        critic = Critic(AgentConfig(dataset="tier2_asqa", seed=0), CannedClient(), tool=FakeTool())
        generator = Generator(AgentConfig(dataset="tier2_asqa", seed=0), CannedClient())
        assert dict(critic.prompt_templates) == {"asqa_critique": "asqa_critique@v1"}
        assert generator.prompt_templates["asqa_critique_revise"] == "asqa_critique_revise@v1"


def test_find_weak_claims_is_check_sentences_on_the_articles_sentences():
    article = "One. Two. Three. Four. Five."
    tool = _tool_with_fakes(TestNLIToolBatching.ARTICLE, TestNLIToolBatching.LOGITS, batch_size=2)
    via_article = tool.find_weak_claims(article, "A claim. Another claim.")
    via_sentences = tool.check_sentences(TestNLIToolBatching.ARTICLE, "A claim. Another claim.")
    assert via_article == via_sentences


RAGTRUTH_PASSAGES = (
    "passage 1:Spain won the 2010 final. It was played in Johannesburg.\n\n"
    "passage 2:Iker Casillas captained Spain.\n\n"
    "passage 3:The Netherlands lost the final."
)
RAGTRUTH_QA_REQUEST = (
    "Briefly answer the following question:\nwho won the 2010 world cup\n"
    "Bear in mind that your response should be strictly based on the following three passages:\n"
    f"{RAGTRUTH_PASSAGES}\n\n"
    "In case the passages do not contain the necessary information to answer the question, "
    'please reply with: "Unable to answer based on given passages."'
)
RAGTRUTH_NEWS = "Spain won the World Cup on Sunday. The final was in Johannesburg."
RAGTRUTH_SUMMARY_REQUEST = f"Summarize the following news within 20 words:\n{RAGTRUTH_NEWS}"


def _ragtruth_example(task_type):
    """A RAGTruth item as the adapter builds it: the released prompt, cue included (D-159)."""
    if task_type == "qa":
        request, evidence, question = RAGTRUTH_QA_REQUEST, RAGTRUTH_PASSAGES, "who won"
    else:
        request, evidence, question = RAGTRUTH_SUMMARY_REQUEST, RAGTRUTH_NEWS, None
    return Example(
        id=f"FAKE_EXAMPLE_ragtruth_{task_type}",
        tier=3,
        task="grounded_qa" if question else "summarization",
        source=f"{request}\noutput:",
        evidence=evidence,
        reference="",
        question=question,
    )


def _critique_message(content):
    return Message(
        role="critic", content=content, round_index=0, token_cost=TokenCost(90, 9), latency_s=0.3
    )


class TestT2OnRAGTruth:
    """D-239: T2's Tier 1 prompts around the released request, with T0's nouns."""

    ANSWER = "Spain won the 2010 World Cup. Casillas scored the winner."
    SUMMARY = "Spain won the World Cup in Johannesburg."

    def _critique(self, task_type, draft, tool, client=None):
        dataset = f"tier3_ragtruth_{'qa' if task_type == 'qa' else 'summary'}"
        critic = Critic(AgentConfig(dataset=dataset, seed=0), client or CannedClient(), tool=tool)
        critic.act(
            AgentState(
                example=_ragtruth_example(task_type),
                history=(_draft_message(draft),),
                round_index=0,
            )
        )

    def test_qa_critic_shows_the_request_without_its_cue_then_the_answer_and_flags(self):
        client = CannedClient()
        tool = FakeSentenceTool([WeakClaim("Casillas scored the winner.", "NEUTRAL", 0.2)])
        self._critique("qa", self.ANSWER, tool, client)
        assert client.calls[0][0] == (
            f"{Critic.SYSTEM_PROMPT}\n\n"
            "List the factual problems in the answer below, using only the passages as evidence. "
            "Be brief and specific. If there are none, reply with exactly: No factual problems "
            f"found.\n\nRequest:\n{RAGTRUTH_QA_REQUEST}\n\nAnswer:\n{self.ANSWER}\n\n"
            "An automatic fact-checker flagged these answer sentences as not clearly supported "
            'by the passages:\n- "Casillas scored the winner." (neutral)'
        )

    def test_qa_nli_checks_the_answer_against_each_passage_without_its_label(self):
        tool = FakeSentenceTool()
        self._critique("qa", self.ANSWER, tool)
        assert tool.calls == [
            (
                (
                    "Spain won the 2010 final.",
                    "It was played in Johannesburg.",
                    "Iker Casillas captained Spain.",
                    "The Netherlands lost the final.",
                ),
                self.ANSWER,
            )
        ]

    @pytest.mark.parametrize(
        "answer",
        [
            "Unable to answer based on given passages.",
            '"Unable to answer based on given passages."',
            " unable to answer based on given passages. The passages do not mention the winner.",
            "Unable to answer based on given passages, as the passages do not name a winner.",
        ],
    )
    def test_an_answer_that_opens_with_the_fallback_gets_no_nli_findings(self, answer):
        client = CannedClient()
        tool = FakeSentenceTool([WeakClaim("anything", "NEUTRAL", 0.1)])
        self._critique("qa", answer, tool, client)
        assert tool.calls == []
        assert "fact-checker" not in client.calls[0][0]

    def test_the_fallback_after_an_answer_does_not_skip_the_check(self):
        tool = FakeSentenceTool()
        self._critique("qa", f"Spain won. {RAGTRUTH_QA_FALLBACK}", tool)
        assert len(tool.calls) == 1

    def test_summary_critic_names_the_news_and_checks_against_the_news_alone(self):
        client = CannedClient()
        tool = FakeTool([WeakClaim(self.SUMMARY, "NEUTRAL", 0.3)])
        self._critique("summary", self.SUMMARY, tool, client)
        assert tool.calls == [(RAGTRUTH_NEWS, self.SUMMARY)]
        assert client.calls[0][0] == (
            f"{Critic.SYSTEM_PROMPT}\n\n"
            "List the factual problems in the summary below, using only the news as evidence. "
            "Be brief and specific. If there are none, reply with exactly: No factual problems "
            f"found.\n\nRequest:\n{RAGTRUTH_SUMMARY_REQUEST}\n\nSummary:\n{self.SUMMARY}\n\n"
            "An automatic fact-checker flagged these summary sentences as not clearly supported "
            f'by the news:\n- "{self.SUMMARY}" (neutral)'
        )

    def test_qa_revision_follows_the_request_with_the_qa_persona(self):
        client = CannedClient()
        generator = Generator(AgentConfig(dataset="tier3_ragtruth_qa", seed=0), client)
        history = (_draft_message(self.ANSWER), _critique_message("- Casillas did not score."))
        generator.act(AgentState(example=_ragtruth_example("qa"), history=history, round_index=1))
        assert client.calls[0][0] == (
            f"{Generator.QA_SYSTEM_PROMPT}\n\n"
            "Rewrite the answer below to fix the problems raised in the critique, following the "
            "request below and using only the passages as evidence. If the critique found no "
            "problems, repeat the answer unchanged. Reply with only the corrected answer.\n\n"
            f"Request:\n{RAGTRUTH_QA_REQUEST}\n\nAnswer:\n{self.ANSWER}\n\n"
            "Critique:\n- Casillas did not score."
        )

    def test_summary_revision_keeps_the_word_limit_with_the_summarization_persona(self):
        client = CannedClient()
        generator = Generator(AgentConfig(dataset="tier3_ragtruth_summary", seed=0), client)
        history = (_draft_message(self.SUMMARY), _critique_message("- No problem."))
        generator.act(
            AgentState(example=_ragtruth_example("summary"), history=history, round_index=1)
        )
        assert client.calls[0][0] == (
            f"{Generator.SYSTEM_PROMPT}\n\n"
            "Rewrite the summary below to fix the problems raised in the critique, following the "
            "request below, including its word limit, and using only the news as evidence. If "
            "the critique found no problems, repeat the summary unchanged. Reply with only the "
            f"corrected summary.\n\nRequest:\n{RAGTRUTH_SUMMARY_REQUEST}\n\n"
            f"Summary:\n{self.SUMMARY}\n\nCritique:\n- No problem."
        )

    @pytest.mark.parametrize(
        ("task_type", "persona"),
        [("qa", Generator.QA_SYSTEM_PROMPT), ("summary", Generator.SYSTEM_PROMPT)],
    )
    def test_first_draft_is_the_released_prompt_after_the_persona(self, task_type, persona):
        client = CannedClient()
        dataset = f"tier3_ragtruth_{task_type}"
        example = _ragtruth_example(task_type)
        Generator(AgentConfig(dataset=dataset, seed=0), client).act(
            AgentState(example=example, history=(), round_index=0)
        )
        assert client.calls[0][0] == f"{persona}\n\n{example.source}"

    def test_templates_are_reported(self):
        for task_type in ("qa", "summary"):
            dataset = f"tier3_ragtruth_{task_type}"
            critic = Critic(AgentConfig(dataset=dataset, seed=0), CannedClient(), tool=FakeTool())
            generator = Generator(AgentConfig(dataset=dataset, seed=0), CannedClient())
            name = f"ragtruth_{task_type}"
            assert dict(critic.prompt_templates) == {f"{name}_critique": f"{name}_critique@v1"}
            assert generator.prompt_templates[f"{name}_critique_revise"] == (
                f"{name}_critique_revise@v1"
            )

    def test_released_train_prompts_have_the_fallback_and_three_labelled_passages(self):
        """The fallback and passage labels match RAGTruth's own prompts (T1's train examples)."""
        from factagent_bench.agents.critic import _RAGTRUTH_PASSAGE_LABEL
        from factagent_bench.agents.self_refine_examples import RAGTRUTH_QA_SELF_REFINE_EXAMPLES

        for example in RAGTRUTH_QA_SELF_REFINE_EXAMPLES:
            assert f'please reply with: "{RAGTRUTH_QA_FALLBACK}"' in example.article
            assert len(_RAGTRUTH_PASSAGE_LABEL.findall(example.article)) == 3
