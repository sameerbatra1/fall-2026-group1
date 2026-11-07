"""T1's refine prompts in their own module (D-190): ``generator.py`` re-exports the same objects,
so existing imports and the tests that patch ``generator.REFINE_TEMPLATES`` keep working. CPU."""

from __future__ import annotations

from factagent_bench.agents import generator, self_refine_prompts

#: The names that lived in ``generator.py`` before D-190, which it still exports.
MOVED = (
    "ASQA_SELF_REFINE",
    "REFINE_TEMPLATES",
    "XSUM_SELF_REFINE",
    "QASelfRefinePromptTemplate",
    "QASourceMixin",
    "SelfRefinePromptTemplate",
)


class TestMove:
    def test_generator_re_exports_the_same_objects(self):
        for name in MOVED:
            assert getattr(generator, name) is getattr(self_refine_prompts, name)
            assert name in generator.__all__

    def test_one_registry_shared_by_both_modules(self):
        assert generator.REFINE_TEMPLATES is self_refine_prompts.REFINE_TEMPLATES
        assert generator.REFINE_TEMPLATES["tier1_xsum"] is self_refine_prompts.XSUM_SELF_REFINE
        assert generator.REFINE_TEMPLATES["tier2_asqa"] is self_refine_prompts.ASQA_SELF_REFINE

    def test_labels_unchanged(self):
        assert self_refine_prompts.XSUM_SELF_REFINE.label == "xsum_self_refine@v2"
        assert self_refine_prompts.ASQA_SELF_REFINE.label == "asqa_self_refine@v1"
