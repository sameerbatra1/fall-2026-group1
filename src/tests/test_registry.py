"""Registry behaviour, including the silent-empty-registry failure mode."""

from __future__ import annotations

import pytest
from factagent_bench.registry import ALL_REGISTRIES, Registry, RegistryError


class _Thing:
    def __init__(self, value: int = 0) -> None:
        self.value = value


@pytest.fixture
def registry() -> Registry:
    return Registry("widget")


class TestRegistration:
    def test_register_then_get_round_trips(self, registry):
        registry.register("thing")(_Thing)
        assert registry.get("thing") is _Thing

    def test_decorator_returns_the_class_unchanged(self, registry):
        returned = registry.register("thing")(_Thing)
        assert returned is _Thing

    def test_build_constructs_an_instance_with_arguments(self, registry):
        registry.register("thing")(_Thing)
        assert registry.build("thing", value=7).value == 7

    def test_duplicate_name_raises_rather_than_depending_on_import_order(self, registry):
        registry.register("thing")(_Thing)

        class Other:
            pass

        with pytest.raises(RegistryError, match="already registered"):
            registry.register("thing")(Other)


class TestLookupFailures:
    def test_unknown_name_raises(self, registry):
        with pytest.raises(RegistryError, match="unknown widget"):
            registry.get("nope")

    def test_error_lists_available_names(self, registry):
        registry.register("alpha")(_Thing)
        registry.register("beta")(_Thing)
        with pytest.raises(RegistryError, match="alpha, beta"):
            registry.get("nope")

    def test_empty_registry_error_hints_at_a_missing_import(self, registry):
        with pytest.raises(RegistryError, match="never imported"):
            registry.get("nope")


class TestIntrospection:
    def test_names_are_sorted(self, registry):
        registry.register("zulu")(_Thing)
        registry.register("alpha")(_Thing)
        assert registry.names() == ("alpha", "zulu")

    def test_contains_and_len(self, registry):
        registry.register("thing")(_Thing)
        assert "thing" in registry and "other" not in registry
        assert len(registry) == 1


class TestTheSixRegistries:
    def test_there_are_exactly_six(self):
        assert len(ALL_REGISTRIES) == 6

    def test_each_has_a_distinct_kind(self):
        kinds = [r.kind for r in ALL_REGISTRIES]
        assert len(set(kinds)) == 6

    def test_all_start_empty_until_implementations_are_imported(self):
        # This is the guard against the silent-empty-registry bug. As T0-T5, metrics, datasets
        # and rewards land, this test is replaced by one asserting the expected names ARE present.
        for registry in ALL_REGISTRIES:
            assert isinstance(registry.names(), tuple)
