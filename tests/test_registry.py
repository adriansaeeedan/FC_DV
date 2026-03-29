"""Unit tests for fc_vision.registry."""

import pytest

from fc_vision.registry import Registry


def test_register_and_get():
    reg = Registry("test")

    @reg.register
    class Foo:
        pass

    assert reg.get("Foo") is Foo


def test_register_custom_name():
    reg = Registry("test")

    @reg.register(name="bar")
    class Baz:
        pass

    assert reg.get("bar") is Baz


def test_register_duplicate_raises():
    reg = Registry("test")

    @reg.register
    class Alpha:
        pass

    with pytest.raises(KeyError, match="already registered"):
        @reg.register
        class Alpha:  # noqa: F811
            pass


def test_get_missing_raises():
    reg = Registry("test")
    with pytest.raises(KeyError, match="not registered"):
        reg.get("DoesNotExist")


def test_contains():
    reg = Registry("test")

    @reg.register
    class Thing:
        pass

    assert "Thing" in reg
    assert "Other" not in reg


def test_build_with_kwargs():
    reg = Registry("test")

    @reg.register
    class Widget:
        def __init__(self, size: int = 1) -> None:
            self.size = size

    obj = reg.build({"type": "Widget", "size": 42})
    assert obj.size == 42


def test_build_without_type_raises():
    reg = Registry("test")
    with pytest.raises(KeyError):
        reg.build({"size": 42})


def test_build_does_not_mutate_input():
    reg = Registry("test")

    @reg.register
    class Dummy:
        def __init__(self, x: int = 0) -> None:
            self.x = x

    cfg = {"type": "Dummy", "x": 7}
    reg.build(cfg)
    assert "type" in cfg, "build() must not mutate the input dict"


def test_registered_names():
    reg = Registry("test")

    @reg.register
    class A:
        pass

    @reg.register
    class B:
        pass

    assert reg.registered_names() == ["A", "B"]


def test_repr():
    reg = Registry("backbone")
    assert "backbone" in repr(reg)
