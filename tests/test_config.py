"""Unit tests for fc_vision.config."""

import pytest

from fc_vision.config.parser import _apply_dotlist, _deep_merge, config_from_dict


def test_deep_merge_override():
    base = {"a": 1, "b": {"c": 2, "d": 3}}
    override = {"b": {"c": 99}}
    result = _deep_merge(base, override)
    assert result == {"a": 1, "b": {"c": 99, "d": 3}}


def test_deep_merge_does_not_mutate():
    base = {"a": {"b": 1}}
    override = {"a": {"b": 2}}
    _deep_merge(base, override)
    assert base["a"]["b"] == 1  # original unchanged


def test_deep_merge_adds_new_keys():
    base = {"a": 1}
    override = {"b": 2}
    result = _deep_merge(base, override)
    assert result == {"a": 1, "b": 2}


def test_apply_dotlist_int():
    cfg = {"training": {"epochs": 12}}
    result = _apply_dotlist(cfg, ["training.epochs=5"])
    assert result["training"]["epochs"] == 5


def test_apply_dotlist_float():
    cfg = {"optimizer": {"lr": 0.01}}
    result = _apply_dotlist(cfg, ["optimizer.lr=0.001"])
    assert abs(result["optimizer"]["lr"] - 0.001) < 1e-9


def test_apply_dotlist_bool():
    cfg = {}
    _apply_dotlist(cfg, ["training.mixed_precision=true"])
    assert cfg["training"]["mixed_precision"] is True
    _apply_dotlist(cfg, ["training.mixed_precision=false"])
    assert cfg["training"]["mixed_precision"] is False


def test_apply_dotlist_none():
    cfg = {}
    _apply_dotlist(cfg, ["training.grad_clip=null"])
    assert cfg["training"]["grad_clip"] is None


def test_apply_dotlist_creates_nested():
    cfg = {}
    _apply_dotlist(cfg, ["a.b.c=42"])
    assert cfg["a"]["b"]["c"] == 42


def test_apply_dotlist_bad_format():
    with pytest.raises(ValueError, match="key=value"):
        _apply_dotlist({}, ["no_equals_sign"])


def test_config_from_dict_merges_defaults():
    cfg = config_from_dict({"training": {"epochs": 3}})
    assert cfg["training"]["epochs"] == 3
    # Default key should still be present
    assert "batch_size" in cfg["training"]


def test_config_from_dict_with_overrides():
    cfg = config_from_dict({}, overrides=["training.batch_size=8"])
    assert cfg["training"]["batch_size"] == 8
