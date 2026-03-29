"""
Registry system for fc-vision.

Every component (backbone, neck, head, dataset, loss, task, evaluator,
transform, optimizer, scheduler) is registered by name so it can be
instantiated purely from a YAML config dict.

Usage::

    from fc_vision.registry import Registry

    BACKBONE_REGISTRY = Registry("backbone")

    @BACKBONE_REGISTRY.register
    class ResNet:
        ...

    # Later, build from config:
    backbone = BACKBONE_REGISTRY.build({"type": "ResNet", "depth": 50})
"""

from __future__ import annotations

from typing import Any


class Registry:
    """Maps string names to classes and builds instances from config dicts."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._registry: dict[str, type] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, cls: type | None = None, *, name: str | None = None):
        """Register a class.

        Can be used as a plain decorator or with an explicit name::

            @REGISTRY.register
            class Foo: ...

            @REGISTRY.register(name="bar")
            class Foo: ...
        """
        def _register(klass: type) -> type:
            key = name if name is not None else klass.__name__
            if key in self._registry:
                raise KeyError(
                    f"[{self._name}] '{key}' is already registered. "
                    f"Existing: {self._registry[key]}, new: {klass}."
                )
            self._registry[key] = klass
            return klass

        if cls is None:
            # Called as @REGISTRY.register(name="foo")
            return _register

        # Called as @REGISTRY.register (no parentheses)
        return _register(cls)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get(self, name: str) -> type:
        """Return the class registered under *name*."""
        if name not in self._registry:
            available = sorted(self._registry.keys())
            raise KeyError(
                f"[{self._name}] '{name}' is not registered. "
                f"Available: {available}"
            )
        return self._registry[name]

    def __contains__(self, name: str) -> bool:
        return name in self._registry

    def __repr__(self) -> str:
        return f"Registry(name={self._name!r}, keys={sorted(self._registry)})"

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    def build(self, cfg: dict[str, Any], **extra_kwargs: Any) -> Any:
        """Instantiate a registered class from a config dict.

        The dict must contain a ``"type"`` key with the registered name.
        All other keys are passed as keyword arguments to the constructor.
        Additional keyword arguments can be passed via *extra_kwargs* and
        will override keys in *cfg*.

        Example::

            backbone = BACKBONE_REGISTRY.build({"type": "ResNet", "depth": 50})
        """
        if not isinstance(cfg, dict):
            raise TypeError(f"[{self._name}] cfg must be a dict, got {type(cfg)}")
        cfg = dict(cfg)  # shallow copy — do not mutate the caller's dict
        type_name = cfg.pop("type")
        kwargs = {**cfg, **extra_kwargs}
        klass = self.get(type_name)
        return klass(**kwargs)

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def registered_names(self) -> list[str]:
        """Return sorted list of all registered names."""
        return sorted(self._registry.keys())
