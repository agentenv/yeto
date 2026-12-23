"""Standalone Yeto plugin package for upstream ``radixark/miles`` overlays.

This package intentionally depends only on the Python standard library so its
wheel builds and installs cleanly without pulling ``torch``, CUDA, or SGLang.
Heavy runtime dependencies inside individual hooks (such as fabric transport or
Megatron parameter inspection) are imported lazily inside the hook callables.
"""

from __future__ import annotations

from yeto_miles_plugins.registry import (
    ENTRYPOINT_GROUP_MILES,
    ENTRYPOINT_GROUP_YETO,
    UPSTREAM_LOAD_FUNCTION_HOOKS,
    HookSpec,
    PluginRegistry,
    describe_plugin_runtime,
    get_registry,
    list_hooks,
    register_hook,
    resolve_hook,
)

__version__ = "0.1.0"

__all__ = [
    "ENTRYPOINT_GROUP_MILES",
    "ENTRYPOINT_GROUP_YETO",
    "UPSTREAM_LOAD_FUNCTION_HOOKS",
    "HookSpec",
    "PluginRegistry",
    "__version__",
    "describe_plugin_runtime",
    "get_registry",
    "list_hooks",
    "register_hook",
    "resolve_hook",
]
