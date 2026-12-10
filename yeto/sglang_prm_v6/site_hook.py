"""Opt-in runtime sitecustomize hook for SGLang PRM-V6 serving.

Leaves standard SGLang 100% unpatched when disabled (neither YETO_SGLANG_ENABLE_PRM_V6=1
nor --enable-prm-v6 present in sys.argv).
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import sys
from types import ModuleType
from typing import Any

from yeto.sglang_prm_v6.prm_radix_wrapper import (
    CACHE_MODE_SALT,
    CACHE_MODE_TURN_COMPOSITE,
    PRMRadixKeyAdapter,
)

ENV_ENABLE_PRM = "YETO_SGLANG_ENABLE_PRM_V6"
CLI_ENABLE_PRM = "--enable-prm-v6"
ENV_CACHE_MODE = "YETO_SGLANG_PRM_CACHE_MODE"
CLI_CACHE_MODE = "--prm-cache-mode"

TARGET_RADIX_CACHE = "sglang.srt.mem_cache.radix_cache"
_installed = False


def is_enabled() -> bool:
    """Return True if PRM-V6 runtime is enabled via env var or CLI argument."""
    val = os.environ.get(ENV_ENABLE_PRM, "").strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    return CLI_ENABLE_PRM in sys.argv


def get_cache_mode() -> str:
    """Return configured PRM cache mode ('salt' or 'turn_composite')."""
    val = os.environ.get(ENV_CACHE_MODE, "").strip().lower()
    if val in (CACHE_MODE_SALT, CACHE_MODE_TURN_COMPOSITE):
        return val
    for i, arg in enumerate(sys.argv):
        if arg == CLI_CACHE_MODE and i + 1 < len(sys.argv):
            mode = sys.argv[i + 1].strip().lower()
            if mode in (CACHE_MODE_SALT, CACHE_MODE_TURN_COMPOSITE):
                return mode
        if arg.startswith(f"{CLI_CACHE_MODE}="):
            mode = arg.split("=", 1)[1].strip().lower()
            if mode in (CACHE_MODE_SALT, CACHE_MODE_TURN_COMPOSITE):
                return mode
    return CACHE_MODE_TURN_COMPOSITE


def patch_radix_cache_module(module: ModuleType) -> None:
    """Wrap RadixCache class in sglang.srt.mem_cache.radix_cache."""
    radix_cls = getattr(module, "RadixCache", None)
    if radix_cls is None or getattr(radix_cls, "_yeto_prm_v6_patched", False):
        return

    original_init = radix_cls.__init__
    mode = get_cache_mode()

    def wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        page_size = getattr(self, "page_size", 16)
        adapter = PRMRadixKeyAdapter(
            radix_cache=self,
            mode=mode,
            page_size=page_size,
        )
        self._yeto_prm_adapter = adapter

    radix_cls.__init__ = wrapped_init
    radix_cls._yeto_prm_v6_patched = True


class _PRMModuleLoader(importlib.abc.Loader):
    def __init__(self, wrapped: Any) -> None:
        self.wrapped = wrapped

    def create_module(self, spec: Any) -> Any:
        return self.wrapped.create_module(spec)

    def exec_module(self, module: ModuleType) -> None:
        self.wrapped.exec_module(module)
        if module.__name__ == TARGET_RADIX_CACHE:
            patch_radix_cache_module(module)


class _PRMModuleFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname != TARGET_RADIX_CACHE:
            return None
        if self in sys.meta_path:
            sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _PRMModuleLoader(spec.loader)
        return spec


def install() -> bool:
    """Install PRM-V6 runtime hooks if enabled; return True if installed, False otherwise."""
    global _installed
    if not is_enabled():
        return False
    if _installed:
        return True

    # If already imported, patch in place
    if TARGET_RADIX_CACHE in sys.modules:
        patch_radix_cache_module(sys.modules[TARGET_RADIX_CACHE])
    else:
        # Arm import hook
        if not any(isinstance(f, _PRMModuleFinder) for f in sys.meta_path):
            sys.meta_path.insert(0, _PRMModuleFinder())

    _installed = True
    return True


def uninstall() -> None:
    """Uninstall PRM-V6 runtime hooks (for testing)."""
    global _installed
    sys.meta_path = [f for f in sys.meta_path if not isinstance(f, _PRMModuleFinder)]
    _installed = False


def sitecustomize() -> None:
    """Standard sitecustomize entry point."""
    install()
