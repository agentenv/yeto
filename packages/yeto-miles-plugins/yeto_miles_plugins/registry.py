"""Hook discovery registry for upstream ``radixark/miles`` ``load_function`` hooks.

Stdlib-only by design: building, installing, or querying the registry never
imports ``torch``, ``sglang``, or ``miles``. Upstream Miles loads custom hooks
via dotted Python paths (``module.callable`` or ``module:callable``) passed to
CLI flags such as ``--custom-update-weight-post-write-path`` and
``--sglang-custom-pull-weights-pre-read-hook``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import importlib
import importlib.metadata
import importlib.util
from typing import Any

ENTRYPOINT_GROUP_YETO = "yeto.miles_plugins"
ENTRYPOINT_GROUP_MILES = "miles.plugins"

# Canonical upstream radixark/miles load_function hook slots and CLI flags.
UPSTREAM_LOAD_FUNCTION_HOOKS: dict[str, dict[str, str]] = {
    "custom_generate_function_path": {
        "cli_flag": "--custom-generate-function-path",
        "description": "Custom rollout sample generation callable.",
    },
    "custom_rm_path": {
        "cli_flag": "--custom-rm-path",
        "description": "Custom reward model / verifier callable.",
    },
    "custom_loss_function_path": {
        "cli_flag": "--custom-loss-function-path",
        "description": "Custom policy / critic loss variant callable.",
    },
    "custom_config_path": {
        "cli_flag": "--custom-config-path",
        "description": "Custom model or run configuration loader callable.",
    },
    "custom_update_weight_post_write_path": {
        "cli_flag": "--custom-update-weight-post-write-path",
        "description": "Trainer hook invoked after writing weight release / delta shards.",
    },
    "sglang_custom_pull_weights_pre_read_hook": {
        "cli_flag": "--sglang-custom-pull-weights-pre-read-hook",
        "description": "SGLang rollout hook invoked before reading released weight shards.",
    },
    "custom_inference_engine_provider_path": {
        "cli_flag": "--custom-inference-engine-provider-path",
        "description": "Custom rollout inference engine provider factory.",
    },
    "custom_megatron_before_log_prob_hook_path": {
        "cli_flag": "--custom-megatron-before-log-prob-hook-path",
        "description": "Megatron trainer hook invoked before log-prob forward pass.",
    },
    "custom_megatron_before_train_step_hook_path": {
        "cli_flag": "--custom-megatron-before-train-step-hook-path",
        "description": "Megatron trainer hook invoked before each training step.",
    },
    "shape_free_layout_hook": {
        "cli_flag": "--custom-megatron-before-train-step-hook-path",
        "description": "Megatron rank parameter metadata export for shape-free DiLoCo.",
    },
}


def _split_target(target: str) -> tuple[str, str]:
    """Split ``module:qualname`` or ``module.qualname`` into ``(module, attr_path)``."""
    raw = target.strip()
    if not raw:
        raise ValueError("hook target must be non-empty")
    if ":" in raw:
        module_name, attr_path = raw.split(":", 1)
    elif "." in raw:
        module_name, attr_path = raw.rsplit(".", 1)
    else:
        raise ValueError(
            f"hook target {target!r} must be a dotted path like 'pkg.mod:func' or 'pkg.mod.func'"
        )
    if not module_name or not attr_path:
        raise ValueError(f"malformed hook target {target!r}")
    return module_name, attr_path


@dataclass(frozen=True)
class HookSpec:
    """Declarative metadata for a Yeto hook loadable via Miles ``load_function``."""

    name: str
    hook_point: str
    target: str
    required_capabilities: tuple[str, ...] = ()
    description: str = ""
    cli_flag: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("HookSpec.name must be non-empty")
        if not self.hook_point or not self.hook_point.strip():
            raise ValueError("HookSpec.hook_point must be non-empty")
        _split_target(self.target)
        if not self.cli_flag and self.hook_point in UPSTREAM_LOAD_FUNCTION_HOOKS:
            object.__setattr__(
                self,
                "cli_flag",
                UPSTREAM_LOAD_FUNCTION_HOOKS[self.hook_point]["cli_flag"],
            )

    @property
    def module_name(self) -> str:
        return _split_target(self.target)[0]

    @property
    def attr_path(self) -> str:
        return _split_target(self.target)[1]

    @property
    def dotted_path(self) -> str:
        """Dotted path compatible with upstream Miles ``miles.utils.misc.load_function``."""
        mod, attr = _split_target(self.target)
        return f"{mod}.{attr}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "hook_point": self.hook_point,
            "target": self.target,
            "dotted_path": self.dotted_path,
            "cli_flag": self.cli_flag,
            "required_capabilities": list(self.required_capabilities),
            "description": self.description,
        }


def describe_plugin_runtime(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
    """Lightweight stdlib-only health/probe hook callable via Miles ``load_function``."""
    reg = get_registry()
    return reg.manifest_metadata()


class PluginRegistry:
    """In-process registry and entry-point discovery index for Yeto Miles hooks."""

    def __init__(self) -> None:
        self._hooks: dict[str, HookSpec] = {}

    def register(self, spec: HookSpec, *, overwrite: bool = False) -> HookSpec:
        if not overwrite and spec.name in self._hooks:
            raise ValueError(f"hook {spec.name!r} is already registered")
        self._hooks[spec.name] = spec
        return spec

    def unregister(self, name: str) -> None:
        self._hooks.pop(name, None)

    def get(self, name: str) -> HookSpec:
        if name not in self._hooks:
            raise KeyError(f"unknown Miles plugin hook: {name!r}")
        return self._hooks[name]

    def __contains__(self, name: str) -> bool:
        return name in self._hooks

    def list_hooks(self, *, hook_point: str | None = None) -> list[HookSpec]:
        hooks = list(self._hooks.values())
        if hook_point is not None:
            hooks = [h for h in hooks if h.hook_point == hook_point]
        return sorted(hooks, key=lambda h: h.name)

    def cli_flag_for(self, name: str) -> tuple[str, str]:
        """Return ``(cli_flag, dotted_path)`` for passing a registered hook to Miles."""
        spec = self.get(name)
        if not spec.cli_flag:
            raise ValueError(f"hook {name!r} has no associated upstream Miles CLI flag")
        return spec.cli_flag, spec.dotted_path

    def required_capabilities_for(self, names: Iterable[str]) -> tuple[str, ...]:
        seen: list[str] = []
        for name in names:
            for cap in self.get(name).required_capabilities:
                if cap not in seen:
                    seen.append(cap)
        return tuple(seen)

    def resolve(self, name_or_target: str) -> Any:
        """Import and return the callable referenced by registered name or target path."""
        target = self._hooks[name_or_target].target if name_or_target in self._hooks else name_or_target
        module_name, attr_path = _split_target(target)
        obj: Any = importlib.import_module(module_name)
        for part in attr_path.split("."):
            obj = getattr(obj, part)
        return obj

    def discover_entrypoints(
        self,
        groups: Iterable[str] = (ENTRYPOINT_GROUP_YETO, ENTRYPOINT_GROUP_MILES),
    ) -> list[dict[str, str]]:
        """Inspect installed Python entry points without eagerly importing heavy deps."""
        discovered: list[dict[str, str]] = []
        eps = importlib.metadata.entry_points()
        for group in groups:
            selected = eps.select(group=group) if hasattr(eps, "select") else eps.get(group, ())
            for ep in selected:
                discovered.append(
                    {
                        "group": group,
                        "name": ep.name,
                        "value": ep.value,
                    }
                )
        return sorted(discovered, key=lambda item: (item["group"], item["name"], item["value"]))

    def discover_companion_hooks(self) -> list[str]:
        """Register well-known optional companion modules if installed alongside this package.

        Never fails when companion modules (e.g., ``fabric_delta_hooks`` or
        ``shape_free_hook``) are not present in the wheel.
        """
        added: list[str] = []
        candidates = (
            (
                "yeto_miles_plugins.fabric_delta_hooks",
                (
                    HookSpec(
                        name="yeto.fabric.post_write_push",
                        hook_point="custom_update_weight_post_write_path",
                        target="yeto_miles_plugins.fabric_delta_hooks:post_write_fabric_push",
                        required_capabilities=("weight_hooks", "disk_delta"),
                        description="Stream per-rank delta/full weight shards over yeto-fabric.",
                    ),
                    HookSpec(
                        name="yeto.fabric.pre_read_pull",
                        hook_point="sglang_custom_pull_weights_pre_read_hook",
                        target="yeto_miles_plugins.fabric_delta_hooks:pre_read_fabric_pull",
                        required_capabilities=("weight_hooks", "disk_delta"),
                        description="Wait on local EngineAgent/Seed fabric stream with store fallback.",
                    ),
                ),
            ),
            (
                "yeto_miles_plugins.shape_free_hook",
                (
                    HookSpec(
                        name="yeto.diloco.shape_free_rank_layout",
                        hook_point="shape_free_layout_hook",
                        target="yeto_miles_plugins.shape_free_hook:collect_rank_parameters",
                        required_capabilities=("weight_hooks",),
                        description="Export Megatron rank parameter layout for shape-free DiLoCo.",
                    ),
                ),
            ),
        )
        for mod_name, specs in candidates:
            if importlib.util.find_spec(mod_name) is None:
                continue
            for spec in specs:
                if spec.name not in self._hooks:
                    self._hooks[spec.name] = spec
                    added.append(spec.name)
        return added

    def manifest_metadata(self) -> dict[str, Any]:
        """Structured metadata suitable for ``/opt/yeto/overlay-manifest.json`` or probes."""
        try:
            pkg_version = importlib.metadata.version("yeto-miles-plugins")
        except importlib.metadata.PackageNotFoundError:
            from yeto_miles_plugins import __version__ as pkg_version
        return {
            "package": "yeto-miles-plugins",
            "version": pkg_version,
            "supported_hook_points": sorted(UPSTREAM_LOAD_FUNCTION_HOOKS),
            "hooks": [spec.to_dict() for spec in self.list_hooks()],
            "entrypoints": self.discover_entrypoints(),
        }


_DEFAULT_REGISTRY: PluginRegistry | None = None


def get_registry() -> PluginRegistry:
    """Return the process-wide default :class:`PluginRegistry` instance."""
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        reg = PluginRegistry()
        reg.register(
            HookSpec(
                name="yeto.runtime.describe",
                hook_point="custom_config_path",
                target="yeto_miles_plugins.registry:describe_plugin_runtime",
                required_capabilities=(),
                description="Stdlib-only runtime diagnostic hook for overlay verification.",
            )
        )
        reg.discover_companion_hooks()
        _DEFAULT_REGISTRY = reg
    return _DEFAULT_REGISTRY


def register_hook(spec: HookSpec, *, overwrite: bool = False) -> HookSpec:
    return get_registry().register(spec, overwrite=overwrite)


def list_hooks(*, hook_point: str | None = None) -> list[HookSpec]:
    return get_registry().list_hooks(hook_point=hook_point)


def resolve_hook(name_or_target: str) -> Any:
    return get_registry().resolve(name_or_target)
