"""Global fallback switch and mode-resolution helpers for ``yeto-fabric`` routes.

All Phase 1-3 tunnel consolidations (NC/site WebSocket relays, engine node
dual-channel reverse tunnels, sandbox ``RecordsProxy`` callbacks, and intranet
OSS persistent tunnels) default to their legacy implementations and opt in
explicitly. Operators can set a single environment variable::

    YETO_FABRIC_BACKEND=legacy|rust    # default: legacy

Resolution contract:

1. **Unset (default)**: global mode is ``legacy``. Components without an
   explicit per-component override run on their legacy backend with zero
   behavior or output change. A component that explicitly sets
   ``backend="fabric"`` (or ``YETO_RL_STORE_OSS_RELAY_MODE=fabric``) runs on
   the ``yeto-fabric`` backend.
2. **Explicit ``YETO_FABRIC_BACKEND=legacy``**: emergency kill-switch. Every
   Phase 1-3 component immediately falls back to its legacy implementation even
   if its config file or component env var requested ``fabric``, and emits an
   explicit backend mode log line so operators can verify the active path.
3. **Explicit ``YETO_FABRIC_BACKEND=rust``**: enables ``fabric`` for components
   that did not explicitly opt out to their legacy backend, and emits an
   explicit backend mode log line.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import logging
import os

FABRIC_BACKEND_ENV = "YETO_FABRIC_BACKEND"
BACKEND_LEGACY = "legacy"
BACKEND_RUST = "rust"
VALID_GLOBAL_BACKENDS = frozenset({BACKEND_LEGACY, BACKEND_RUST})

_LOGGER = logging.getLogger("yeto.fabric_backend")


@dataclass(frozen=True)
class BackendResolution:
    """Resolved backend mode for one tunnel or relay component."""

    component: str
    effective: str
    configured: str | None
    global_env: str | None
    forced_legacy: bool
    reason: str

    def log_line(self) -> str:
        """Return an explicit, single-line operational mode log message."""
        cfg_text = self.configured if self.configured is not None else "default"
        env_text = self.global_env if self.global_env is not None else "unset"
        return (
            f"[yeto-fabric] component={self.component} backend={self.effective} "
            f"({self.reason}; configured={cfg_text}; {FABRIC_BACKEND_ENV}={env_text})"
        )


def global_fabric_backend_explicit(environ: Mapping[str, str] | None = None) -> str | None:
    """Return the validated ``YETO_FABRIC_BACKEND`` value if explicitly set, else ``None``.

    Raises :class:`ValueError` if set to any value other than ``legacy`` or ``rust``.
    """
    env = os.environ if environ is None else environ
    raw = env.get(FABRIC_BACKEND_ENV)
    if raw is None or not str(raw).strip():
        return None
    norm = str(raw).strip().lower()
    if norm not in VALID_GLOBAL_BACKENDS:
        raise ValueError(
            f"{FABRIC_BACKEND_ENV} must be one of {sorted(VALID_GLOBAL_BACKENDS)}, got {raw!r}"
        )
    return norm


def global_fabric_backend(environ: Mapping[str, str] | None = None) -> str:
    """Return the effective global backend (``'legacy'`` when unset, or ``'rust'``)."""
    explicit = global_fabric_backend_explicit(environ)
    return BACKEND_LEGACY if explicit is None else explicit


def is_forced_legacy(environ: Mapping[str, str] | None = None) -> bool:
    """Return ``True`` when ``YETO_FABRIC_BACKEND=legacy`` is explicitly set."""
    return global_fabric_backend_explicit(environ) == BACKEND_LEGACY


def resolve_component_backend(
    component: str,
    configured: str | None = None,
    *,
    legacy_name: str = BACKEND_LEGACY,
    fabric_name: str = "fabric",
    environ: Mapping[str, str] | None = None,
    emit_log: bool = True,
    logger: logging.Logger | None = None,
) -> BackendResolution:
    """Resolve the active backend for ``component`` under ``YETO_FABRIC_BACKEND``.

    Parameters
    ----------
    component:
        Logical component identifier (e.g. ``"engine_tunnel"``,
        ``"records_relay"``, ``"agentic_tunnel"``, ``"oss_relay"``).
    configured:
        Component-level configured backend name, or ``None`` if omitted.
    legacy_name:
        Name of the component's legacy backend (e.g. ``"ssh"``, ``"ossutil"``,
        or ``"legacy"``).
    fabric_name:
        Name of the component's ``yeto-fabric`` backend (default ``"fabric"``).
    environ:
        Environment mapping (defaults to ``os.environ``).
    emit_log:
        Emit a mode log entry when ``YETO_FABRIC_BACKEND`` is explicitly set or
        when the ``fabric`` backend is selected. Default untouched legacy paths
        log only at ``DEBUG`` so dry-run and golden output remain unchanged.
    logger:
        Optional logger instance (defaults to ``logging.getLogger("yeto.fabric_backend")``).
    """
    valid_component = (legacy_name, fabric_name)
    norm_configured: str | None = None
    if configured is not None:
        if not isinstance(configured, str):
            raise ValueError(
                f"{component}: backend must be one of {list(valid_component)}, got {configured!r}"
            )
        norm_configured = configured.strip().lower()
        if norm_configured not in valid_component:
            raise ValueError(
                f"{component}: backend must be one of {list(valid_component)}, got {configured!r}"
            )

    global_env = global_fabric_backend_explicit(environ)

    if global_env == BACKEND_LEGACY:
        forced = norm_configured == fabric_name
        reason = (
            f"forced fallback by {FABRIC_BACKEND_ENV}=legacy"
            if forced
            else f"legacy selected by {FABRIC_BACKEND_ENV}=legacy"
        )
        res = BackendResolution(
            component=component,
            effective=legacy_name,
            configured=norm_configured,
            global_env=global_env,
            forced_legacy=forced,
            reason=reason,
        )
    elif global_env == BACKEND_RUST:
        if norm_configured == legacy_name:
            res = BackendResolution(
                component=component,
                effective=legacy_name,
                configured=norm_configured,
                global_env=global_env,
                forced_legacy=False,
                reason=f"component explicitly pinned to {legacy_name}",
            )
        else:
            res = BackendResolution(
                component=component,
                effective=fabric_name,
                configured=norm_configured,
                global_env=global_env,
                forced_legacy=False,
                reason=f"enabled by {FABRIC_BACKEND_ENV}=rust",
            )
    else:
        if norm_configured == fabric_name:
            res = BackendResolution(
                component=component,
                effective=fabric_name,
                configured=norm_configured,
                global_env=None,
                forced_legacy=False,
                reason=f"component configured {fabric_name}",
            )
        else:
            res = BackendResolution(
                component=component,
                effective=legacy_name,
                configured=norm_configured,
                global_env=None,
                forced_legacy=False,
                reason="default legacy path",
            )

    if emit_log:
        log = _LOGGER if logger is None else logger
        if res.forced_legacy:
            log.warning("%s", res.log_line())
        elif res.global_env is not None or res.effective == fabric_name:
            log.info("%s", res.log_line())
        else:
            log.debug("%s", res.log_line())

    return res


__all__ = (
    "BACKEND_LEGACY",
    "BACKEND_RUST",
    "BackendResolution",
    "FABRIC_BACKEND_ENV",
    "VALID_GLOBAL_BACKENDS",
    "global_fabric_backend",
    "global_fabric_backend_explicit",
    "is_forced_legacy",
    "resolve_component_backend",
)
