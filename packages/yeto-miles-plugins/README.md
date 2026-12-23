# `yeto-miles-plugins`

Standalone, pure-Python (stdlib-only) plugin package layered onto pinned
upstream `radixark/miles` official container images by
`docker/miles-overlay/build.sh`.

## Design Rules

1. **Zero heavy dependencies**: `pyproject.toml` declares `dependencies = []` so
   building and installing the wheel never pulls `torch`, CUDA, `sglang`, or
   `miles`. Any runtime library needed inside a specific hook must be imported
   lazily inside that hook callable.
2. **Upstream-first extension points**: All Yeto customizations (weight release
   hooks, loss variants, shape-free parameter layout hooks, rollout providers)
   should integrate through upstream `radixark/miles`'s `load_function` hook
   slots listed in `yeto_miles_plugins.registry.UPSTREAM_LOAD_FUNCTION_HOOKS`
   rather than patching upstream files.
3. **Overlay packaging**: Layer 2 of the three-layer overlay unpacks the built
   `yeto_miles_plugins-*.whl` directly into the base image's `site-packages`
   without a Docker daemon and records its version and SHA-256 in
   `/opt/yeto/overlay-manifest.json`.

## Building the Wheel

```bash
python -m pip wheel --no-deps --no-build-isolation \
  packages/yeto-miles-plugins -w dist/
# or, when `build` is installed:
python -m build --wheel --no-isolation packages/yeto-miles-plugins
```

## Discovering Hooks

```python
from yeto_miles_plugins import get_registry, list_hooks, resolve_hook

reg = get_registry()
for hook in list_hooks():
    print(hook.name, hook.cli_flag, hook.dotted_path)
```
