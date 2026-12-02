"""Normalize the effective V4R runtime before identity or certified-core use.

The certified chain historically sets ``CF_RUNTIME`` lazily during ``core()``.
Doing it here makes a fresh process and a resumed process use the same
effective environment, while rejecting scientific overrides that disagree
with the frozen V4R configuration.
"""

from __future__ import annotations

import os
from pathlib import Path

from target_rl import config


_UNSUPPORTED_OVERRIDES = ('AOA_OBJECTIVE', 'AOA_SURROGATE', 'AOA_SAFETY_VARIANT')


def _repository_path(value: str, root: Path) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def normalize_runtime_environment(cfg: dict, *, root: Path | None = None) -> dict:
    """Bind the effective runtime/library before any V4R identity or worker.

    The resolved config and referenced files remain in the experiment
    identity. This function changes only equivalent spellings of an already
    selected runtime; it never applies a conflicting environment override.
    """
    root = Path(root or config.ROOT).resolve()
    runtime = cfg.get('chain', {}).get('runtime')
    library = cfg.get('aero', {}).get('active')
    if not isinstance(runtime, str) or not runtime:
        raise ValueError('V4R requires chain.runtime')
    if not isinstance(library, str) or not library:
        raise ValueError('V4R requires aero.active')
    configured = _repository_path(runtime, root)
    if not configured.is_relative_to(root) or not configured.is_file():
        raise ValueError('V4R configured runtime must be an existing repository file')
    existing = os.environ.get('CF_RUNTIME')
    if existing and _repository_path(existing, root) != configured:
        raise ValueError(f'CF_RUNTIME conflicts with V4R chain.runtime: {existing!r} != {runtime!r}')
    selected = os.environ.get('TARGET_RL_LIBRARY')
    if selected and selected != library:
        raise ValueError(f'TARGET_RL_LIBRARY conflicts with V4R aero.active: {selected!r} != {library!r}')
    active = [name for name in _UNSUPPORTED_OVERRIDES if os.environ.get(name)]
    if active:
        raise ValueError('V4R does not allow ambient objective/surrogate/safety overrides: '+', '.join(active))
    for name in _UNSUPPORTED_OVERRIDES:
        os.environ.pop(name, None)
    # Use the spelling in cfg: chain.core later assigns exactly this string.
    # The resolved file is also hashed by plan_identity.dependency_manifest.
    os.environ['CF_RUNTIME'] = runtime
    os.environ['TARGET_RL_LIBRARY'] = library
    return dict(CF_RUNTIME=runtime, TARGET_RL_LIBRARY=library,
                AOA_OBJECTIVE=None, AOA_SURROGATE=None, AOA_SAFETY_VARIANT=None)
