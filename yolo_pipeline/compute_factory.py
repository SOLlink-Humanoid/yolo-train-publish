"""Select a compute backend (default: bundled MLXP)."""

from __future__ import annotations

from collections.abc import Callable

from yolo_pipeline.compute_adapter import ComputeBackend, ComputeError

BackendFactory = Callable[[], ComputeBackend]

_REGISTRY: dict[str, BackendFactory] = {}


def register_compute_backend(backend_id: str, factory: BackendFactory) -> None:
    key = backend_id.lower().strip()
    if not key:
        raise ValueError("backend_id must not be empty")
    _REGISTRY[key] = factory


def supported_compute_backends() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


def get_compute_backend(backend_id: str) -> ComputeBackend:
    key = (backend_id or "mlxp").strip().lower() or "mlxp"
    factory = _REGISTRY.get(key)
    if factory is None:
        names = ", ".join(supported_compute_backends()) or "(none)"
        raise ComputeError(
            f"unknown compute.backend {key!r}; supported: {names}. "
            f"Implement ComputeBackend and register_compute_backend({key!r}, …)."
        )
    return factory()


def _register_builtins() -> None:
    from yolo_pipeline.mlx.mlx_compute_backend import build_mlxp_compute_backend

    register_compute_backend("mlxp", build_mlxp_compute_backend)


def _load_local_plugins() -> None:
    import importlib.util
    from pathlib import Path

    plugin_path = Path(__file__).resolve().parent.parent / "local" / "plugins.py"
    if not plugin_path.is_file():
        return
    spec = importlib.util.spec_from_file_location("yolo_train_publish_local_plugins", plugin_path)
    if spec is None or spec.loader is None:
        return
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


_register_builtins()
_load_local_plugins()