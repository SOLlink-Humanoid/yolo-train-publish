"""Select a label-store adapter from ``label_source.url`` (URI scheme)."""

from __future__ import annotations

from collections.abc import Callable
from urllib.parse import urlsplit

from yolo_pipeline.label_source_adapter import LabelSourceAdapter, LabelSourceError, TokenGetter
from yolo_pipeline.pipeline_manifest import public_url

AdapterFactory = Callable[[], LabelSourceAdapter]

_REGISTRY: dict[str, AdapterFactory] = {}


def register_label_source(scheme: str, factory: AdapterFactory) -> None:
    key = scheme.lower().strip()
    if not key:
        raise ValueError("scheme must not be empty")
    _REGISTRY[key] = factory


def supported_label_schemes() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


def _scheme(url: str) -> str:
    scheme = urlsplit((url or "").strip()).scheme.lower()
    if not scheme:
        raise LabelSourceError(f"label_source.url must include a scheme (e.g. roboflow://…), got {url!r}")
    return scheme


def get_label_adapter(url: str) -> LabelSourceAdapter:
    scheme = _scheme(url)
    factory = _REGISTRY.get(scheme)
    if factory is None:
        schemes = ", ".join(supported_label_schemes()) or "(none)"
        raise LabelSourceError(
            f"no label adapter for scheme {scheme!r}; supported: {schemes}. "
            f"Implement LabelSourceAdapter and register_label_source({scheme!r}, …)."
        )
    return factory()


def pin_label_source(url: str, get_token: TokenGetter) -> str:
    scheme = _scheme(url)
    factory = _REGISTRY.get(scheme)
    if factory is None:
        return url.strip()
    return factory().pin_version(url, get_token)


def resolve_label_ingest(
    url: str,
    auth: str,
    get_token: TokenGetter,
    *,
    skip_download: bool,
) -> tuple[str, str]:
    """``skip_download``: HF already has this version; pass a safe URL into steps.py only."""
    if skip_download:
        return public_url(url), auth or "none"
    scheme = _scheme(url)
    factory = _REGISTRY.get(scheme)
    if factory is None:
        return url.strip(), auth or "none"
    return factory().resolve_ingest(url, auth, get_token)


def assert_label_pinned_for_manifest(url: str) -> None:
    scheme = _scheme(url)
    factory = _REGISTRY.get(scheme)
    if factory is None:
        return
    factory().assert_pinned_for_manifest(url)


def _register_builtins() -> None:
    from yolo_pipeline.roboflow_label_adapter import build_roboflow_label_adapter

    register_label_source("roboflow", build_roboflow_label_adapter)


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