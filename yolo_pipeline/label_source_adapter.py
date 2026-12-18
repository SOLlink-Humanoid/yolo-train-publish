"""Label-store adapters: export labeled data for the HF ingest step.

Hugging Face dataset upload stays in steps.py. Each adapter turns ``label_source.url``
into a downloadable URL (and auth mode) the generic ingest step understands.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable
from urllib.parse import urlsplit

TokenGetter = Callable[[], str]


class LabelSourceError(Exception):
    """Misconfigured URL or rejected export request."""


class LabelSourceAdapter(ABC):
    @abstractmethod
    def backend_id(self) -> str:
        """Short id for logs (e.g. ``roboflow``)."""

    def scheme(self) -> str:
        return self.backend_id()

    @abstractmethod
    def pin_version(self, url: str, get_token: TokenGetter) -> str:
        """Resolve ``latest`` (if any) to a pinned URL for manifests and idempotent runs."""

    @abstractmethod
    def resolve_ingest(self, url: str, auth: str, get_token: TokenGetter) -> tuple[str, str]:
        """Return ``(download_url, auth)`` for steps.py ingest. Never log secrets."""

    def assert_pinned_for_manifest(self, url: str) -> None:
        """Raise :class:`LabelSourceError` if the URL is not pinned enough for a run manifest."""
        parts = urlsplit((url or "").strip())
        scheme = parts.scheme.lower()
        if scheme != self.scheme():
            raise LabelSourceError(f"expected {self.scheme()}:// URL, got {url!r}")