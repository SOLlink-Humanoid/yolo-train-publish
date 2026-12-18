"""Built-in Roboflow label source (reference + production)."""

from __future__ import annotations

from yolo_pipeline import roboflow_source
from yolo_pipeline.label_source_adapter import LabelSourceAdapter, LabelSourceError, TokenGetter


class RoboflowLabelAdapter(LabelSourceAdapter):
    def backend_id(self) -> str:
        return "roboflow"

    def pin_version(self, url: str, get_token: TokenGetter) -> str:
        try:
            return roboflow_source.pin_version(url, get_token())
        except roboflow_source.RoboflowSourceError as exc:
            raise LabelSourceError(str(exc)) from exc

    def resolve_ingest(self, url: str, auth: str, get_token: TokenGetter) -> tuple[str, str]:
        if not roboflow_source.is_roboflow(url):
            raise LabelSourceError(f"not a roboflow:// URL: {url!r}")
        try:
            link = roboflow_source.export_link(url, get_token())
        except roboflow_source.RoboflowSourceError as exc:
            raise LabelSourceError(str(exc)) from exc
        return link, "none"

    def assert_pinned_for_manifest(self, url: str) -> None:
        super().assert_pinned_for_manifest(url)
        parsed = roboflow_source.parse(url)
        if not parsed or not parsed[2].isdigit():
            raise LabelSourceError(
                "label source is not pinned to a version number "
                "(preflight should resolve roboflow://.../latest)"
            )


def build_roboflow_label_adapter() -> LabelSourceAdapter:
    return RoboflowLabelAdapter()