# Pipeline extensions (label source + compute)

Kubeflow orchestration and **Hugging Face** dataset/model repos stay fixed. Swap adapters for:

| Adapter | URI / config | Bundled example |
|---------|----------------|-----------------|
| Label store → HF ingest | `label_source.url` scheme | `roboflow://…` |
| GPU staging + train + weights pickup | `compute.backend` | `mlxp` |

Roboflow and MLXP are **reference implementations you can run as-is** (see `local/config.example.yaml`).

## Label source (`LabelSourceAdapter`)

1. Subclass `yolo_pipeline.label_source_adapter.LabelSourceAdapter`.
2. Implement `pin_version`, `resolve_ingest` (return download URL + auth for `steps.py` ingest; never log tokens).
3. Register: `register_label_source("scheme", factory)` in `local/plugins.py` or in-tree next to Roboflow.

Roboflow: `roboflow_label_adapter.py` + `roboflow_source.py`.

## Compute (`ComputeBackend`)

One adapter covers dataset staging on the GPU side, training, and collecting `best.pt` for the publish step (HF upload stays in `mlx_steps.publish`).

Methods: `preflight_compute`, `sync_dataset`, `run_training`, `collect_publish_artifacts`.

Register: `register_compute_backend("id", factory)`. Default id: `mlxp` (`mlx/mlx_compute_backend.py`).

## Credentials

Keep secrets in `local/credentials.yaml` and Kubernetes Secrets (`cli_mlx.py secret`). Adapters must not print tokens, signed URLs with keys, or kubeconfig contents.