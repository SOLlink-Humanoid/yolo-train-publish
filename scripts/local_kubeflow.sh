#!/usr/bin/env bash
# Kubeflow Pipelines on this machine: a kind cluster (Kubernetes inside Docker) with nothing
# but Kubeflow Pipelines installed. Training does not run here; the pipeline steps only talk to
# Roboflow, Hugging Face and MLXP from this cluster.
#
#   scripts/local_kubeflow.sh up       create the cluster (or start it again) and install Kubeflow Pipelines
#   scripts/local_kubeflow.sh ui       open the Kubeflow Pipelines UI on http://localhost:8080 (Ctrl-C to close)
#   scripts/local_kubeflow.sh status   show the Kubeflow Pipelines pods
#   scripts/local_kubeflow.sh stop     pause the cluster (frees CPU/memory; pipelines and run history are kept)
#   scripts/local_kubeflow.sh down     delete the cluster (pipelines and run history are lost)
#
# Needs Docker Desktop (running), kind and kubectl:  brew install kind kubectl
set -euo pipefail

CLUSTER="${CLUSTER:-yolo-pipeline}"              # kubectl context: kind-<CLUSTER> (kubeflow.kube_context in config.yaml)
PIPELINE_VERSION="${PIPELINE_VERSION:-2.18.3}"   # Kubeflow Pipelines release
UI_PORT="${UI_PORT:-8080}"
CONTEXT="kind-${CLUSTER}"
NODE="${CLUSTER}-control-plane"
MANIFESTS="github.com/kubeflow/pipelines/manifests/kustomize"

fail() { echo "error: $*" >&2; exit 1; }
k() { kubectl --context "$CONTEXT" "$@"; }

check_tools() {
  command -v docker >/dev/null 2>&1 || fail "docker is not installed (install Docker Desktop)"
  command -v kind >/dev/null 2>&1 || fail "kind is not installed: brew install kind"
  command -v kubectl >/dev/null 2>&1 || fail "kubectl is not installed: brew install kubectl"
  docker info >/dev/null 2>&1 || fail "Docker is not running; start Docker Desktop first"
}

cluster_exists() { kind get clusters 2>/dev/null | grep -qx "$CLUSTER"; }

up() {
  check_tools
  if cluster_exists; then
    # After a reboot, a Docker restart or `stop`, the cluster's container is not running.
    docker start "$NODE" >/dev/null
  else
    # kind makes its new context the current one; put back whatever kubectl pointed at before
    # (this script always names its context explicitly).
    previous="$(kubectl config current-context 2>/dev/null || true)"
    kind create cluster --name "$CLUSTER"
    if [ -n "$previous" ]; then kubectl config use-context "$previous" >/dev/null; fi
  fi
  k wait --for=condition=Ready node --all --timeout=300s

  k apply -k "${MANIFESTS}/cluster-scoped-resources?ref=${PIPELINE_VERSION}"
  k wait --for=condition=established --timeout=120s crd/workflows.argoproj.io
  k apply -k "${MANIFESTS}/env/platform-agnostic?ref=${PIPELINE_VERSION}"

  if [ "$(k get nodes -o jsonpath='{.items[0].status.nodeInfo.architecture}')" = "arm64" ]; then
    # Apple Silicon: this component has no arm64 image. It only serves pipelines written for
    # Kubeflow Pipelines v1, so it is switched off rather than left failing.
    k -n kubeflow scale deployment metadata-writer --replicas=0
  fi

  echo "Waiting for Kubeflow Pipelines to start (the first time images are downloaded; this takes several minutes) ..."
  if ! k -n kubeflow wait --for=condition=Available deployment --all --timeout=1500s; then
    k -n kubeflow get pods
    fail "some Kubeflow Pipelines components did not start; see the list above"
  fi
  echo
  echo "Kubeflow Pipelines ${PIPELINE_VERSION} is running in the cluster '${CONTEXT}'."
  echo "Next:"
  echo "  python cli_mlx.py secret          # credentials -> Secret in this cluster"
  echo "  python compile_mlx.py             # build/yolo-label-train-publish-mlx.yaml"
  echo "  scripts/local_kubeflow.sh ui      # http://localhost:${UI_PORT} -> Pipelines -> Upload pipeline -> Create run"
}

ui() {
  check_tools
  cluster_exists || fail "the cluster does not exist yet: scripts/local_kubeflow.sh up"
  echo "Kubeflow Pipelines UI: http://localhost:${UI_PORT}   (Ctrl-C closes this connection, not the cluster)"
  k -n kubeflow port-forward svc/ml-pipeline-ui "${UI_PORT}:80"
}

status() {
  check_tools
  cluster_exists || fail "the cluster does not exist: scripts/local_kubeflow.sh up"
  k -n kubeflow get pods
}

stop() {
  check_tools
  cluster_exists || fail "the cluster does not exist"
  docker stop "$NODE" >/dev/null
  echo "stopped. Start it again with: scripts/local_kubeflow.sh up"
}

down() {
  check_tools
  kind delete cluster --name "$CLUSTER"
}

case "${1:-}" in
  up | ui | status | stop | down) "$1" ;;
  *) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
