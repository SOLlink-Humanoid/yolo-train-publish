# yolo-train-publish (MLX)

라벨 저장소 → **Hugging Face 데이터셋** → **GPU에서 YOLO 학습** → **Hugging Face 모델**까지 한 번에 돌리는 [Kubeflow Pipelines](https://www.kubeflow.org/docs/components/pipelines/) 파이프라인입니다.

- **오케스트레이션 (고정)**: 각자 PC의 Docker + [kind](https://kind.sigs.k8s.io/) 안 Kubeflow Pipelines (`scripts/local_kubeflow.sh`).
- **허브 (고정)**: Hugging Face 데이터셋·모델 repo (`vN` 태그, manifest).
- **라벨 ingest (어댑터)**: 기본 **Roboflow** (`roboflow://…`) — 동봉·실사용. 다른 저장소는 같은 계약으로 구현.
- **GPU 학습 (어댑터)**: 기본 **MLXP** (`compute.backend: mlxp`) — 동봉·실사용. 다른 환경은 compute 어댑터 하나로 구현.

확장 방법: [pipeline_extensions.md](pipeline_extensions.md). 수집기는 [robot-frame-sampler](https://github.com/SOLlink-Humanoid/robot-frame-sampler)와 같은 어댑터 방식입니다.

UI는 이 프로젝트가 만든 화면이 아니라, Kubeflow Pipelines가 제공하는 기본 웹 UI입니다. `http://localhost:8080`은 로컬 클러스터의 `ml-pipeline-ui`에 포트 포워딩한 주소입니다.

## 파이프라인 단계

| 단계 | 하는 일 |
|------|---------|
| `preflight` | compute·HF·라벨 소스·버전 확인 (업로드 없음) |
| `ingest` | 라벨 어댑터 export → HF 데이터셋 repo `vN` |
| `mlx_sync` | HF 데이터셋 → compute 쪽 스테이징 (MLXP 기본) |
| `mlx_train` | 스테이징 데이터로 Ultralytics 학습 (MLXP 기본) |
| `publish` | compute에서 가중치 수집 → HF 모델 repo `vN` |

동일한 입력(라벨 소스, HF repo, 학습 파라미터, MLXP worker 설정 등)이면 manifest digest가 같아지고, 이미 끝난 단계는 **스킵**합니다. `pipeline.version: 0`이면 manifest가 일치하는 기존 `vN`을 재사용하고, 없으면 다음 번호를 씁니다.

```mermaid
flowchart LR
  subgraph local["이 PC (kind)"]
    KFP[Kubeflow Pipelines]
  end
  RF[Roboflow]
  HFds[(HF dataset repo)]
  HFm[(HF model repo)]
  subgraph mlxp["MLXP"]
    Vol[(볼륨 PVC)]
    GPU[GPU train pod]
  end
  KFP --> RF
  KFP --> HFds
  KFP --> Vol
  KFP --> GPU
  KFP --> HFm
```

## 사전 준비

| 항목 | 설명 |
|------|------|
| Docker Desktop | 실행 중이어야 함. Apple Silicon은 RAM·CPU를 넉넉히 (첫 기동 시 이미지 다운로드에 수 분~십 수 분). |
| [kind](https://kind.sigs.k8s.io/), [kubectl](https://kubernetes.io/docs/tasks/tools/) | 예: `brew install kind kubectl` |
| Python 3.11+ | 로컬에서 `compile` / `secret` / `check`용 |
| Roboflow | Private API Key, `roboflow://워크스페이스/프로젝트/버전` 형식 URL |
| Hugging Face | 데이터셋·모델 repo에 **쓰기** 가능한 토큰 (repo 미리 생성 권장) |
| MLXP | 프로젝트 kubeconfig, 네임스페이스(예: `p-omni`), 사용할 **PVC 이름**, GPU가 배치되는 **노트북과 동일한 pod 라벨** |

비밀번호·토큰·kubeconfig는 **git에 올리지 마세요**. `local/config.yaml`, `local/credentials.yaml`, `local/*.kubeconfig*` 등은 저장소에 커밋하지 않습니다.

## 1. 저장소 받기와 Python 환경

```bash
git clone <이 저장소 URL>
cd yolo-train-publish

# 가상환경과 컴파일에 필요한 패키지 (한 번만)
scripts/compile_mlx.sh
# 또는 수동:
# python3 -m venv .venv
# .venv/bin/pip install "kfp==2.7.0" "kfp-kubernetes==1.2.0" "PyYAML>=6.0" "huggingface_hub>=0.26.0,<1"
```

## 2. 설정 파일 (`local/`)

```bash
cp local/config.example.yaml local/config.yaml
cp local/credentials.example.yaml local/credentials.yaml
```

### `local/config.yaml`에서 꼭 맞출 것

- **`pipeline.project`**: MLXP 볼륨 아래 폴더 이름으로 쓰입니다.
- **`label_source.url`**: `roboflow://...` (키는 credentials에).
- **`hf_dataset.url`**, **`hf_model.url`**: HF repo URL.
- **`mlxp.namespace`**: MLXP Kubernetes 네임스페이스.
- **`mlxp.work_dir`**: 볼륨 위 작업 루트. **`mlxp.worker.mount_path` 아래 경로**여야 합니다.
- **`mlxp.worker`**: 권장 방식. `volume_claim`, `mount_path`, `gpu` / `cpu` / `memory`, **`labels`**(아래 참고).
- **`kubeflow.kube_context`**: 로컬 kind 사용 시 `kind-yolo-pipeline` (`scripts/local_kubeflow.sh`의 기본 클러스터 이름과 같음).

노트북 안에서만 돌리려면 `mlxp.worker` 블록을 제거하고 `mlxp.notebook`에 실행 중인 노트북 pod 이름을 넣습니다. GPU worker pod 방식이 이 README의 기준 경로입니다.

### MLXP worker `labels` 찾기

볼륨이 특정 GPU 존에 묶여 있으면, **그 볼륨을 쓰는 노트북 pod**와 같은 `*-pod-default: "true"` 라벨이 필요합니다.

```bash
kubectl --kubeconfig local/omni_kubeconfig.yaml -n p-omni get pod <노트북이름>-0 --show-labels
```

예시 (값은 환경마다 다름):

```yaml
labels:
  h200-pod-default: "true"
  private-h200-bigwaverobotics-0-pod-default: "true"
```

### `local/credentials.yaml`

| 키 | 내용 |
|----|------|
| `label_source.token` | Roboflow Private API Key |
| `hf_dataset.token` | HF write token |
| `hf_model.token` | 비우면 dataset token 사용 |
| `mlxp.kubeconfig_file` | MLXP kubeconfig **파일 경로** (예: `local/omni_kubeconfig.yaml`) |

## 3. 로컬 Kubeflow Pipelines 클러스터

```bash
scripts/local_kubeflow.sh up      # 첫 실행: kind 생성 + Kubeflow Pipelines 설치 (시간 소요)
scripts/local_kubeflow.sh status  # pod 상태 확인
```

- **UI 열기** (터미널을 하나 잡아 둠): `scripts/local_kubeflow.sh ui` → [http://localhost:8080](http://localhost:8080)
- **일시 정지**: `scripts/local_kubeflow.sh stop` (run 기록 유지)
- **완전 삭제**: `scripts/local_kubeflow.sh down`

`kind create cluster` 직후 kubectl 현재 context가 바뀔 수 있습니다. 이 스크립트는 이전 context로 되돌리며, 이후 명령은 `--context kind-yolo-pipeline`을 씁니다.

## 4. 인증 점검 · Secret · 컴파일

순서는 **클러스터가 `up` 상태**일 때 아래와 같습니다.

```bash
.venv/bin/python cli_mlx.py check    # Roboflow/HF/MLXP preflight만 로컬에서 실행 (업로드 없음)
.venv/bin/python cli_mlx.py secret   # credentials → 클러스터 Secret (kubeflow 네임스페이스)
.venv/bin/python compile_mlx.py      # build/yolo-train-publish-mlx.yaml + 코드 ConfigMap 생성
```

- **`check`**: MLXP에 짧게 CPU data pod를 띄워 볼륨·python·pip 등을 확인합니다. 실패하면 여기서 먼저 고칩니다.
- **`secret`**: Secret 이름은 `kubeflow.credentials_secret`(기본 `yolo-train-publish-credentials`). 키는 Roboflow/HF 토큰과 `MLX_KUBECONFIG`입니다.
- **`compile_mlx.py`**: YAML은 `local/config.yaml` 값을 기본 파라미터로 넣습니다. 동시에 단계 코드를 ConfigMap(`yolo-pipeline-code-<해시>`)으로 **같은 클러스터에 올립니다**. 코드를 바꾼 뒤에는 반드시 다시 `compile_mlx.py`를 실행하세요. 클러스터가 꺼져 있으면 컴파일이 실패합니다.

## 5. Run 실행 (Kubeflow UI)

1. 다른 터미널에서 `scripts/local_kubeflow.sh ui` 로 UI를 연다.
2. **Pipelines** → **Upload pipeline** → `build/yolo-train-publish-mlx.yaml` 선택.
3. **Create run** → 파라미터 확인(보통 config 기본값 그대로) → **Start**.

Run이 진행되는 동안:

- UI에서 단계별 로그 확인.
- MLXP: `kubectl --kubeconfig local/omni_kubeconfig.yaml -n <mlxp.namespace> get pods -l app.kubernetes.io/managed-by=yolo-train-publish`

정상적으로 끝나면 HF 데이터셋·모델 repo에 `vN` 태그가 생기고, MLXP 볼륨에 `datasets/vN`, `runs/vN`이 남습니다. 파이프라인이 만든 MLXP pod는 단계가 끝나면 삭제됩니다.

같은 설정으로 다시 run하면 ingest / sync / train / publish가 모두 스킵되는지 확인할 수 있습니다.

## 6. 자주 묻는 문제

| 증상 | 확인 |
|------|------|
| compile 시 ConfigMap / cluster 연결 실패 | `scripts/local_kubeflow.sh up` 후 재시도 |
| MLXP pod가 `Pending` | GPU 부족, `labels` 불일치, PVC와 다른 존 — 노트북 pod 라벨·스케줄링과 맞추기 |
| HF sync가 오래 걸림 또는 429 | 무료 계정 API 한도; 파이프라인이 자동으로 대기·재개함 |
| UI에서 run 중단 | worker/train pod도 정리되는 것이 기본; 강제 kill 시 학습만 남을 수 있음 |
| Argo workflow 크기 오류 | 오래된 YAML(코드가 명령에 포함된 것) — 최신 `compile_mlx.py`로 다시 빌드 |

## 7. 저장소 안의 다른 CLI

- **`cli_mlx.py`**: 이 문서의 MLX 파이프라인 (`secret`, `check`).
- **`cli.py`**: 예전 SSH/jump 호스트 기반 GPU 서버용 파이프라인 (`yolo-train-publish.yaml`). MLX worker 방식과는 별개입니다.

## 8. 운영 메모

- MLXP 볼륨에 예전 경로(`.../yolo-label-train-publish`)로 이미 데이터·학습 결과가 있으면, manifest가 바뀌지 않도록 `mlxp.work_dir`를 **기존 경로 그대로** 둘 수 있습니다. 새 환경에서는 `yolo-train-publish` 경로를 쓰면 됩니다.
- 로컬 kind는 **학습을 하지 않습니다**. 학습은 항상 MLXP GPU pod에서만 일어납니다.
- `build/`와 클러스터 안 Secret·ConfigMap은 환경마다 다릅니다. 팀원마다 자기 PC에서 `secret` + `compile`을 실행하는 것이 안전합니다.
- MLXP 계정·볼륨이 없는 사람은 `check`와 ingest까지는 맞출 수 있으나, **sync/train부터 MLXP와 GPU가 필요**합니다.