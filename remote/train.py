"""YOLO 학습 스크립트 (yolo-label-train-publish 파이프라인이 GPU 서버에서 실행).

내부 train.py 를 기반으로, 코드에 박혀 있던 학습/증강 파라미터를
--params JSON 파일(config.yaml 의 training 섹션)에서 읽도록 바꾼 버전입니다.

폴더 규칙 (base_dir 기준)
    <project>/datasets/v<version>/data.yaml   학습 데이터
    <project>/runs/v<version>/                학습 결과 (weights/best.pt 등)
"""

import argparse
import csv
import json
import logging
import os
import sys
from datetime import datetime, timedelta, timezone

# GUI 관련 에러 방지
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ultralytics import YOLO, settings

# 실행 시 argument 로부터 학습 대상, 버전 설정
parser = argparse.ArgumentParser(description="학습 스크립트 설정")
parser.add_argument("--project", type=str, required=True, help="프로젝트 이름 (예: kead-fall)")
parser.add_argument("--version", type=int, required=True, help="버전 번호 (예: 1)")
parser.add_argument("--base_dir", type=str, required=True, help="GPU 서버 작업 폴더")
parser.add_argument("--params", type=str, required=True, help="학습/증강 파라미터 JSON 파일")
parser.add_argument("--log_path", type=str, required=True, help="train.log, metrics.json 을 저장할 폴더")
args = parser.parse_args()

# 학습 로그를 log_path 폴더 안에 저장
output_dir = args.log_path
os.makedirs(output_dir, exist_ok=True)
log_file_path = os.path.join(output_dir, "train.log")

# logging 설정 (콘솔과 파일에 동시에 출력하도록 핸들러 설정)
logger = logging.getLogger()
logger.setLevel(logging.INFO)
formatter = logging.Formatter("%(message)s")

file_handler = logging.FileHandler(log_file_path, encoding="utf-8")
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

stream_handler = logging.StreamHandler()
stream_handler.setFormatter(formatter)
logger.addHandler(stream_handler)

# MLflow 는 끄고 TensorBoard 로그만 남깁니다.
try:
    settings.update({"mlflow": False, "tensorboard": True})
except Exception as exc:  # 설정 저장 실패는 학습을 막을 이유가 아님
    logger.info(f"⚠️ ultralytics settings 변경 실패 (무시): {exc}")

# 프로젝트 및 버전 설정
target_project = args.project
run_name = f"v{args.version}"

# 주요 폴더와 파일의 경로 정의
project_dir = os.path.join(args.base_dir, target_project)
data_yaml = os.path.join(project_dir, "datasets", run_name, "data.yaml")
save_dir = os.path.join(project_dir, "runs")
run_dir = os.path.join(save_dir, run_name)

with open(args.params, encoding="utf-8") as f:
    params = json.load(f)
model_path = params["model"]
train_kwargs = dict(params.get("train") or {})

if not os.path.isfile(data_yaml):
    logger.info(f"❌ 학습 데이터가 없습니다: {data_yaml}")
    sys.exit(2)

# 학습 시작 로그 기록
kst = timezone(timedelta(hours=9))
now = datetime.now(kst).strftime("%Y-%m-%d %H:%M:%S")
logger.info(f"🚀 Training Started ({now}): {target_project} {run_name}")
logger.info(f"📂 Data Path: {data_yaml}")
logger.info(f"📊 Result Path: {run_dir}")
logger.info(f"📝 Log File: {log_file_path}")
logger.info(f"🧠 Base Model: {model_path}")
logger.info(f"⚙️ Train Params: {json.dumps(train_kwargs, ensure_ascii=False)}")

# 가중치 파일 로드 (현재 폴더에 없으면 ultralytics 가 자동 다운로드)
if not os.path.exists(model_path):
    logger.info(f"⚠️ {model_path} 가 현재 폴더({os.getcwd()})에 없어 자동 다운로드합니다.")
model = YOLO(model_path)

# 학습 실행
results = model.train(
    data=data_yaml,
    project=save_dir,  # 결과를 [프로젝트]/runs 폴더에 저장
    name=run_name,
    exist_ok=True,
    **train_kwargs,
)

best_path = os.path.join(run_dir, "weights", "best.pt")
if not os.path.isfile(best_path):
    logger.info(f"❌ best.pt 가 생성되지 않았습니다: {best_path}")
    sys.exit(3)


def clean_key(key):
    return key.strip().replace("metrics/", "").replace("(B)", "")


def to_number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# 최종 지표: 학습 종료 시 best.pt 로 검증한 결과, 없으면 results.csv 의 마지막 epoch
metrics = {}
results_dict = getattr(results, "results_dict", None)
if results_dict:
    metrics = {clean_key(k): to_number(v) for k, v in results_dict.items()}
else:
    results_csv = os.path.join(run_dir, "results.csv")
    if os.path.isfile(results_csv):
        with open(results_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows:
            metrics = {clean_key(k): to_number(v) for k, v in rows[-1].items() if k.strip().startswith("metrics/")}
metrics = {k: v for k, v in metrics.items() if v is not None}

now = datetime.now(kst).strftime("%Y-%m-%d %H:%M:%S")
summary = {
    "project": target_project,
    "version": args.version,
    "base_model": model_path,
    "train_params": train_kwargs,
    "data": data_yaml,
    "run_dir": run_dir,
    "best": best_path,
    "best_size_bytes": os.path.getsize(best_path),
    "metrics": metrics,
    "finished_at": now,
}
with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

logger.info(f"📈 Metrics: {json.dumps(metrics, ensure_ascii=False)}")
logger.info(f"Training Completed ({now})")
