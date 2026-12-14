#!/usr/bin/env bash
# GPU 서버 학습 환경 셋업 (yolo-label-train-publish 파이프라인이 run.sh 에서 source 합니다).
# 내부 학습 환경 셋업 스크립트를 기반으로 하되, 서버 전역 파이썬을 건드리지 않도록
# 작업 폴더의 가상환경(VENV_DIR)에 설치합니다.
#
# 입력 환경 변수
#   PYTHON_BIN            가상환경을 만들 때 쓸 파이썬 (기본 python3)
#   ULTRALYTICS_VERSION   설치할 ultralytics 버전 (기본 8.4.33)
#   VENV_DIR              가상환경 경로
# 출력 환경 변수
#   YLP_PYTHON            학습에 사용할 파이썬 실행 파일

PYTHON_BIN="${PYTHON_BIN:-python3}"
ULTRALYTICS_VERSION="${ULTRALYTICS_VERSION:-8.4.33}"
VENV_DIR="${VENV_DIR:?VENV_DIR is required}"
STAMP_FILE="${VENV_DIR}/.ylp-ultralytics-version"

# GUI 관련 에러를 방지하기 위한 환경 변수 설정
export QT_QPA_PLATFORM=offscreen
export opencv_videoio_priority_msmf=0

echo "*** [1/4] 파이썬 가상환경 준비 (${VENV_DIR}) ***"
if ! command -v "${PYTHON_BIN}" > /dev/null 2>&1; then
    echo "❌ ${PYTHON_BIN} 를 찾을 수 없습니다. config.yaml 의 gpu_server.python_bin 을 확인하세요."
    return 1
fi
if [ ! -x "${VENV_DIR}/bin/python" ]; then
    # --system-site-packages: 서버에 이미 설치된 CUDA 용 torch 가 있으면 그대로 재사용
    if ! "${PYTHON_BIN}" -m venv --system-site-packages "${VENV_DIR}"; then
        echo "❌ 가상환경 생성 실패. Ubuntu 라면 'sudo apt install python3-venv' 가 필요할 수 있습니다."
        rm -rf "${VENV_DIR}"
        return 1
    fi
fi
YLP_PYTHON="${VENV_DIR}/bin/python"
export YLP_PYTHON

echo "*** [2/4] 패키지 통합 설치 (ultralytics==${ULTRALYTICS_VERSION}) ***"
if [ "$(cat "${STAMP_FILE}" 2> /dev/null)" = "${ULTRALYTICS_VERSION}" ]; then
    echo ">> 이미 설치되어 있어 건너뜁니다."
else
    # 의존성 패키지 우선 설치
    if ! "${YLP_PYTHON}" -m pip install --quiet --disable-pip-version-check --no-cache-dir \
        "ultralytics==${ULTRALYTICS_VERSION}" \
        tensorboard \
        pandas; then
        echo "❌ 패키지 설치 실패"
        return 1
    fi
    # GUI 의존성이 있는 OpenCV 를 지우고 Headless 를 단독으로 덮어씌워 설치
    "${YLP_PYTHON}" -m pip uninstall --quiet -y opencv-python opencv-contrib-python > /dev/null 2>&1
    if ! "${YLP_PYTHON}" -m pip install --quiet --disable-pip-version-check --no-cache-dir \
        --force-reinstall --no-deps opencv-python-headless; then
        echo "❌ opencv-python-headless 설치 실패"
        return 1
    fi
    echo "${ULTRALYTICS_VERSION}" > "${STAMP_FILE}"
fi

echo "*** [3/4] GPU 확인 ***"
if command -v nvidia-smi > /dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
else
    echo ">> nvidia-smi 없음 (CPU 학습만 가능)"
fi

echo "*** [4/4] 라이브러리 로드 테스트 ***"
# ultralytics 는 처음 import 될 때의 현재 폴더를 기준으로 설정 파일을 만들기 때문에 작업 폴더에서 실행
if ! (cd "${VENV_DIR}/.." && "${YLP_PYTHON}" -c "
import cv2
import torch
import ultralytics
print(f'>> OpenCV: {cv2.__version__} (Headless OK)')
print(f'>> YOLO: {ultralytics.__version__} (OK)')
print(f'>> Torch: {torch.__version__} / CUDA 사용 가능: {torch.cuda.is_available()} / GPU 수: {torch.cuda.device_count()}')
print('>> 전체 라이브러리 정상 로드 확인')
"); then
    echo "❌ 라이브러리 로드 실패"
    rm -f "${STAMP_FILE}"
    return 1
fi

echo "--------------------"
echo "✅ Train 환경 셋업 완료"
echo "--------------------"
