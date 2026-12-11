#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${SCRIPT_DIR}/../models"
mkdir -p "${MODELS_DIR}"

PALM_URL="https://huggingface.co/opencv/palm_detection_mediapipe/resolve/main/palm_detection_mediapipe_2023feb.onnx"
LANDMARK_URL="https://huggingface.co/opencv/handpose_estimation_mediapipe/resolve/main/handpose_estimation_mediapipe_2023feb.onnx"

download_file() {
  local url="$1"
  local dest="$2"
  echo "正在下载: $(basename "${dest}") ..."
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 --progress-bar -o "${dest}" "${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "${dest}" "${url}"
  else
    echo "错误: 未找到 curl 或 wget，请手动下载 ${url}" >&2
    exit 1
  fi
}

download_file "${PALM_URL}" "${MODELS_DIR}/palm_detection_mediapipe_2023feb.onnx"
download_file "${LANDMARK_URL}" "${MODELS_DIR}/handpose_estimation_mediapipe_2023feb.onnx"

echo "所有 ONNX 模型已下载完成: ${MODELS_DIR}"
