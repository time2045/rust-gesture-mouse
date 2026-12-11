# ONNX 手部检测与关键点模型说明

本程序使用 OpenCV Zoo 维护的 MediaPipe 手部两阶段 ONNX 模型（轻量、CPU 实时推理、无需 OpenCV 依赖）。

## 所需文件清单

请确保以下两个文件位于 `models/` 目录下（文件名需完全一致，或在 `config.toml` 中修改路径）：

| 阶段 | 文件名 | 下载地址 |
| :--- | :--- | :--- |
| 1. 手掌检测 | `palm_detection_mediapipe_2023feb.onnx` | `https://huggingface.co/opencv/palm_detection_mediapipe/resolve/main/palm_detection_mediapipe_2023feb.onnx` |
| 2. 21 关键点 | `handpose_estimation_mediapipe_2023feb.onnx` | `https://huggingface.co/opencv/handpose_estimation_mediapipe/resolve/main/handpose_estimation_mediapipe_2023feb.onnx` |

## 一键下载

- **Windows (PowerShell)**：
  ```powershell
  .\scripts\download_models.ps1
  ```
- **Linux / macOS (Bash)**：
  ```bash
  chmod +x scripts/download_models.sh
  ./scripts/download_models.sh
  ```

## 输入输出张量规格

> 注：`src/detector.rs` 在加载模型时会自动识别 `NCHW` 与 `NHWC` 输入布局，并自动适配关键点输出为像素坐标 `[0, 224]` 或归一化坐标 `[0, 1]`。

### 1. `palm_detection_mediapipe_2023feb.onnx`
- **输入**：`float32`，形状 `[1, 192, 192, 3]` 或 `[1, 3, 192, 192]`，RGB 像素归一化至 `[0.0, 1.0]`（保持宽高比 letterbox 填充至 192×192）。
- **输出 1（回归）**：`float32`，形状 `[1, 2016, 18]`，对应 2016 个 BlazePalm SSD Anchor（`24×24×2 + 12×12×6`）的边界框与 7 个手掌基准点偏移。
- **输出 2（置信度）**：`float32`，形状 `[1, 2016, 1]`，经 Sigmoid 转为手掌存在概率。

### 2. `handpose_estimation_mediapipe_2023feb.onnx`
- **输入**：`float32`，形状 `[1, 224, 224, 3]` 或 `[1, 3, 224, 224]`，RGB 像素归一化至 `[0.0, 1.0]`（手部正方形 ROI 裁剪缩放）。
- **输出（关键点）**：`float32`，共 63 个元素（`21 × 3`，对应 MediaPipe 21 个手部关键点的 `x, y, z`）。
- **输出（置信度）**：`float32`，形状 `[1, 1]`，表示当前 ROI 中存在有效手部的概率。
