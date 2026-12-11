$ErrorActionPreference = "Stop"

$ModelsDir = Join-Path $PSScriptRoot "..\models"
New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null

$Downloads = @(
    @{
        Name = "palm_detection_mediapipe_2023feb.onnx"
        Url  = "https://huggingface.co/opencv/palm_detection_mediapipe/resolve/main/palm_detection_mediapipe_2023feb.onnx"
    },
    @{
        Name = "handpose_estimation_mediapipe_2023feb.onnx"
        Url  = "https://huggingface.co/opencv/handpose_estimation_mediapipe/resolve/main/handpose_estimation_mediapipe_2023feb.onnx"
    }
)

foreach ($item in $Downloads) {
    $dest = Join-Path $ModelsDir $item.Name
    Write-Host "正在下载: $($item.Name) ..."
    Invoke-WebRequest -Uri $item.Url -OutFile $dest -UseBasicParsing
}

Write-Host "所有 ONNX 模型已下载完成: $ModelsDir"
