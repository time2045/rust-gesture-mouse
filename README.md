# Rust Gesture Mouse

基于 **Rust + ONNX Runtime (`ort`) + `nokhwa` + `enigo`** 实现的跨平台摄像头手势识别虚拟鼠标。  
零 OpenCV C++ 重型依赖，开箱即用，支持 GitHub Actions 全自动跨平台编译与发布。

## 手势操作说明

| 手势 | 动作 | 说明 |
| :--- | :--- | :--- |
| **食指单指伸直** | 移动光标 | 内置 **One-Euro Filter** 平滑与中央 **ROI Padding** 有效区映射 |
| **拇指 + 食指短捏合** | 左键单击 / 双击 | 短时间捏合并松开触发单击；连续两次短捏合自动判定为双击 |
| **拇指 + 食指持续捏合** | 按住左键拖拽 | 捏合超过 `drag_hold_ms`（默认 260ms）按住左键拖动，松开释放 |
| **拇指 + 中指捏合** | 右键单击 | 带冷却时间防误连触 |
| **食指 + 中指并拢上下移动** | 滚轮滚动 | 上下移动模拟鼠标垂直滚轮 |
| **五指张开保持 1.5 秒** | 暂停 / 恢复接管 | 安全开关，防止手势误操作导致鼠标失控 |

## 快速开始

### 1. 下载 ONNX 模型

- **Windows (PowerShell)**：
  ```powershell
  .\scripts\download_models.ps1
  ```
- **Linux / macOS**：
  ```bash
  chmod +x scripts/download_models.sh
  ./scripts/download_models.sh
  ```

### 2. 编译并运行

```bash
# 开启实时调试预览窗口（推荐首次使用时开启，观察 ROI 框与 21 关键点骨骼）
cargo run --release -- --preview

# 仅调试手势识别，不移动真实鼠标
cargo run --release -- --preview --dry-run

# 无界面后台低开销运行
cargo run --release
```

### 3. 自定义配置

直接编辑项目根目录的 `config.toml` 即可调整摄像头索引、镜像翻转、ROI 有效区比例、One-Euro Filter 平滑参数、防抖帧数与滚轮灵敏度。

## GitHub Actions 自动编译与发布

仓库地址：[https://github.com/time2045/rust-gesture-mouse](https://github.com/time2045/rust-gesture-mouse)

仓库已内置 `.github/workflows/build.yml`，每次构建都会自动生成带版本号的压缩包与 `SHA256SUMS.txt` 并发布到 [GitHub Releases](https://github.com/time2045/rust-gesture-mouse/releases)：
- **正式版本发布**：推送 `v*` 标签（如 `git tag v0.1.0 && git push origin v0.1.0`）或在 Actions 页面手动触发并填写 `release_version`；
- **主干自动构建发布**：推送到 `main` 分支会自动生成 `v<Cargo版本>-build.<构建号>` 预发布版本并上传到 Releases。
