# Rust Gesture Mouse

基于 **Rust + `eframe`/`egui` + ONNX Runtime (`ort`) + `nokhwa` + `enigo`** 实现的跨平台摄像头手势识别虚拟鼠标。  
零 OpenCV C++ / WebView 重型依赖，双击即开轻量原生桌面界面，内置一键下载模型与实时参数热调节。

## 核心特性

- **原生轻量桌面 GUI**：Windows 下无黑框直启，实时显示镜像摄像头画面、中央 ROI 有效区框与 21 个手部关键点骨骼；
- **开箱即用**：首次启动若缺少 ONNX 模型，界面直接提供**「一键下载 ONNX 模型」**按钮与进度条；
- **实时热调参**：右侧面板可直接滑动调节 ROI 有效区比例、鼠标灵敏度、One-Euro 静止防抖/快速跟手参数、滚轮速度与镜像翻转，并一键保存至 `config.toml`；
- **清晰运行日志**：底部状态日志实时呈现摄像头、模型与手势状态，排障一目了然。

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

### 方式一：直接下载预编译版本（推荐）
前往 [GitHub Releases](https://github.com/time2045/rust-gesture-mouse/releases) 下载对应系统的压缩包，解压后**直接双击运行** `rust-gesture-mouse.exe`（或 Linux/macOS 对应二进制），首次打开在界面中点击「一键下载 ONNX 模型」即可使用。

### 方式二：从源码编译运行
```bash
# 默认打开桌面 GUI 界面
cargo run --release

# 干跑调试模式（不移动真实鼠标）
cargo run --release -- --dry-run

# 无界面纯后台运行
cargo run --release -- --headless
```

## GitHub Actions 自动编译与发布

仓库地址：[https://github.com/time2045/rust-gesture-mouse](https://github.com/time2045/rust-gesture-mouse)

仓库内置 `.github/workflows/build.yml`（支持同 commit 并发去重，避免重复构建），每次发布自动生成带版本号的三端压缩包与 `SHA256SUMS.txt` 并发布至 [GitHub Releases](https://github.com/time2045/rust-gesture-mouse/releases)。
