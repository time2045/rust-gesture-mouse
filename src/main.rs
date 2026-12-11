mod camera;
mod config;
mod detector;
mod gesture;
mod mouse;
mod preview;

use crate::camera::Webcam;
use crate::config::AppConfig;
use crate::detector::HandDetector;
use crate::gesture::{GestureProcessor, MouseAction};
use crate::mouse::MouseController;
use crate::preview::PreviewWindow;
use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Parser)]
#[command(
    name = "rust-gesture-mouse",
    version,
    about = "基于 Rust 与 ONNX Runtime 的摄像头手势识别虚拟鼠标"
)]
struct Cli {
    /// 配置文件路径
    #[arg(short, long, default_value = "config.toml")]
    config: PathBuf,

    /// 开启实时调试预览窗口（显示镜像画面、ROI 框与 21 关键点骨骼）
    #[arg(short, long)]
    preview: bool,

    /// 覆盖摄像头设备索引
    #[arg(long)]
    camera: Option<u32>,

    /// 覆盖手掌检测 ONNX 模型路径
    #[arg(long)]
    palm_model: Option<PathBuf>,

    /// 覆盖 21 关键点 ONNX 模型路径
    #[arg(long)]
    landmark_model: Option<PathBuf>,

    /// 仅运行识别与预览，不执行真实鼠标操作（干跑调试模式）
    #[arg(long)]
    dry_run: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut cfg = AppConfig::load(&cli.config)?;

    // 应用 CLI 参数覆盖
    if cli.preview {
        cfg.preview.enabled = true;
    }
    if let Some(cam_idx) = cli.camera {
        cfg.camera.index = cam_idx;
    }
    if let Some(palm_path) = cli.palm_model {
        cfg.models.palm_detection = palm_path.to_string_lossy().into_owned();
    }
    if let Some(landmark_path) = cli.landmark_model {
        cfg.models.hand_landmark = landmark_path.to_string_lossy().into_owned();
    }

    // 注册 Ctrl+C 优雅退出信号
    let running = Arc::new(AtomicBool::new(true));
    {
        let running = Arc::clone(&running);
        ctrlc::set_handler(move || {
            running.store(false, Ordering::SeqCst);
        })?;
    }

    println!("=== Rust Gesture Mouse 启动中 ===");
    let mut webcam = Webcam::open(&cfg.camera)?;
    let (cam_w, cam_h) = webcam.resolution();
    println!("摄像头已就绪: {}x{} (镜像: {})", cam_w, cam_h, cfg.camera.flip_horizontal);

    let mut detector = HandDetector::new(&cfg.models)?;
    println!("ONNX 手部检测与 21 关键点模型加载完成。");

    let mut mouse = if cli.dry_run {
        println!("已启用 --dry-run 模式：不会发送系统鼠标事件。");
        None
    } else {
        let m = MouseController::new()?;
        let (sw, sh) = m.screen_size();
        println!("鼠标控制器已就绪，主屏分辨率: {}x{}", sw, sh);
        Some(m)
    };

    let mut preview = if cfg.preview.enabled {
        println!("调试预览窗口已开启（按 ESC 或关闭窗口退出）。");
        Some(PreviewWindow::new(
            &cfg.preview.title,
            cam_w as usize,
            cam_h as usize,
        )?)
    } else {
        None
    };

    let mut processor = GestureProcessor::new(cfg.cursor.clone(), cfg.gesture.clone());
    println!("手势映射就绪：食指移动 | 拇指+食指单击/拖拽 | 拇指+中指右键 | 双指并拢滚轮 | 五指张开 1.5s 暂停/恢复");
    println!("按 Ctrl+C 安全退出。");

    let mut frame_count: u32 = 0;
    let mut fps_timer = Instant::now();
    let mut current_fps = 0.0_f32;

    while running.load(Ordering::SeqCst) {
        let frame = match webcam.capture_rgb() {
            Ok(f) => f,
            Err(err) => {
                eprintln!("[警告] 摄像头读帧失败: {err:#}");
                continue;
            }
        };

        let detection = match detector.detect(&frame) {
            Ok(d) => d,
            Err(err) => {
                eprintln!("[警告] ONNX 推理失败: {err:#}");
                None
            }
        };

        let now = Instant::now();
        let landmarks_ref = detection.as_ref().map(|d| &d.landmarks);
        let output = processor.update(landmarks_ref, now);

        for action in &output.actions {
            if let MouseAction::TogglePause(paused) = action {
                println!(
                    "[状态切换] 手势鼠标已{}",
                    if *paused { "暂停接管" } else { "恢复接管" }
                );
            }
            if let Some(m) = mouse.as_mut() {
                if let Err(err) = m.execute(action) {
                    eprintln!("[警告] 鼠标指令执行失败: {err:#}");
                }
            }
        }

        frame_count += 1;
        let elapsed = fps_timer.elapsed().as_secs_f32();
        if elapsed >= 1.0 {
            current_fps = frame_count as f32 / elapsed;
            frame_count = 0;
            fps_timer = Instant::now();
        }

        if let Some(win) = preview.as_mut() {
            let keep_open = win.render(
                &frame,
                cfg.cursor.roi_ratio,
                detection.as_ref(),
                &output,
                current_fps,
            )?;
            if !keep_open {
                break;
            }
        }
    }

    // 退出前确保释放所有按住的鼠标键
    if let Some(m) = mouse.as_mut() {
        m.release_all();
    }
    println!("=== Rust Gesture Mouse 已安全退出 ===");
    Ok(())
}
