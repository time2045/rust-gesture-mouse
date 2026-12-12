#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod camera;
mod config;
mod cursor_overlay;
mod detector;
mod downloader;
mod gesture;
mod gui;
mod mouse;
mod system_ui;

use crate::camera::Webcam;
use crate::config::AppConfig;
use crate::detector::HandDetector;
use crate::gesture::{GestureProcessor, MouseAction};
use crate::mouse::MouseController;
use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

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

    /// 无界面纯后台模式运行（不打开 GUI 窗口）
    #[arg(long)]
    headless: bool,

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
    let config_path = resolve_resource_path(&cli.config);
    let mut cfg = AppConfig::load(&config_path)?;

    if let Some(cam_idx) = cli.camera {
        cfg.camera.index = cam_idx;
    }
    if let Some(palm_path) = cli.palm_model {
        cfg.models.palm_detection = palm_path.to_string_lossy().into_owned();
    } else {
        cfg.models.palm_detection = resolve_resource_path(std::path::Path::new(&cfg.models.palm_detection))
            .to_string_lossy()
            .into_owned();
    }
    if let Some(landmark_path) = cli.landmark_model {
        cfg.models.hand_landmark = landmark_path.to_string_lossy().into_owned();
    } else {
        cfg.models.hand_landmark = resolve_resource_path(std::path::Path::new(&cfg.models.hand_landmark))
            .to_string_lossy()
            .into_owned();
    }

    if cli.headless {
        run_headless(cfg, cli.dry_run)
    } else {
        gui::run_gui(cfg, config_path, cli.dry_run)
    }
}

/// 若相对路径在当前工作目录不存在，自动回退到可执行文件所在目录查找
fn resolve_resource_path(path: &std::path::Path) -> PathBuf {
    if path.is_absolute() || path.exists() {
        return path.to_path_buf();
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let candidate = exe_dir.join(path);
            if candidate.exists() {
                return candidate;
            }
        }
    }
    path.to_path_buf()
}

fn run_headless(cfg: AppConfig, dry_run: bool) -> Result<()> {
    let running = Arc::new(AtomicBool::new(true));
    {
        let running = Arc::clone(&running);
        ctrlc::set_handler(move || {
            running.store(false, Ordering::SeqCst);
        })?;
    }

    println!("=== Rust Gesture Mouse (Headless) 启动中 ===");
    let mut webcam = Webcam::open(&cfg.camera)?;
    let (cam_w, cam_h) = webcam.resolution();
    println!(
        "摄像头已就绪: {}x{} (镜像: {})",
        cam_w, cam_h, cfg.camera.flip_horizontal
    );

    let mut detector = HandDetector::new(&cfg.models)?;
    println!("ONNX 手部检测与 21 关键点模型加载完成。");

    let mut mouse = if dry_run {
        println!("已启用 --dry-run 模式：不会发送系统鼠标事件。");
        None
    } else {
        let m = MouseController::new(cfg.cursor.display_scope, cfg.gesture.swipe_preset)?;
        let b = m.bounds();
        println!("鼠标控制器已就绪，屏幕区域: ({}, {}) {}x{}", b.x, b.y, b.width, b.height);
        Some(m)
    };

    let mut processor = GestureProcessor::new(cfg.cursor.clone(), cfg.gesture.clone());
    println!("手势映射就绪，按 Ctrl+C 安全退出。");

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

        let now = std::time::Instant::now();
        let output = processor.update(detection.as_ref().map(|d| &d.landmarks), now);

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
    }

    if let Some(m) = mouse.as_mut() {
        m.release_all();
    }
    println!("=== Rust Gesture Mouse 已安全退出 ===");
    Ok(())
}
