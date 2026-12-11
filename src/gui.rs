use crate::camera::Webcam;
use crate::config::{AppConfig, CursorConfig};
use crate::detector::{HandDetection, HandDetector};
use crate::downloader::{download_missing_models, models_ready, DownloadProgress};
use crate::gesture::{GestureKind, GestureProcessor, MouseAction};
use crate::mouse::MouseController;
use anyhow::Result;
use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, RichText, Stroke, TextureHandle, Vec2};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// MediaPipe 21 手部关键点骨骼连接关系
const HAND_CONNECTIONS: &[(usize, usize)] = &[
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
];

#[derive(Clone)]
struct FrameSnapshot {
    seq: u64,
    width: usize,
    height: usize,
    rgb: Option<Vec<u8>>,
    hand: Option<HandDetection>,
    gesture: GestureKind,
    paused: bool,
    pause_progress: f32,
    fps: f32,
}

#[derive(Clone)]
struct RuntimeParams {
    flip_horizontal: bool,
    dry_run: bool,
    show_video: bool,
    cursor: CursorConfig,
    scroll_sensitivity: f32,
    scroll_invert: bool,
}

#[derive(Clone)]
enum DownloadState {
    Idle,
    Downloading(DownloadProgress),
    Error(String),
}

struct SharedState {
    latest: Option<FrameSnapshot>,
    params: RuntimeParams,
    pause_override: Option<bool>,
    worker_running: bool,
    logs: VecDeque<String>,
    download_state: DownloadState,
}

impl SharedState {
    fn push_log(&mut self, msg: impl Into<String>) {
        if self.logs.len() >= 50 {
            self.logs.pop_front();
        }
        self.logs.push_back(msg.into());
    }
}

pub fn run_gui(cfg: AppConfig, config_path: PathBuf, initial_dry_run: bool) -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Rust Gesture Mouse — 摄像头手势虚拟鼠标")
            .with_inner_size([1060.0, 680.0])
            .with_min_inner_size([820.0, 560.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Rust Gesture Mouse",
        options,
        Box::new(move |cc| {
            setup_chinese_font(&cc.egui_ctx);
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            Ok(Box::new(GestureMouseApp::new(
                cfg,
                config_path,
                initial_dry_run,
            )))
        }),
    )
    .map_err(|e| anyhow::anyhow!("启动 GUI 窗口失败: {e}"))
}

/// 尝试加载系统自带中文字体，避免打包大体积字体文件
fn setup_chinese_font(ctx: &egui::Context) {
    let candidates: &[&str] = if cfg!(target_os = "windows") {
        &[
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyh.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
        ]
    } else if cfg!(target_os = "macos") {
        &[
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
        ]
    } else {
        &[
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        ]
    };

    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            let mut fonts = egui::FontDefinitions::default();
            fonts.font_data.insert(
                "sys_cjk".to_owned(),
                egui::FontData::from_owned(bytes).into(),
            );
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .push("sys_cjk".to_owned());
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .push("sys_cjk".to_owned());
            ctx.set_fonts(fonts);
            break;
        }
    }
}

struct GestureMouseApp {
    cfg: AppConfig,
    config_path: PathBuf,
    dry_run: bool,
    show_video: bool,
    shared: Arc<Mutex<SharedState>>,
    stop_flag: Arc<AtomicBool>,
    worker_handle: Option<JoinHandle<()>>,
    video_texture: Option<TextureHandle>,
    last_uploaded_seq: u64,
    auto_started: bool,
}

impl GestureMouseApp {
    fn new(cfg: AppConfig, config_path: PathBuf, dry_run: bool) -> Self {
        let params = RuntimeParams {
            flip_horizontal: cfg.camera.flip_horizontal,
            dry_run,
            show_video: true,
            cursor: cfg.cursor.clone(),
            scroll_sensitivity: cfg.gesture.scroll_sensitivity,
            scroll_invert: cfg.gesture.scroll_invert,
        };

        let mut init_state = SharedState {
            latest: None,
            params,
            pause_override: None,
            worker_running: false,
            logs: VecDeque::new(),
            download_state: DownloadState::Idle,
        };

        if models_ready(&cfg.models) {
            init_state.push_log("已检测到 ONNX 模型，正在准备自动启动手势识别...");
        } else {
            init_state.push_log("未检测到 ONNX 模型，请点击界面中的「一键下载 ONNX 模型」按钮。");
        }

        Self {
            cfg,
            config_path,
            dry_run,
            show_video: true,
            shared: Arc::new(Mutex::new(init_state)),
            stop_flag: Arc::new(AtomicBool::new(false)),
            worker_handle: None,
            video_texture: None,
            last_uploaded_seq: 0,
            auto_started: false,
        }
    }

    fn start_worker(&mut self, ctx: &egui::Context) {
        if self.worker_handle.is_some() {
            return;
        }
        if !models_ready(&self.cfg.models) {
            if let Ok(mut s) = self.shared.lock() {
                s.push_log("[提示] 缺少 ONNX 模型文件，请先点击「一键下载 ONNX 模型」。");
            }
            return;
        }

        self.sync_params_to_shared();
        self.stop_flag.store(false, Ordering::SeqCst);

        let cfg = self.cfg.clone();
        let shared = Arc::clone(&self.shared);
        let stop_flag = Arc::clone(&self.stop_flag);
        let ctx_clone = ctx.clone();

        if let Ok(mut s) = shared.lock() {
            s.worker_running = true;
            s.push_log(format!(
                "正在启动摄像头 #{} 并加载 ONNX 模型...",
                cfg.camera.index
            ));
        }

        let handle = thread::spawn(move || {
            run_worker_loop(cfg, shared.clone(), stop_flag, ctx_clone.clone());
            if let Ok(mut s) = shared.lock() {
                s.worker_running = false;
                s.push_log("手势识别引擎已停止。");
            }
            ctx_clone.request_repaint();
        });

        self.worker_handle = Some(handle);
    }

    fn stop_worker(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.worker_handle.take() {
            let _ = handle.join();
        }
        if let Ok(mut s) = self.shared.lock() {
            s.worker_running = false;
        }
    }

    fn trigger_model_download(&mut self, ctx: &egui::Context) {
        let already_downloading = self
            .shared
            .lock()
            .map(|s| matches!(s.download_state, DownloadState::Downloading(_)))
            .unwrap_or(false);
        if already_downloading {
            return;
        }

        let models_cfg = self.cfg.models.clone();
        let shared = Arc::clone(&self.shared);
        let ctx_clone = ctx.clone();

        if let Ok(mut s) = shared.lock() {
            s.download_state = DownloadState::Downloading(DownloadProgress {
                current_file: "正在连接 HuggingFace...".to_string(),
                file_index: 0,
                total_files: 2,
                downloaded_bytes: 0,
                total_bytes: None,
            });
            s.push_log("开始下载 MediaPipe ONNX 模型（约 12MB）...");
        }

        thread::spawn(move || {
            let shared_cb = Arc::clone(&shared);
            let ctx_cb = ctx_clone.clone();
            let result = download_missing_models(&models_cfg, move |prog| {
                if let Ok(mut s) = shared_cb.lock() {
                    s.download_state = DownloadState::Downloading(prog);
                }
                ctx_cb.request_repaint();
            });

            if let Ok(mut s) = shared.lock() {
                match result {
                    Ok(()) => {
                        s.download_state = DownloadState::Idle;
                        s.push_log("ONNX 模型下载完成！现在可以点击「启动识别」。");
                    }
                    Err(err) => {
                        let msg = format!("{err:#}");
                        s.download_state = DownloadState::Error(msg.clone());
                        s.push_log(format!("[下载失败] {msg}"));
                    }
                }
            }
            ctx_clone.request_repaint();
        });
    }

    fn sync_params_to_shared(&self) {
        if let Ok(mut s) = self.shared.lock() {
            s.params = RuntimeParams {
                flip_horizontal: self.cfg.camera.flip_horizontal,
                dry_run: self.dry_run,
                show_video: self.show_video,
                cursor: self.cfg.cursor.clone(),
                scroll_sensitivity: self.cfg.gesture.scroll_sensitivity,
                scroll_invert: self.cfg.gesture.scroll_invert,
            };
        }
    }

    fn reap_finished_worker(&mut self) {
        if let Some(handle) = &self.worker_handle {
            if handle.is_finished() {
                if let Some(h) = self.worker_handle.take() {
                    let _ = h.join();
                }
            }
        }
    }
}

impl Drop for GestureMouseApp {
    fn drop(&mut self) {
        self.stop_worker();
    }
}

impl eframe::App for GestureMouseApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.reap_finished_worker();

        // 首次进入且模型齐全时自动启动
        if !self.auto_started {
            self.auto_started = true;
            if models_ready(&self.cfg.models) {
                self.start_worker(ctx);
            }
        }

        let (worker_running, latest, logs, download_state) = {
            let s = self.shared.lock().unwrap();
            (
                s.worker_running,
                s.latest.clone(),
                s.logs.clone(),
                s.download_state.clone(),
            )
        };

        let has_models = models_ready(&self.cfg.models);
        let is_paused = latest.as_ref().map(|l| l.paused).unwrap_or(false);
        let current_fps = latest.as_ref().map(|l| l.fps).unwrap_or(0.0);
        let current_gesture = latest
            .as_ref()
            .map(|l| l.gesture)
            .unwrap_or(GestureKind::None);

        // 上传最新帧到 GPU 纹理
        if self.show_video {
            if let Some(snap) = &latest {
                if snap.seq != self.last_uploaded_seq {
                    if let Some(rgb) = &snap.rgb {
                        let color_img =
                            ColorImage::from_rgb([snap.width, snap.height], rgb.as_slice());
                        match &mut self.video_texture {
                            Some(tex) => tex.set(color_img, egui::TextureOptions::LINEAR),
                            None => {
                                self.video_texture = Some(ctx.load_texture(
                                    "webcam_frame",
                                    color_img,
                                    egui::TextureOptions::LINEAR,
                                ));
                            }
                        }
                        self.last_uploaded_seq = snap.seq;
                    }
                }
            }
        }

        // 1. 顶部状态栏
        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Rust Gesture Mouse");
                ui.separator();

                let (badge_text, badge_color) = if !has_models {
                    ("● 缺少 ONNX 模型", Color32::from_rgb(255, 167, 38))
                } else if !worker_running {
                    ("● 已停止", Color32::from_rgb(158, 158, 158))
                } else if is_paused {
                    ("● 已暂停接管", Color32::from_rgb(255, 112, 67))
                } else if self.dry_run {
                    ("● 干跑调试中", Color32::from_rgb(66, 165, 245))
                } else {
                    ("● 正在接管鼠标", Color32::from_rgb(0, 230, 118))
                };

                ui.label(RichText::new(badge_text).color(badge_color).strong());

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(format!("FPS: {:.1}", current_fps));
                    ui.separator();
                    ui.label(format!("手势: {}", gesture_cn_label(current_gesture)));
                });
            });
        });

        // 2. 底部日志栏（告别黑框闪退，清晰展示每一步状态与错误）
        egui::TopBottomPanel::bottom("log_panel")
            .resizable(true)
            .default_height(115.0)
            .min_height(70.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.strong("运行日志");
                    if ui.small_button("清空").clicked() {
                        if let Ok(mut s) = self.shared.lock() {
                            s.logs.clear();
                        }
                    }
                });
                ui.separator();
                egui::ScrollArea::vertical()
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for line in &logs {
                            let color = if line.contains("失败") || line.contains("错误") {
                                Color32::from_rgb(255, 110, 110)
                            } else if line.contains("警告") || line.contains("提示") {
                                Color32::from_rgb(255, 200, 87)
                            } else {
                                Color32::from_rgb(210, 215, 220)
                            };
                            ui.label(RichText::new(line).color(color).monospace().size(12.0));
                        }
                    });
            });

        // 3. 右侧控制面板
        egui::SidePanel::right("control_panel")
            .resizable(false)
            .exact_width(300.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_space(4.0);
                    ui.heading("控制中心");
                    ui.add_space(6.0);

                    // 主启停按钮
                    ui.horizontal(|ui| {
                        if worker_running {
                            if ui
                                .add_sized(
                                    [134.0, 34.0],
                                    egui::Button::new(
                                        RichText::new("⏹ 停止识别").color(Color32::WHITE),
                                    )
                                    .fill(Color32::from_rgb(198, 40, 40)),
                                )
                                .clicked()
                            {
                                self.stop_worker();
                            }

                            let pause_label = if is_paused {
                                "▶ 恢复接管"
                            } else {
                                "⏸ 暂停接管"
                            };
                            if ui
                                .add_sized([134.0, 34.0], egui::Button::new(pause_label))
                                .clicked()
                            {
                                if let Ok(mut s) = self.shared.lock() {
                                    s.pause_override = Some(!is_paused);
                                }
                            }
                        } else {
                            let start_btn = ui.add_enabled(
                                has_models,
                                egui::Button::new(
                                    RichText::new("▶ 启动手势识别").color(Color32::BLACK),
                                )
                                .fill(Color32::from_rgb(0, 210, 110))
                                .min_size(Vec2::new(274.0, 36.0)),
                            );
                            if start_btn.clicked() {
                                self.start_worker(ctx);
                            }
                        }
                    });

                    ui.add_space(8.0);
                    ui.separator();

                    // 模型状态
                    ui.strong("ONNX 模型状态");
                    if has_models {
                        ui.label(
                            RichText::new("✓ 手掌检测与 21 关键点模型已就绪")
                                .color(Color32::from_rgb(0, 230, 118)),
                        );
                    } else {
                        ui.label(
                            RichText::new("✗ 未找到模型文件（首次运行需下载）")
                                .color(Color32::from_rgb(255, 167, 38)),
                        );
                        if let DownloadState::Downloading(prog) = &download_state {
                            ui.add(
                                egui::ProgressBar::new(prog.fraction())
                                    .text(format!(
                                        "{} ({:.1}%)",
                                        prog.current_file,
                                        prog.fraction() * 100.0
                                    ))
                                    .animate(true),
                            );
                        } else if ui.button("⬇ 一键下载 ONNX 模型").clicked() {
                            self.trigger_model_download(ctx);
                        }
                    }

                    ui.add_space(8.0);
                    ui.separator();

                    // 实时参数热调节
                    ui.strong("实时参数调节");
                    let mut changed = false;

                    ui.horizontal(|ui| {
                        ui.label("摄像头索引:");
                        ui.add_enabled(
                            !worker_running,
                            egui::DragValue::new(&mut self.cfg.camera.index).range(0..=8),
                        );
                    });

                    changed |= ui
                        .checkbox(&mut self.cfg.camera.flip_horizontal, "水平镜像翻转")
                        .changed();
                    changed |= ui
                        .checkbox(&mut self.dry_run, "干跑调试模式（不移动真实鼠标）")
                        .changed();
                    changed |= ui
                        .checkbox(&mut self.show_video, "显示实时摄像头画面")
                        .changed();

                    ui.add_space(4.0);
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.cfg.cursor.roi_ratio, 0.35..=0.95)
                                .text("有效区 ROI"),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.cfg.cursor.sensitivity, 0.5..=2.0)
                                .text("光标灵敏度"),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.cfg.cursor.filter_min_cutoff, 0.2..=4.0)
                                .text("静止防抖"),
                        )
                        .on_hover_text("One-Euro Filter min_cutoff：值越小，手静止时光标越稳")
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.cfg.cursor.filter_beta, 0.0..=0.15)
                                .text("快速跟手"),
                        )
                        .on_hover_text("One-Euro Filter beta：值越大，快速挥手延迟越低")
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.cfg.gesture.scroll_sensitivity, 5.0..=50.0)
                                .text("滚轮速度"),
                        )
                        .changed();
                    changed |= ui
                        .checkbox(&mut self.cfg.gesture.scroll_invert, "反转滚轮方向")
                        .changed();

                    if changed {
                        self.sync_params_to_shared();
                    }

                    ui.add_space(6.0);
                    if ui.button("💾 保存当前配置到 config.toml").clicked() {
                        match self.cfg.save(&self.config_path) {
                            Ok(()) => {
                                if let Ok(mut s) = self.shared.lock() {
                                    s.push_log(format!(
                                        "配置已保存到 {}",
                                        self.config_path.display()
                                    ));
                                }
                            }
                            Err(err) => {
                                if let Ok(mut s) = self.shared.lock() {
                                    s.push_log(format!("[保存失败] {err:#}"));
                                }
                            }
                        }
                    }

                    ui.add_space(10.0);
                    ui.separator();

                    // 手势速查表
                    ui.strong("手势操作速查");
                    ui.add_space(4.0);
                    egui::Grid::new("gesture_guide")
                        .striped(true)
                        .spacing([10.0, 4.0])
                        .show(ui, |ui| {
                            ui.label("☝ 食指伸直");
                            ui.label("移动鼠标光标");
                            ui.end_row();
                            ui.label("🤏 拇指+食指短捏");
                            ui.label("左键单击 / 双击");
                            ui.end_row();
                            ui.label("🤏 拇指+食指长捏");
                            ui.label("按住左键拖拽");
                            ui.end_row();
                            ui.label("👌 拇指+中指捏合");
                            ui.label("鼠标右键单击");
                            ui.end_row();
                            ui.label("✌ 食指+中指并拢");
                            ui.label("上下滚动滚轮");
                            ui.end_row();
                            ui.label("🖐 五指张开 1.5s");
                            ui.label("暂停 / 恢复接管");
                            ui.end_row();
                        });
                });
            });

        // 4. 中央实时预览画面区
        egui::CentralPanel::default().show(ctx, |ui| {
            if !has_models {
                ui.vertical_centered(|ui| {
                    ui.add_space(80.0);
                    ui.heading("欢迎使用 Rust Gesture Mouse");
                    ui.add_space(12.0);
                    ui.label("首次运行需要下载两个轻量级 MediaPipe ONNX 手部识别模型（总计约 12MB）。");
                    ui.add_space(16.0);

                    match &download_state {
                        DownloadState::Downloading(prog) => {
                            ui.add(
                                egui::ProgressBar::new(prog.fraction())
                                    .desired_width(360.0)
                                    .text(format!(
                                        "{} ({:.1}%)",
                                        prog.current_file,
                                        prog.fraction() * 100.0
                                    ))
                                    .animate(true),
                            );
                        }
                        DownloadState::Error(err) => {
                            ui.label(
                                RichText::new(format!("下载出错: {err}"))
                                    .color(Color32::from_rgb(255, 110, 110)),
                            );
                            ui.add_space(10.0);
                            if ui
                                .add_sized(
                                    [220.0, 40.0],
                                    egui::Button::new("🔄 重试一键下载 ONNX 模型"),
                                )
                                .clicked()
                            {
                                self.trigger_model_download(ctx);
                            }
                        }
                        DownloadState::Idle => {
                            if ui
                                .add_sized(
                                    [220.0, 42.0],
                                    egui::Button::new(
                                        RichText::new("⬇ 一键下载 ONNX 模型")
                                            .size(15.0)
                                            .color(Color32::BLACK),
                                    )
                                    .fill(Color32::from_rgb(0, 210, 110)),
                                )
                                .clicked()
                            {
                                self.trigger_model_download(ctx);
                            }
                        }
                    }
                });
                return;
            }

            if !worker_running {
                ui.vertical_centered(|ui| {
                    ui.add_space(110.0);
                    ui.heading("摄像头手势识别已就绪");
                    ui.add_space(10.0);
                    ui.label("点击右侧或下方按钮开启摄像头识别，将手置于绿色 ROI 框内即可流畅操控鼠标。");
                    ui.add_space(18.0);
                    if ui
                        .add_sized(
                            [200.0, 42.0],
                            egui::Button::new(
                                RichText::new("▶ 启动手势识别")
                                    .size(15.0)
                                    .color(Color32::BLACK),
                            )
                            .fill(Color32::from_rgb(0, 210, 110)),
                        )
                        .clicked()
                    {
                        self.start_worker(ctx);
                    }
                });
                return;
            }

            if !self.show_video {
                ui.vertical_centered(|ui| {
                    ui.add_space(120.0);
                    ui.heading("后台低功耗运行中");
                    ui.add_space(8.0);
                    ui.label(format!(
                        "当前状态: {} | 手势: {} | {:.1} FPS",
                        if is_paused { "已暂停" } else { "接管中" },
                        gesture_cn_label(current_gesture),
                        current_fps
                    ));
                    ui.label("可在右侧勾选「显示实时摄像头画面」重新开启预览。");
                });
                return;
            }

            if let Some(tex) = &self.video_texture {
                let avail = ui.available_size();
                let tex_size = tex.size_vec2();
                let scale = (avail.x / tex_size.x.max(1.0))
                    .min(avail.y / tex_size.y.max(1.0))
                    .max(0.1);
                let draw_size = tex_size * scale;

                let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
                let img_rect = Rect::from_center_size(rect.center(), draw_size);
                let painter = ui.painter();

                // 渲染镜像摄像头画面
                painter.image(
                    tex.id(),
                    img_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );

                // 绘制中央 ROI 有效区映射框
                let ratio = self.cfg.cursor.roi_ratio.clamp(0.30, 1.0);
                let margin = (1.0 - ratio) * 0.5;
                let roi_rect = Rect::from_min_max(
                    Pos2::new(
                        img_rect.min.x + img_rect.width() * margin,
                        img_rect.min.y + img_rect.height() * margin,
                    ),
                    Pos2::new(
                        img_rect.min.x + img_rect.width() * (1.0 - margin),
                        img_rect.min.y + img_rect.height() * (1.0 - margin),
                    ),
                );
                let roi_color = if is_paused {
                    Color32::from_rgb(255, 85, 51)
                } else {
                    Color32::from_rgb(0, 230, 118)
                };
                painter.rect_stroke(
                    roi_rect,
                    4.0,
                    Stroke::new(2.0, roi_color),
                    egui::StrokeKind::Inside,
                );

                // 绘制手部 ROI 框与 21 关键点骨骼
                if let Some(snap) = &latest {
                    if let Some(det) = &snap.hand {
                        let hand_rect = Rect::from_min_max(
                            Pos2::new(
                                img_rect.min.x + det.roi.x_min * img_rect.width(),
                                img_rect.min.y + det.roi.y_min * img_rect.height(),
                            ),
                            Pos2::new(
                                img_rect.min.x + det.roi.x_max * img_rect.width(),
                                img_rect.min.y + det.roi.y_max * img_rect.height(),
                            ),
                        );
                        painter.rect_stroke(
                            hand_rect,
                            2.0,
                            Stroke::new(1.5, Color32::from_rgb(255, 213, 79)),
                            egui::StrokeKind::Inside,
                        );

                        for &(a, b) in HAND_CONNECTIONS {
                            let pa = det.landmarks[a];
                            let pb = det.landmarks[b];
                            let p1 = Pos2::new(
                                img_rect.min.x + pa.x * img_rect.width(),
                                img_rect.min.y + pa.y * img_rect.height(),
                            );
                            let p2 = Pos2::new(
                                img_rect.min.x + pb.x * img_rect.width(),
                                img_rect.min.y + pb.y * img_rect.height(),
                            );
                            painter.line_segment(
                                [p1, p2],
                                Stroke::new(2.0, Color32::from_rgb(41, 182, 246)),
                            );
                        }

                        for (idx, p) in det.landmarks.iter().enumerate() {
                            let center = Pos2::new(
                                img_rect.min.x + p.x * img_rect.width(),
                                img_rect.min.y + p.y * img_rect.height(),
                            );
                            let color = match idx {
                                8 => Color32::from_rgb(0, 255, 136),
                                4 | 12 => Color32::from_rgb(255, 64, 129),
                                _ => Color32::from_rgb(255, 82, 82),
                            };
                            painter.circle_filled(center, 4.0, color);
                        }
                    }

                    // 顶部绘制五指张开暂停切换进度条
                    if snap.pause_progress > 0.01 {
                        let bar_rect = Rect::from_min_size(
                            img_rect.min,
                            Vec2::new(img_rect.width() * snap.pause_progress.clamp(0.0, 1.0), 7.0),
                        );
                        painter.rect_filled(bar_rect, 0.0, Color32::from_rgb(255, 179, 0));
                    }
                }
            } else {
                ui.vertical_centered(|ui| {
                    ui.add_space(120.0);
                    ui.spinner();
                    ui.add_space(8.0);
                    ui.label("正在初始化摄像头画面与 ONNX 推理引擎...");
                });
            }
        });

        // 运行中或下载中保持刷新
        if worker_running || matches!(download_state, DownloadState::Downloading(_)) {
            ctx.request_repaint_after(Duration::from_millis(16));
        }
    }
}

fn gesture_cn_label(kind: GestureKind) -> &'static str {
    match kind {
        GestureKind::None => "待机",
        GestureKind::Move => "食指移动",
        GestureKind::LeftPinch => "左键捏合/拖拽",
        GestureKind::RightPinch => "右键捏合",
        GestureKind::Scroll => "双指滚轮",
        GestureKind::OpenPalm => "五指张开(切换暂停)",
    }
}

fn run_worker_loop(
    cfg: AppConfig,
    shared: Arc<Mutex<SharedState>>,
    stop_flag: Arc<AtomicBool>,
    ctx: egui::Context,
) {
    let mut webcam = match Webcam::open(&cfg.camera) {
        Ok(c) => c,
        Err(err) => {
            if let Ok(mut s) = shared.lock() {
                s.push_log(format!("[错误] {err:#}"));
            }
            return;
        }
    };

    let (cam_w, cam_h) = webcam.resolution();
    if let Ok(mut s) = shared.lock() {
        s.push_log(format!("摄像头已就绪: {}x{}", cam_w, cam_h));
    }

    let mut detector = match HandDetector::new(&cfg.models) {
        Ok(d) => d,
        Err(err) => {
            if let Ok(mut s) = shared.lock() {
                s.push_log(format!("[错误] {err:#}"));
            }
            return;
        }
    };
    if let Ok(mut s) = shared.lock() {
        s.push_log("ONNX 模型加载完成，开始实时手势识别！");
    }

    let mut mouse = match MouseController::new() {
        Ok(m) => {
            let (sw, sh) = m.screen_size();
            if let Ok(mut s) = shared.lock() {
                s.push_log(format!("鼠标控制器已就绪，主屏分辨率: {}x{}", sw, sh));
            }
            Some(m)
        }
        Err(err) => {
            if let Ok(mut s) = shared.lock() {
                s.push_log(format!("[警告] 鼠标控制器初始化失败，将仅预览运行: {err:#}"));
            }
            None
        }
    };

    let mut processor = GestureProcessor::new(cfg.cursor.clone(), cfg.gesture.clone());
    let mut frame_seq: u64 = 0;
    let mut fps_frames: u32 = 0;
    let mut fps_timer = Instant::now();
    let mut current_fps = 0.0_f32;

    while !stop_flag.load(Ordering::SeqCst) {
        // 读取 UI 热更新参数与手动暂停请求
        let (params, pause_override) = {
            let mut s = shared.lock().unwrap();
            (s.params.clone(), s.pause_override.take())
        };

        webcam.set_flip_horizontal(params.flip_horizontal);
        processor.update_runtime_params(
            params.cursor,
            params.scroll_sensitivity,
            params.scroll_invert,
        );
        if let Some(target_pause) = pause_override {
            processor.set_paused(target_pause);
            if target_pause {
                if let Some(m) = mouse.as_mut() {
                    m.release_all();
                }
            }
            if let Ok(mut s) = shared.lock() {
                s.push_log(if target_pause {
                    "已手动暂停鼠标接管。"
                } else {
                    "已手动恢复鼠标接管。"
                });
            }
        }

        let frame = match webcam.capture_rgb() {
            Ok(f) => f,
            Err(err) => {
                if let Ok(mut s) = shared.lock() {
                    s.push_log(format!("[警告] 读帧失败: {err:#}"));
                }
                thread::sleep(Duration::from_millis(20));
                continue;
            }
        };

        let detection = match detector.detect(&frame) {
            Ok(d) => d,
            Err(err) => {
                if let Ok(mut s) = shared.lock() {
                    s.push_log(format!("[警告] ONNX 推理失败: {err:#}"));
                }
                None
            }
        };

        let now = Instant::now();
        let output = processor.update(detection.as_ref().map(|d| &d.landmarks), now);

        for action in &output.actions {
            if let MouseAction::TogglePause(paused) = action {
                if let Ok(mut s) = shared.lock() {
                    s.push_log(if *paused {
                        "[手势切换] 五指张开 1.5s -> 已暂停鼠标接管"
                    } else {
                        "[手势切换] 五指张开 1.5s -> 已恢复鼠标接管"
                    });
                }
            }
            if !params.dry_run {
                if let Some(m) = mouse.as_mut() {
                    if let Err(err) = m.execute(action) {
                        if let Ok(mut s) = shared.lock() {
                            s.push_log(format!("[警告] 鼠标执行失败: {err:#}"));
                        }
                    }
                }
            }
        }

        fps_frames += 1;
        let elapsed = fps_timer.elapsed().as_secs_f32();
        if elapsed >= 1.0 {
            current_fps = fps_frames as f32 / elapsed;
            fps_frames = 0;
            fps_timer = Instant::now();
        }

        frame_seq = frame_seq.wrapping_add(1);
        let fw = frame.width() as usize;
        let fh = frame.height() as usize;
        let rgb = if params.show_video {
            Some(frame.into_raw())
        } else {
            None
        };

        if let Ok(mut s) = shared.lock() {
            s.latest = Some(FrameSnapshot {
                seq: frame_seq,
                width: fw,
                height: fh,
                rgb,
                hand: detection,
                gesture: output.gesture,
                paused: output.paused,
                pause_progress: output.pause_progress,
                fps: current_fps,
            });
        }
        ctx.request_repaint();
    }

    if let Some(m) = mouse.as_mut() {
        m.release_all();
    }
}
