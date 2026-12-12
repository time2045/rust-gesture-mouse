use crate::camera::{list_cameras, CameraDeviceInfo, Webcam};
use crate::config::{AppConfig, CursorConfig, CursorMode, DisplayScope, PowerProfile, SwipePreset};
use crate::cursor_overlay::{CursorOverlay, CursorVisualMode};
use crate::detector::{HandDetection, HandDetector};
use crate::downloader::{download_missing_models, models_ready, DownloadProgress};
use crate::gesture::{GestureKind, GestureProcessor, MouseAction};
use crate::mouse::MouseController;
use crate::system_ui::{
    generate_app_icon_rgba, is_autostart_enabled, poll_hotkey_toggled, set_autostart,
    show_main_window_native, GlobalPauseHotkey, SystemTray, TrayAction,
};
use anyhow::Result;
use eframe::egui::{
    self, Color32, ColorImage, CornerRadius, Margin, Pos2, Rect, RichText, Stroke, TextureHandle,
    Vec2,
};
use image::RgbImage;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// 现代深色主题色板
const BG_CANVAS: Color32 = Color32::from_rgb(13, 16, 23);
const BG_SIDEBAR: Color32 = Color32::from_rgb(18, 22, 31);
const BG_CARD: Color32 = Color32::from_rgb(26, 31, 44);
const BG_CONTROL: Color32 = Color32::from_rgb(35, 42, 58);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(44, 52, 72);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(236, 240, 248);
const TEXT_MUTED: Color32 = Color32::from_rgb(142, 152, 174);

const ACCENT_GREEN: Color32 = Color32::from_rgb(16, 185, 129);
const ACCENT_BLUE: Color32 = Color32::from_rgb(59, 130, 246);
const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 158, 11);
const ACCENT_RED: Color32 = Color32::from_rgb(239, 68, 68);
const ACCENT_CYAN: Color32 = Color32::from_rgb(56, 189, 248);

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
    cursor_frozen: bool,
    dragging: bool,
    pinch_ratio: Option<f32>,
    fps: f32,
}

#[derive(Clone)]
struct RuntimeParams {
    flip_horizontal: bool,
    dry_run: bool,
    show_video: bool,
    fancy_cursor: bool,
    power_profile: PowerProfile,
    cursor: CursorConfig,
    scroll_sensitivity: f32,
    scroll_invert: bool,
    pinch_enter_ratio: f32,
    pinch_exit_ratio: f32,
    swipe_preset: SwipePreset,
}

#[derive(Clone)]
enum DownloadState {
    Idle,
    Downloading(DownloadProgress),
    Error(String),
}

struct CalibrationSession {
    started_at: Instant,
    min_ratio: f32,
    max_ratio: f32,
    samples: u32,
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
        if self.logs.len() >= 60 {
            self.logs.pop_front();
        }
        self.logs.push_back(msg.into());
    }
}

pub fn run_gui(cfg: AppConfig, config_path: PathBuf, initial_dry_run: bool) -> Result<()> {
    let icon_data = egui::IconData {
        rgba: generate_app_icon_rgba(64),
        width: 64,
        height: 64,
    };

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Rust Gesture Mouse")
            .with_inner_size([1140.0, 740.0])
            .with_min_inner_size([900.0, 620.0])
            .with_icon(Arc::new(icon_data)),
        ..Default::default()
    };

    eframe::run_native(
        "Rust Gesture Mouse",
        options,
        Box::new(move |cc| {
            setup_chinese_font(&cc.egui_ctx);
            apply_modern_dark_theme(&cc.egui_ctx);
            Ok(Box::new(GestureMouseApp::new(
                cfg,
                config_path,
                initial_dry_run,
                cc.egui_ctx.clone(),
            )))
        }),
    )
    .map_err(|e| anyhow::anyhow!("启动 GUI 窗口失败: {e}"))
}

/// 定制现代深色主题与舒展间距（强制锁定 Dark，避免被系统浅色主题覆盖）
fn apply_modern_dark_theme(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    let mut style = (*ctx.style_of(egui::Theme::Dark)).clone();
    style.spacing.item_spacing = Vec2::new(10.0, 8.0);
    style.spacing.button_padding = Vec2::new(14.0, 8.0);
    style.spacing.slider_width = 148.0;
    style.spacing.interact_size.y = 26.0;

    let mut v = egui::Visuals::dark();
    v.panel_fill = BG_CANVAS;
    v.window_fill = BG_CARD;
    v.faint_bg_color = Color32::from_rgb(22, 26, 36);
    v.extreme_bg_color = Color32::from_rgb(10, 12, 18);
    v.override_text_color = Some(TEXT_PRIMARY);
    v.selection.bg_fill = ACCENT_BLUE;
    v.selection.stroke = Stroke::new(1.0, Color32::WHITE);

    v.widgets.noninteractive.bg_fill = BG_CARD;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_MUTED);
    v.widgets.noninteractive.corner_radius = CornerRadius::same(8);

    v.widgets.inactive.bg_fill = BG_CONTROL;
    v.widgets.inactive.weak_bg_fill = BG_CONTROL;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    v.widgets.inactive.corner_radius = CornerRadius::same(8);

    v.widgets.hovered.bg_fill = Color32::from_rgb(48, 57, 78);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(48, 57, 78);
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT_BLUE);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    v.widgets.hovered.corner_radius = CornerRadius::same(8);

    v.widgets.active.bg_fill = ACCENT_BLUE;
    v.widgets.active.weak_bg_fill = ACCENT_BLUE;
    v.widgets.active.bg_stroke = Stroke::new(1.0, Color32::WHITE);
    v.widgets.active.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    v.widgets.active.corner_radius = CornerRadius::same(8);

    style.visuals = v;
    ctx.set_style_of(egui::Theme::Dark, style.clone());
    ctx.set_style(style);
}

/// 加载系统自带中文字体作为 fallback，零额外打包体积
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
    show_log_drawer: bool,
    autostart: bool,
    allow_close: Arc<AtomicBool>,
    cameras: Vec<CameraDeviceInfo>,
    shared: Arc<Mutex<SharedState>>,
    stop_flag: Arc<AtomicBool>,
    app_alive: Arc<AtomicBool>,
    worker_handle: Option<JoinHandle<()>>,
    video_texture: Option<TextureHandle>,
    last_uploaded_seq: u64,
    auto_started: bool,
    calibration: Option<CalibrationSession>,
    _hotkey: Option<GlobalPauseHotkey>,
    tray: Option<SystemTray>,
}

impl GestureMouseApp {
    fn new(cfg: AppConfig, config_path: PathBuf, dry_run: bool, ctx: egui::Context) -> Self {
        let params = RuntimeParams {
            flip_horizontal: cfg.camera.flip_horizontal,
            dry_run,
            show_video: cfg.preview.enabled,
            fancy_cursor: cfg.preview.fancy_cursor,
            power_profile: cfg.system.power_profile,
            cursor: cfg.cursor.clone(),
            scroll_sensitivity: cfg.gesture.scroll_sensitivity,
            scroll_invert: cfg.gesture.scroll_invert,
            pinch_enter_ratio: cfg.gesture.pinch_enter_ratio,
            pinch_exit_ratio: cfg.gesture.pinch_exit_ratio,
            swipe_preset: cfg.gesture.swipe_preset,
        };

        let mut init_state = SharedState {
            latest: None,
            params,
            pause_override: None,
            worker_running: false,
            logs: VecDeque::new(),
            download_state: DownloadState::Idle,
        };

        let cameras = list_cameras();
        init_state.push_log(format!("已检测到 {} 个摄像头设备。", cameras.len()));

        let hotkey = match GlobalPauseHotkey::register() {
            Ok(hk) => {
                init_state.push_log("全局快捷键已注册：随时按 Ctrl+Alt+P 暂停/恢复鼠标接管。");
                Some(hk)
            }
            Err(err) => {
                init_state.push_log(format!("[提示] {err}"));
                None
            }
        };

        let tray = SystemTray::new().ok();
        let autostart = is_autostart_enabled();

        if models_ready(&cfg.models) {
            init_state.push_log("已检测到本地 ONNX 模型，正在自动启动摄像头识别...");
        } else {
            init_state.push_log("未检测到 ONNX 模型，请点击界面按钮一键下载（支持国内镜像）。");
        }

        let app_alive = Arc::new(AtomicBool::new(true));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let allow_close = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(Mutex::new(init_state));

        // 独立后台线程直接监听托盘菜单、托盘双击与全局快捷键（窗口隐藏时也能毫秒级响应）
        {
            let alive = Arc::clone(&app_alive);
            let stop_bg = Arc::clone(&stop_flag);
            let allow_close_bg = Arc::clone(&allow_close);
            let shared_bg = Arc::clone(&shared);
            let ctx_bg = ctx.clone();
            let hotkey_id = hotkey.as_ref().map(|h| h.id());
            let tray_poller = tray.as_ref().map(|t| t.poller());

            thread::spawn(move || {
                while alive.load(Ordering::Relaxed) {
                    if let Some(hk_id) = hotkey_id {
                        if poll_hotkey_toggled(hk_id) {
                            if let Ok(mut s) = shared_bg.lock() {
                                let cur_paused = s.latest.as_ref().map(|l| l.paused).unwrap_or(false);
                                s.pause_override = Some(!cur_paused);
                            }
                            ctx_bg.request_repaint();
                        }
                    }

                    if let Some(poller) = &tray_poller {
                        while let Some(action) = poller.poll_event() {
                            match action {
                                TrayAction::ShowWindow => {
                                    show_main_window_native("Rust Gesture Mouse");
                                    ctx_bg.send_viewport_cmd(egui::ViewportCommand::Visible(true));
                                    ctx_bg.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
                                    ctx_bg.send_viewport_cmd(egui::ViewportCommand::Focus);
                                    ctx_bg.request_repaint();
                                }
                                TrayAction::TogglePause => {
                                    if let Ok(mut s) = shared_bg.lock() {
                                        let cur_paused =
                                            s.latest.as_ref().map(|l| l.paused).unwrap_or(false);
                                        s.pause_override = Some(!cur_paused);
                                    }
                                    ctx_bg.request_repaint();
                                }
                                TrayAction::Quit => {
                                    allow_close_bg.store(true, Ordering::SeqCst);
                                    stop_bg.store(true, Ordering::SeqCst);
                                    alive.store(false, Ordering::SeqCst);
                                    thread::sleep(Duration::from_millis(120));
                                    std::process::exit(0);
                                }
                            }
                        }
                    }

                    thread::sleep(Duration::from_millis(50));
                }
            });
        }

        Self {
            cfg,
            config_path,
            dry_run,
            show_log_drawer: false,
            autostart,
            allow_close,
            cameras,
            shared,
            stop_flag,
            app_alive,
            worker_handle: None,
            video_texture: None,
            last_uploaded_seq: 0,
            auto_started: false,
            calibration: None,
            _hotkey: hotkey,
            tray,
        }
    }

    fn start_worker(&mut self, ctx: &egui::Context) {
        if self.worker_handle.is_some() {
            return;
        }
        if !models_ready(&self.cfg.models) {
            if let Ok(mut s) = self.shared.lock() {
                s.push_log("[提示] 缺少 ONNX 模型文件，请先下载模型。");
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
                "正在启动双线程流水线（摄像头 #{} + ONNX 推理）...",
                cfg.camera.index
            ));
        }

        let handle = thread::spawn(move || {
            run_worker_pipeline(cfg, shared.clone(), stop_flag, ctx_clone.clone());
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
                current_file: "正在连接下载镜像...".to_string(),
                file_index: 0,
                total_files: 2,
                downloaded_bytes: 0,
                total_bytes: None,
            });
            s.push_log("开始下载 MediaPipe ONNX 模型（优先国内镜像）...");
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
                        s.push_log("ONNX 模型下载完成！请点击「启动手势识别」。");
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
                show_video: self.cfg.preview.enabled,
                fancy_cursor: self.cfg.preview.fancy_cursor,
                power_profile: self.cfg.system.power_profile,
                cursor: self.cfg.cursor.clone(),
                scroll_sensitivity: self.cfg.gesture.scroll_sensitivity,
                scroll_invert: self.cfg.gesture.scroll_invert,
                pinch_enter_ratio: self.cfg.gesture.pinch_enter_ratio,
                pinch_exit_ratio: self.cfg.gesture.pinch_exit_ratio,
                swipe_preset: self.cfg.gesture.swipe_preset,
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

    fn tick_calibration(&mut self, pinch_ratio: Option<f32>) {
        let Some(cal) = self.calibration.as_mut() else {
            return;
        };
        if let Some(r) = pinch_ratio {
            cal.min_ratio = cal.min_ratio.min(r);
            cal.max_ratio = cal.max_ratio.max(r);
            cal.samples += 1;
        }
        if cal.started_at.elapsed() >= Duration::from_millis(2500) {
            let done = self.calibration.take().unwrap();
            if done.samples >= 6 && done.max_ratio - done.min_ratio > 0.12 {
                let enter = (done.min_ratio + (done.max_ratio - done.min_ratio) * 0.35)
                    .clamp(0.22, 0.50);
                let exit = (enter + 0.10).clamp(0.32, 0.62);
                self.cfg.gesture.pinch_enter_ratio = enter;
                self.cfg.gesture.pinch_exit_ratio = exit;
                self.sync_params_to_shared();
                if let Ok(mut s) = self.shared.lock() {
                    s.push_log(format!(
                        "一键校准完成：捏合触发={enter:.2}，松开阈值={exit:.2}（可点击保存配置）。"
                    ));
                }
            } else if let Ok(mut s) = self.shared.lock() {
                s.push_log("[提示] 校准未采集到明显张开与捏合动作，保持原阈值不变。");
            }
        }
    }
}

impl Drop for GestureMouseApp {
    fn drop(&mut self) {
        self.app_alive.store(false, Ordering::SeqCst);
        self.stop_worker();
    }
}

impl eframe::App for GestureMouseApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.reap_finished_worker();

        // 拦截窗口关闭按钮：仅当用户勾选了最小化到托盘时才隐藏，否则直接干净退出
        if ctx.input(|i| i.viewport().close_requested()) {
            if self.tray.is_some()
                && self.cfg.system.minimize_to_tray
                && !self.allow_close.load(Ordering::SeqCst)
            {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
                if let Ok(mut s) = self.shared.lock() {
                    s.push_log("已最小化到系统托盘后台运行（双击或右键托盘图标可秒速恢复/退出）。");
                }
            }
        }

        // 首次进入自动启动 & 按配置自动最小化到托盘
        if !self.auto_started {
            self.auto_started = true;
            if models_ready(&self.cfg.models) {
                self.start_worker(ctx);
            }
            if self.tray.is_some() && self.cfg.system.start_minimized {
                ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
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

        // 更新一键捏合校准采样
        self.tick_calibration(latest.as_ref().and_then(|l| l.pinch_ratio));

        let has_models = models_ready(&self.cfg.models);
        let is_paused = latest.as_ref().map(|l| l.paused).unwrap_or(false);
        let current_fps = latest.as_ref().map(|l| l.fps).unwrap_or(0.0);
        let current_gesture = latest
            .as_ref()
            .map(|l| l.gesture)
            .unwrap_or(GestureKind::None);

        // 上传最新摄像头帧到纹理
        if self.cfg.preview.enabled {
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

        // 1. 顶部极简导航栏
        egui::TopBottomPanel::top("header_bar")
            .frame(
                egui::Frame::new()
                    .fill(BG_SIDEBAR)
                    .inner_margin(Margin::symmetric(18, 12))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Rust Gesture Mouse")
                            .size(17.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    draw_pill(
                        ui,
                        concat!("v", env!("CARGO_PKG_VERSION")),
                        TEXT_MUTED,
                        BG_CONTROL,
                    );
                    draw_pill(
                        ui,
                        match self.cfg.cursor.mode {
                            CursorMode::Absolute => "绝对映射",
                            CursorMode::Relative => "触控板模式",
                        },
                        ACCENT_BLUE,
                        BG_CARD,
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (status_text, status_color) = if !has_models {
                            ("缺少模型", ACCENT_AMBER)
                        } else if !worker_running {
                            ("已停止", TEXT_MUTED)
                        } else if is_paused {
                            ("已暂停接管", ACCENT_AMBER)
                        } else if self.dry_run {
                            ("干跑调试", ACCENT_BLUE)
                        } else {
                            ("正在接管鼠标", ACCENT_GREEN)
                        };

                        draw_status_pill(ui, status_text, status_color);
                        ui.add_space(6.0);
                        draw_pill(
                            ui,
                            &format!("{:.1} FPS", current_fps),
                            TEXT_PRIMARY,
                            BG_CARD,
                        );
                        ui.add_space(4.0);
                        draw_pill(
                            ui,
                            gesture_cn_label(current_gesture),
                            ACCENT_CYAN,
                            BG_CARD,
                        );
                    });
                });
            });

        // 2. 底部极简单行状态条 + 可折叠日志抽屉
        egui::TopBottomPanel::bottom("status_footer")
            .frame(
                egui::Frame::new()
                    .fill(BG_SIDEBAR)
                    .inner_margin(Margin::symmetric(16, 8))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let last_msg = logs.back().map(|s| s.as_str()).unwrap_or("就绪");
                    ui.label(RichText::new(last_msg).size(12.5).color(log_color(last_msg)));

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let toggle_text = if self.show_log_drawer {
                            "收起日志"
                        } else {
                            "查看日志"
                        };
                        if ui.small_button(toggle_text).clicked() {
                            self.show_log_drawer = !self.show_log_drawer;
                        }
                        if self.show_log_drawer && ui.small_button("清空").clicked() {
                            if let Ok(mut s) = self.shared.lock() {
                                s.logs.clear();
                            }
                        }
                    });
                });

                if self.show_log_drawer {
                    ui.add_space(6.0);
                    egui::Frame::new()
                        .fill(BG_CANVAS)
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::same(10))
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                        .show(ui, |ui| {
                            egui::ScrollArea::vertical()
                                .max_height(120.0)
                                .stick_to_bottom(true)
                                .show(ui, |ui| {
                                    for line in &logs {
                                        ui.label(
                                            RichText::new(line)
                                                .size(12.0)
                                                .monospace()
                                                .color(log_color(line)),
                                        );
                                    }
                                });
                        });
                }
            });

        // 3. 右侧卡片式控制栏
        egui::SidePanel::right("control_sidebar")
            .resizable(false)
            .exact_width(340.0)
            .frame(
                egui::Frame::new()
                    .fill(BG_SIDEBAR)
                    .inner_margin(Margin::same(14))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    // 卡片 1：运行与系统控制
                    card_frame().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        section_title(ui, "运行控制");
                        ui.add_space(6.0);

                        if worker_running {
                            ui.columns(2, |cols| {
                                let stop_btn = egui::Button::new(
                                    RichText::new("停止识别")
                                        .color(Color32::WHITE)
                                        .strong(),
                                )
                                .fill(ACCENT_RED)
                                .corner_radius(CornerRadius::same(8))
                                .min_size(Vec2::new(cols[0].available_width(), 36.0));
                                if cols[0].add(stop_btn).clicked() {
                                    self.stop_worker();
                                }

                                let (p_text, p_fill) = if is_paused {
                                    ("恢复接管", ACCENT_GREEN)
                                } else {
                                    ("暂停接管", BG_CONTROL)
                                };
                                let pause_btn = egui::Button::new(
                                    RichText::new(p_text).color(Color32::WHITE).strong(),
                                )
                                .fill(p_fill)
                                .corner_radius(CornerRadius::same(8))
                                .min_size(Vec2::new(cols[1].available_width(), 36.0));
                                if cols[1].add(pause_btn).clicked() {
                                    if let Ok(mut s) = self.shared.lock() {
                                        s.pause_override = Some(!is_paused);
                                    }
                                }
                            });
                        } else {
                            let start_btn = egui::Button::new(
                                RichText::new("启动手势识别")
                                    .size(14.0)
                                    .color(Color32::WHITE)
                                    .strong(),
                            )
                            .fill(if has_models {
                                ACCENT_GREEN
                            } else {
                                Color32::from_rgb(45, 55, 72)
                            })
                            .corner_radius(CornerRadius::same(8))
                            .min_size(Vec2::new(ui.available_width(), 38.0));

                            if ui.add_enabled(has_models, start_btn).clicked() {
                                self.start_worker(ctx);
                            }
                        }

                        ui.add_space(6.0);
                        let mut changed = false;

                        // 摄像头下拉框
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("摄像头").color(TEXT_MUTED));
                            let current_cam_name = self
                                .cameras
                                .iter()
                                .find(|c| c.index == self.cfg.camera.index)
                                .map(|c| c.name.clone())
                                .unwrap_or_else(|| "默认摄像头".to_string());

                            ui.add_enabled_ui(!worker_running, |ui| {
                                egui::ComboBox::from_id_salt("camera_selector")
                                    .width(176.0)
                                    .selected_text(current_cam_name)
                                    .show_ui(ui, |ui| {
                                        for cam in &self.cameras {
                                            ui.selectable_value(
                                                &mut self.cfg.camera.index,
                                                cam.index,
                                                format!("#{} {}", cam.index, cam.name),
                                            );
                                        }
                                    });
                                if ui.small_button("刷新").clicked() {
                                    self.cameras = list_cameras();
                                }
                            });
                        });

                        // 性能档位
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("性能档位").color(TEXT_MUTED));
                            let label = match self.cfg.system.power_profile {
                                PowerProfile::Eco => "节能 (~15 FPS)",
                                PowerProfile::Balanced => "平衡 (~30 FPS)",
                                PowerProfile::Max => "极速 (不限速)",
                            };
                            egui::ComboBox::from_id_salt("power_profile")
                                .width(190.0)
                                .selected_text(label)
                                .show_ui(ui, |ui| {
                                    changed |= ui
                                        .selectable_value(
                                            &mut self.cfg.system.power_profile,
                                            PowerProfile::Eco,
                                            "节能 (~15 FPS)",
                                        )
                                        .changed();
                                    changed |= ui
                                        .selectable_value(
                                            &mut self.cfg.system.power_profile,
                                            PowerProfile::Balanced,
                                            "平衡 (~30 FPS)",
                                        )
                                        .changed();
                                    changed |= ui
                                        .selectable_value(
                                            &mut self.cfg.system.power_profile,
                                            PowerProfile::Max,
                                            "极速 (不限速)",
                                        )
                                        .changed();
                                });
                        });

                        changed |= ui
                            .checkbox(&mut self.cfg.camera.flip_horizontal, "水平镜像画面")
                            .changed();
                        changed |= ui
                            .checkbox(&mut self.dry_run, "干跑调试（仅识别不移动鼠标）")
                            .changed();
                        changed |= ui
                            .checkbox(&mut self.cfg.preview.enabled, "渲染实时摄像头画面")
                            .changed();
                        changed |= ui
                            .checkbox(&mut self.cfg.preview.fancy_cursor, "炫酷发光手势光标光环")
                            .changed();

                        if self.tray.is_some() {
                            ui.checkbox(
                                &mut self.cfg.system.minimize_to_tray,
                                "关闭窗口时最小化到系统托盘",
                            );
                            ui.checkbox(
                                &mut self.cfg.system.start_minimized,
                                "启动时自动最小化到托盘",
                            );
                        }

                        #[cfg(target_os = "windows")]
                        if ui.checkbox(&mut self.autostart, "Windows 开机自动启动").changed() {
                            match set_autostart(self.autostart) {
                                Ok(()) => {
                                    if let Ok(mut s) = self.shared.lock() {
                                        s.push_log(if self.autostart {
                                            "已开启 Windows 开机自动启动。"
                                        } else {
                                            "已关闭 Windows 开机自动启动。"
                                        });
                                    }
                                }
                                Err(err) => {
                                    self.autostart = !self.autostart;
                                    if let Ok(mut s) = self.shared.lock() {
                                        s.push_log(format!("[错误] {err}"));
                                    }
                                }
                            }
                        }

                        if changed {
                            self.sync_params_to_shared();
                        }
                    });

                    ui.add_space(10.0);

                    // 卡片 2：模式与手感调优
                    card_frame().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        section_title(ui, "模式与手感调优");
                        ui.add_space(6.0);

                        let mut changed = false;

                        // 绝对 / 相对触控板模式切换
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("移动模式").color(TEXT_MUTED));
                            changed |= ui
                                .selectable_value(
                                    &mut self.cfg.cursor.mode,
                                    CursorMode::Absolute,
                                    "绝对映射",
                                )
                                .changed();
                            changed |= ui
                                .selectable_value(
                                    &mut self.cfg.cursor.mode,
                                    CursorMode::Relative,
                                    "空中触控板",
                                )
                                .changed();
                        });

                        // 多显示器范围
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("映射屏幕").color(TEXT_MUTED));
                            changed |= ui
                                .selectable_value(
                                    &mut self.cfg.cursor.display_scope,
                                    DisplayScope::Primary,
                                    "主显示器",
                                )
                                .changed();
                            changed |= ui
                                .selectable_value(
                                    &mut self.cfg.cursor.display_scope,
                                    DisplayScope::AllDisplays,
                                    "全部多屏",
                                )
                                .changed();
                        });

                        // 三指左右挥动快捷手势预设
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("三指挥动").color(TEXT_MUTED));
                            let swipe_label = match self.cfg.gesture.swipe_preset {
                                SwipePreset::Browser => "浏览器前进/后退",
                                SwipePreset::Presentation => "PPT/图片翻页",
                                SwipePreset::WindowSwitch => "Alt+Tab 切窗口",
                                SwipePreset::Disabled => "关闭",
                            };
                            egui::ComboBox::from_id_salt("swipe_preset")
                                .width(190.0)
                                .selected_text(swipe_label)
                                .show_ui(ui, |ui| {
                                    changed |= ui
                                        .selectable_value(
                                            &mut self.cfg.gesture.swipe_preset,
                                            SwipePreset::Browser,
                                            "浏览器前进/后退",
                                        )
                                        .changed();
                                    changed |= ui
                                        .selectable_value(
                                            &mut self.cfg.gesture.swipe_preset,
                                            SwipePreset::Presentation,
                                            "PPT/图片翻页",
                                        )
                                        .changed();
                                    changed |= ui
                                        .selectable_value(
                                            &mut self.cfg.gesture.swipe_preset,
                                            SwipePreset::WindowSwitch,
                                            "Alt+Tab 切窗口",
                                        )
                                        .changed();
                                    changed |= ui
                                        .selectable_value(
                                            &mut self.cfg.gesture.swipe_preset,
                                            SwipePreset::Disabled,
                                            "关闭",
                                        )
                                        .changed();
                                });
                        });

                        ui.add_space(4.0);
                        match self.cfg.cursor.mode {
                            CursorMode::Absolute => {
                                changed |= slider_row(
                                    ui,
                                    "有效区 ROI",
                                    &mut self.cfg.cursor.roi_ratio,
                                    0.35..=0.95,
                                    "中央映射比例：越小手臂移动越轻松",
                                );
                                changed |= slider_row(
                                    ui,
                                    "光标灵敏度",
                                    &mut self.cfg.cursor.sensitivity,
                                    0.5..=2.0,
                                    "以屏幕中心为基准的速度倍率",
                                );
                            }
                            CursorMode::Relative => {
                                changed |= slider_row(
                                    ui,
                                    "触控板速度",
                                    &mut self.cfg.cursor.relative_speed,
                                    0.8..=5.0,
                                    "相对位移基础速度倍率",
                                );
                                changed |= slider_row(
                                    ui,
                                    "快速加速比",
                                    &mut self.cfg.cursor.relative_accel,
                                    0.0..=3.5,
                                    "非线性加速：慢移精准微调、快挥跨屏",
                                );
                            }
                        }

                        changed |= slider_row(
                            ui,
                            "静止防抖",
                            &mut self.cfg.cursor.filter_min_cutoff,
                            0.15..=2.5,
                            "One-Euro Filter min_cutoff：越小静止越稳（推荐 0.4~0.7）",
                        );
                        changed |= slider_row(
                            ui,
                            "快速跟手",
                            &mut self.cfg.cursor.filter_beta,
                            0.0..=15.0,
                            "One-Euro Filter beta：越大快速挥手延迟越低，过大容易抖动（推荐 3.0~6.0）",
                        );
                        if slider_row(
                            ui,
                            "捏合触发线",
                            &mut self.cfg.gesture.pinch_enter_ratio,
                            0.25..=0.65,
                            "拇指与食指靠近到此比例即触发点击，越大越容易点中（推荐 0.45）",
                        ) {
                            self.cfg.gesture.pinch_exit_ratio =
                                (self.cfg.gesture.pinch_enter_ratio + 0.13).clamp(0.35, 0.78);
                            changed = true;
                        }
                        changed |= slider_row(
                            ui,
                            "滚轮速度",
                            &mut self.cfg.gesture.scroll_sensitivity,
                            5.0..=50.0,
                            "双指并拢上下滑动的滚轮倍率",
                        );
                        changed |= ui
                            .checkbox(&mut self.cfg.gesture.scroll_invert, "反转滚轮方向")
                            .changed();

                        if changed {
                            self.sync_params_to_shared();
                        }

                        ui.add_space(6.0);
                        // 一键捏合校准向导按钮
                        if let Some(cal) = &self.calibration {
                            let prog =
                                (cal.started_at.elapsed().as_secs_f32() / 2.5).clamp(0.0, 1.0);
                            ui.add(
                                egui::ProgressBar::new(prog)
                                    .desired_height(26.0)
                                    .corner_radius(CornerRadius::same(8))
                                    .text("校准中：请先张开手再捏合食指与拇指")
                                    .animate(true),
                            );
                        } else {
                            ui.columns(2, |cols| {
                                let cal_btn = egui::Button::new("一键校准捏合")
                                    .corner_radius(CornerRadius::same(8))
                                    .min_size(Vec2::new(cols[0].available_width(), 32.0));
                                if cols[0]
                                    .add_enabled(worker_running, cal_btn)
                                    .on_hover_text("2.5 秒自动采样你的张手与捏合手型，自动优化点击阈值")
                                    .clicked()
                                {
                                    self.calibration = Some(CalibrationSession {
                                        started_at: Instant::now(),
                                        min_ratio: f32::INFINITY,
                                        max_ratio: 0.0,
                                        samples: 0,
                                    });
                                    if let Ok(mut s) = self.shared.lock() {
                                        s.push_log("开始 2.5 秒捏合校准：请对着镜头自然张开再捏合一次。");
                                    }
                                }

                                let save_btn = egui::Button::new("保存配置")
                                    .corner_radius(CornerRadius::same(8))
                                    .min_size(Vec2::new(cols[1].available_width(), 32.0));
                                if cols[1].add(save_btn).clicked() {
                                    match self.cfg.save(&self.config_path) {
                                        Ok(()) => {
                                            if let Ok(mut s) = self.shared.lock() {
                                                s.push_log(format!(
                                                    "配置已保存至 {}",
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
                            });
                        }
                    });

                    ui.add_space(10.0);

                    // 卡片 3：手势速查
                    card_frame().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        section_title(ui, "手势速查");
                        ui.add_space(6.0);

                        let items = [
                            ("食指自然指向", "移动光标", ACCENT_GREEN),
                            ("拇指+食指短捏", "左键单击 / 双击", ACCENT_BLUE),
                            ("拇指+食指长捏", "按住左键拖拽", ACCENT_BLUE),
                            ("拇指+中指捏合", "鼠标右键单击", ACCENT_CYAN),
                            ("食指+中指并拢", "上下滚动滚轮", ACCENT_CYAN),
                            ("三指左右挥动", "快捷前进 / 翻页", ACCENT_BLUE),
                            ("五指张开 1.5s", "暂停 / 恢复接管", ACCENT_AMBER),
                            ("Ctrl + Alt + P", "全局快捷暂停/恢复", ACCENT_AMBER),
                        ];
                        for (gesture_name, desc, color) in items {
                            ui.horizontal(|ui| {
                                draw_pill(ui, gesture_name, color, BG_CANVAS);
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.label(RichText::new(desc).size(12.5).color(TEXT_MUTED));
                                    },
                                );
                            });
                        }
                    });
                });
            });

        // 4. 中央主舞台
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG_CANVAS).inner_margin(Margin::same(16)))
            .show(ctx, |ui| {
                if !has_models {
                    render_missing_model_stage(ui, &download_state, || {
                        self.trigger_model_download(ctx);
                    });
                    return;
                }

                if !worker_running {
                    render_idle_stage(ui, || {
                        self.start_worker(ctx);
                    });
                    return;
                }

                if !self.cfg.preview.enabled {
                    render_headless_preview_stage(ui, is_paused, current_gesture, current_fps);
                    return;
                }

                render_video_stage(
                    ui,
                    self.video_texture.as_ref(),
                    self.cfg.cursor.mode,
                    self.cfg.cursor.roi_ratio,
                    self.cfg.gesture.pinch_enter_ratio,
                    latest.as_ref(),
                    is_paused,
                    current_gesture,
                    current_fps,
                );
            });

        if worker_running
            || self.calibration.is_some()
            || matches!(download_state, DownloadState::Downloading(_))
        {
            ctx.request_repaint_after(Duration::from_millis(16));
        }
    }
}

fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(BG_CARD)
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::same(14))
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
}

fn section_title(ui: &mut egui::Ui, title: &str) {
    ui.label(
        RichText::new(title)
            .size(13.5)
            .strong()
            .color(TEXT_PRIMARY),
    );
}

fn slider_row(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    hint: &str,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(12.5).color(TEXT_MUTED))
            .on_hover_text(hint);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let resp = ui
                .add(egui::Slider::new(value, range).show_value(true))
                .on_hover_text(hint);
            changed = resp.changed();
        });
    });
    changed
}

fn draw_pill(ui: &mut egui::Ui, text: &str, text_color: Color32, bg: Color32) {
    egui::Frame::new()
        .fill(bg)
        .corner_radius(CornerRadius::same(99))
        .inner_margin(Margin::symmetric(9, 3))
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(11.5).color(text_color).strong());
        });
}

fn draw_status_pill(ui: &mut egui::Ui, text: &str, dot_color: Color32) {
    egui::Frame::new()
        .fill(BG_CARD)
        .corner_radius(CornerRadius::same(99))
        .inner_margin(Margin::symmetric(10, 4))
        .stroke(Stroke::new(1.0, dot_color.linear_multiply(0.5)))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
                let p = ui.painter();
                p.circle_filled(rect.center(), 5.0, dot_color.linear_multiply(0.3));
                p.circle_filled(rect.center(), 3.2, dot_color);
                ui.label(RichText::new(text).size(12.0).color(TEXT_PRIMARY).strong());
            });
        });
}

fn render_missing_model_stage(
    ui: &mut egui::Ui,
    download_state: &DownloadState,
    mut on_download: impl FnMut(),
) {
    ui.centered_and_justified(|ui| {
        card_frame()
            .inner_margin(Margin::same(28))
            .show(ui, |ui| {
                ui.set_max_width(440.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("缺少 ONNX 手部识别模型")
                            .size(20.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new(
                            "未在 models/ 目录中找到模型文件。点击下方按钮自动下载（约 12MB，优先使用国内高速镜像）。",
                        )
                        .color(TEXT_MUTED),
                    );
                    ui.add_space(20.0);

                    match download_state {
                        DownloadState::Downloading(prog) => {
                            ui.add(
                                egui::ProgressBar::new(prog.fraction())
                                    .desired_width(340.0)
                                    .desired_height(24.0)
                                    .corner_radius(CornerRadius::same(8))
                                    .text(format!(
                                        "{}  {:.1}%",
                                        prog.current_file,
                                        prog.fraction() * 100.0
                                    ))
                                    .animate(true),
                            );
                        }
                        DownloadState::Error(err) => {
                            ui.label(RichText::new(format!("下载出错: {err}")).color(ACCENT_RED));
                            ui.add_space(12.0);
                            let btn = egui::Button::new(
                                RichText::new("重试下载 ONNX 模型")
                                    .size(14.0)
                                    .color(Color32::WHITE)
                                    .strong(),
                            )
                            .fill(ACCENT_BLUE)
                            .corner_radius(CornerRadius::same(8))
                            .min_size(Vec2::new(220.0, 40.0));
                            if ui.add(btn).clicked() {
                                on_download();
                            }
                        }
                        DownloadState::Idle => {
                            let btn = egui::Button::new(
                                RichText::new("一键下载 ONNX 模型")
                                    .size(14.5)
                                    .color(Color32::WHITE)
                                    .strong(),
                            )
                            .fill(ACCENT_GREEN)
                            .corner_radius(CornerRadius::same(8))
                            .min_size(Vec2::new(220.0, 42.0));
                            if ui.add(btn).clicked() {
                                on_download();
                            }
                        }
                    }
                });
            });
    });
}

fn render_idle_stage(ui: &mut egui::Ui, mut on_start: impl FnMut()) {
    ui.centered_and_justified(|ui| {
        card_frame()
            .inner_margin(Margin::same(28))
            .show(ui, |ui| {
                ui.set_max_width(420.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("手势虚拟鼠标已就绪")
                            .size(20.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new("点击下方按钮启动摄像头识别，支持绝对映射与空中触控板双模式。")
                            .color(TEXT_MUTED),
                    );
                    ui.add_space(18.0);
                    let btn = egui::Button::new(
                        RichText::new("启动手势识别")
                            .size(14.5)
                            .color(Color32::WHITE)
                            .strong(),
                    )
                    .fill(ACCENT_GREEN)
                    .corner_radius(CornerRadius::same(8))
                    .min_size(Vec2::new(200.0, 42.0));
                    if ui.add(btn).clicked() {
                        on_start();
                    }
                });
            });
    });
}

fn render_headless_preview_stage(
    ui: &mut egui::Ui,
    is_paused: bool,
    gesture: GestureKind,
    fps: f32,
) {
    ui.centered_and_justified(|ui| {
        card_frame()
            .inner_margin(Margin::same(28))
            .show(ui, |ui| {
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("低功耗后台运行中")
                            .size(19.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new(format!(
                            "状态: {}   |   手势: {}   |   {:.1} FPS",
                            if is_paused { "已暂停" } else { "接管中" },
                            gesture_cn_label(gesture),
                            fps
                        ))
                        .color(ACCENT_CYAN),
                    );
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new("可在右侧勾选「渲染实时摄像头画面」重新开启画面预览。")
                            .color(TEXT_MUTED),
                    );
                });
            });
    });
}

#[allow(clippy::too_many_arguments)]
fn render_video_stage(
    ui: &mut egui::Ui,
    texture: Option<&TextureHandle>,
    cursor_mode: CursorMode,
    roi_ratio: f32,
    pinch_threshold: f32,
    latest: Option<&FrameSnapshot>,
    is_paused: bool,
    gesture: GestureKind,
    fps: f32,
) {
    let container = egui::Frame::new()
        .fill(Color32::from_rgb(10, 12, 18))
        .corner_radius(CornerRadius::same(14))
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .inner_margin(Margin::same(8));

    container.show(ui, |ui| {
        let Some(tex) = texture else {
            ui.centered_and_justified(|ui| {
                ui.vertical_centered(|ui| {
                    ui.spinner();
                    ui.add_space(10.0);
                    ui.label(RichText::new("正在开启摄像头与 ONNX 推理引擎...").color(TEXT_MUTED));
                });
            });
            return;
        };

        let avail = ui.available_size();
        let tex_size = tex.size_vec2();
        let scale = (avail.x / tex_size.x.max(1.0))
            .min(avail.y / tex_size.y.max(1.0))
            .max(0.1);
        let draw_size = tex_size * scale;

        let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
        let img_rect = Rect::from_center_size(rect.center(), draw_size);
        let painter = ui.painter();

        painter.image(
            tex.id(),
            img_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );

        // 绝对模式下绘制中央 ROI 有效区科技感四角瞄准角标
        if cursor_mode == CursorMode::Absolute {
            let ratio = roi_ratio.clamp(0.30, 1.0);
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
            let roi_color = if is_paused { ACCENT_AMBER } else { ACCENT_GREEN };
            painter.rect_stroke(
                roi_rect,
                6.0,
                Stroke::new(1.0, roi_color.linear_multiply(0.28)),
                egui::StrokeKind::Inside,
            );
            draw_corner_brackets(painter, roi_rect, 18.0, Stroke::new(2.5, roi_color));
        }

        // 绘制手部检测框与 21 关键点骨骼
        if let Some(snap) = latest {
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
                    6.0,
                    Stroke::new(1.2, ACCENT_AMBER.linear_multiply(0.7)),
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
                    painter.line_segment([p1, p2], Stroke::new(2.2, ACCENT_CYAN));
                }

                for (idx, p) in det.landmarks.iter().enumerate() {
                    let center = Pos2::new(
                        img_rect.min.x + p.x * img_rect.width(),
                        img_rect.min.y + p.y * img_rect.height(),
                    );
                    let (r, color) = match idx {
                        8 => (
                            5.5,
                            if snap.dragging {
                                ACCENT_AMBER
                            } else if snap.cursor_frozen {
                                ACCENT_BLUE
                            } else {
                                ACCENT_GREEN
                            },
                        ),
                        4 | 12 => (4.5, Color32::from_rgb(244, 114, 182)),
                        _ => (3.5, Color32::from_rgb(248, 250, 252)),
                    };
                    painter.circle_filled(center, r + 2.0, color.linear_multiply(0.28));
                    painter.circle_filled(center, r, color);
                }

                if snap.cursor_frozen || snap.dragging {
                    let p_thumb = Pos2::new(
                        img_rect.min.x + det.landmarks[4].x * img_rect.width(),
                        img_rect.min.y + det.landmarks[4].y * img_rect.height(),
                    );
                    let p_index = Pos2::new(
                        img_rect.min.x + det.landmarks[8].x * img_rect.width(),
                        img_rect.min.y + det.landmarks[8].y * img_rect.height(),
                    );
                    let feedback_color = if snap.dragging {
                        ACCENT_AMBER
                    } else {
                        ACCENT_BLUE
                    };
                    painter.line_segment([p_thumb, p_index], Stroke::new(3.0, feedback_color));
                    painter.circle_stroke(p_index, 11.0, Stroke::new(2.0, feedback_color));
                }
            }

            if snap.pause_progress > 0.01 {
                let bar_rect = Rect::from_min_size(
                    img_rect.min,
                    Vec2::new(img_rect.width() * snap.pause_progress.clamp(0.0, 1.0), 6.0),
                );
                painter.rect_filled(bar_rect, 3.0, ACCENT_AMBER);
            }
        }

        // 左上角半透明悬浮 HUD（实时显示当前状态、捏合距离/阈值与 FPS）
        let hud_pos = img_rect.min + Vec2::new(12.0, 12.0);
        let state_tag = if latest.map(|s| s.dragging).unwrap_or(false) {
            "拖拽中"
        } else if latest.map(|s| s.cursor_frozen).unwrap_or(false) {
            "锁定瞄准"
        } else {
            gesture_cn_label(gesture)
        };
        let pinch_info = latest
            .and_then(|s| s.pinch_ratio)
            .map(|r| format!("  |  捏合 {:.2}/{:.2}", r, pinch_threshold))
            .unwrap_or_default();
        let hud_text = format!("{}{}  |  {:.0} FPS", state_tag, pinch_info, fps);
        let galley = painter.layout_no_wrap(hud_text, egui::FontId::proportional(12.5), TEXT_PRIMARY);
        let hud_rect = Rect::from_min_size(hud_pos, galley.size() + Vec2::new(16.0, 8.0));
        painter.rect_filled(hud_rect, 6.0, Color32::from_rgba_unmultiplied(13, 16, 23, 195));
        painter.rect_stroke(
            hud_rect,
            6.0,
            Stroke::new(1.0, BORDER_SUBTLE),
            egui::StrokeKind::Inside,
        );
        painter.galley(hud_pos + Vec2::new(8.0, 4.0), galley, TEXT_PRIMARY);
    });
}

fn draw_corner_brackets(painter: &egui::Painter, rect: Rect, len: f32, stroke: Stroke) {
    let l = len.min(rect.width() * 0.25).min(rect.height() * 0.25);
    painter.line_segment([rect.left_top(), rect.left_top() + Vec2::new(l, 0.0)], stroke);
    painter.line_segment([rect.left_top(), rect.left_top() + Vec2::new(0.0, l)], stroke);
    painter.line_segment([rect.right_top(), rect.right_top() + Vec2::new(-l, 0.0)], stroke);
    painter.line_segment([rect.right_top(), rect.right_top() + Vec2::new(0.0, l)], stroke);
    painter.line_segment([rect.left_bottom(), rect.left_bottom() + Vec2::new(l, 0.0)], stroke);
    painter.line_segment([rect.left_bottom(), rect.left_bottom() + Vec2::new(0.0, -l)], stroke);
    painter.line_segment([rect.right_bottom(), rect.right_bottom() + Vec2::new(-l, 0.0)], stroke);
    painter.line_segment([rect.right_bottom(), rect.right_bottom() + Vec2::new(0.0, -l)], stroke);
}

fn log_color(line: &str) -> Color32 {
    if line.contains("失败") || line.contains("错误") {
        ACCENT_RED
    } else if line.contains("警告") || line.contains("提示") || line.contains("重连") {
        ACCENT_AMBER
    } else {
        TEXT_MUTED
    }
}

fn gesture_cn_label(kind: GestureKind) -> &'static str {
    match kind {
        GestureKind::None => "待机",
        GestureKind::Move => "食指移动",
        GestureKind::LeftPinch => "左键捏合/拖拽",
        GestureKind::RightPinch => "右键捏合",
        GestureKind::Scroll => "双指滚轮",
        GestureKind::ThreeFingerSwipe => "三指挥动",
        GestureKind::OpenPalm => "五指张开(切换暂停)",
    }
}

/// 双线程解耦流水线：独立采集线程（含休眠断线自动重连） + Latest-Frame 推理线程
fn run_worker_pipeline(
    cfg: AppConfig,
    shared: Arc<Mutex<SharedState>>,
    stop_flag: Arc<AtomicBool>,
    ctx: egui::Context,
) {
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
        s.push_log(format!("ONNX 模型加载完成: {}", detector.model_summary()));
    }

    let mut mouse = match MouseController::new(cfg.cursor.display_scope, cfg.gesture.swipe_preset) {
        Ok(m) => {
            let b = m.bounds();
            if let Ok(mut s) = shared.lock() {
                s.push_log(format!(
                    "鼠标控制器已就绪，映射区域: ({}, {}) {}x{}",
                    b.x, b.y, b.width, b.height
                ));
            }
            Some(m)
        }
        Err(err) => {
            if let Ok(mut s) = shared.lock() {
                s.push_log(format!("[警告] 鼠标控制器初始化失败，仅预览运行: {err:#}"));
            }
            None
        }
    };

    // Latest-Frame 单槽覆盖通道（消除摄像头读帧阻塞与陈旧帧堆积）
    let frame_slot: Arc<(Mutex<Option<RgbImage>>, Condvar)> =
        Arc::new((Mutex::new(None), Condvar::new()));

    // 启动独立摄像头采集线程（内置休眠/拔插自动重连）
    let cap_handle = {
        let cam_cfg = cfg.camera.clone();
        let slot = Arc::clone(&frame_slot);
        let shared_cap = Arc::clone(&shared);
        let stop_cap = Arc::clone(&stop_flag);
        thread::spawn(move || {
            let mut webcam: Option<Webcam> = None;
            let mut consecutive_errs: u32 = 0;

            while !stop_cap.load(Ordering::SeqCst) {
                if webcam.is_none() {
                    match Webcam::open(&cam_cfg) {
                        Ok(cam) => {
                            let (w, h) = cam.resolution();
                            if let Ok(mut s) = shared_cap.lock() {
                                s.push_log(format!("摄像头已就绪: {}x{}", w, h));
                            }
                            webcam = Some(cam);
                            consecutive_errs = 0;
                        }
                        Err(err) => {
                            if consecutive_errs == 0 {
                                if let Ok(mut s) = shared_cap.lock() {
                                    s.push_log(format!("[警告] 打开摄像头失败，将自动重试: {err:#}"));
                                }
                            }
                            consecutive_errs = consecutive_errs.saturating_add(1);
                            thread::sleep(Duration::from_millis(1200));
                            continue;
                        }
                    }
                }

                let flip = shared_cap
                    .lock()
                    .map(|s| s.params.flip_horizontal)
                    .unwrap_or(cam_cfg.flip_horizontal);

                if let Some(cam) = webcam.as_mut() {
                    cam.set_flip_horizontal(flip);
                    match cam.capture_rgb() {
                        Ok(frame) => {
                            consecutive_errs = 0;
                            let (lock, cvar) = &*slot;
                            if let Ok(mut guard) = lock.lock() {
                                *guard = Some(frame);
                                cvar.notify_one();
                            }
                        }
                        Err(err) => {
                            consecutive_errs += 1;
                            if consecutive_errs >= 15 {
                                if let Ok(mut s) = shared_cap.lock() {
                                    s.push_log(format!(
                                        "[重连] 摄像头连续读帧异常（可能刚休眠唤醒），正在自动重连: {err:#}"
                                    ));
                                }
                                webcam = None;
                                consecutive_errs = 0;
                                thread::sleep(Duration::from_millis(800));
                            } else {
                                thread::sleep(Duration::from_millis(20));
                            }
                        }
                    }
                }
            }
            // 唤醒可能正在等待的推理线程
            slot.1.notify_all();
        })
    };

    let mut processor = GestureProcessor::new(cfg.cursor.clone(), cfg.gesture.clone());
    let overlay = CursorOverlay::new();
    let init_bounds = mouse
        .as_ref()
        .map(|m| m.bounds())
        .unwrap_or(crate::mouse::DisplayBounds {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        });
    let mut last_cursor_px = (
        init_bounds.x + init_bounds.width / 2,
        init_bounds.y + init_bounds.height / 2,
    );
    let mut frame_seq: u64 = 0;
    let mut fps_frames: u32 = 0;
    let mut fps_timer = Instant::now();
    let mut current_fps = 0.0_f32;

    while !stop_flag.load(Ordering::SeqCst) {
        let loop_start = Instant::now();

        // 从 Latest-Frame 槽位取出最新一帧（最多等待 100ms 避免退出卡死）
        let frame = {
            let (lock, cvar) = &*frame_slot;
            let mut guard = lock.lock().unwrap();
            if guard.is_none() {
                let (g, _) = cvar
                    .wait_timeout(guard, Duration::from_millis(100))
                    .unwrap();
                guard = g;
            }
            guard.take()
        };

        let Some(frame) = frame else {
            continue;
        };

        let (params, pause_override) = {
            let mut s = shared.lock().unwrap();
            (s.params.clone(), s.pause_override.take())
        };

        if let Some(m) = mouse.as_mut() {
            m.update_runtime(params.cursor.display_scope, params.swipe_preset);
        }
        processor.update_runtime_params(
            params.cursor,
            params.scroll_sensitivity,
            params.scroll_invert,
            params.pinch_enter_ratio,
            params.pinch_exit_ratio,
            params.swipe_preset,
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
            match action {
                MouseAction::TogglePause(paused) => {
                    if let Ok(mut s) = shared.lock() {
                        s.push_log(if *paused {
                            "[手势切换] 五指张开 1.5s -> 已暂停鼠标接管"
                        } else {
                            "[手势切换] 五指张开 1.5s -> 已恢复鼠标接管"
                        });
                    }
                }
                MouseAction::SwipeLeft => {
                    if let Ok(mut s) = shared.lock() {
                        s.push_log("[快捷手势] 三指向左挥动");
                    }
                }
                MouseAction::SwipeRight => {
                    if let Ok(mut s) = shared.lock() {
                        s.push_log("[快捷手势] 三指向右挥动");
                    }
                }
                MouseAction::LeftClick => {
                    overlay.trigger_click_ripple();
                    if let Ok(mut s) = shared.lock() {
                        s.push_log("[点击] 左键单击");
                    }
                }
                MouseAction::LeftDoubleClick => {
                    overlay.trigger_click_ripple();
                    if let Ok(mut s) = shared.lock() {
                        s.push_log("[点击] 左键双击");
                    }
                }
                MouseAction::RightClick => {
                    overlay.trigger_click_ripple();
                    if let Ok(mut s) = shared.lock() {
                        s.push_log("[点击] 右键单击");
                    }
                }
                _ => {}
            }

            if !params.dry_run {
                if let Some(m) = mouse.as_mut() {
                    match m.execute(action) {
                        Ok(Some(pos)) => last_cursor_px = pos,
                        Ok(None) => {}
                        Err(err) => {
                            if let Ok(mut s) = shared.lock() {
                                s.push_log(format!("[警告] 鼠标执行失败: {err:#}"));
                            }
                        }
                    }
                }
            }
        }

        if params.fancy_cursor && !params.dry_run && !output.paused && detection.is_some() {
            let mode = if output.dragging {
                CursorVisualMode::Dragging
            } else if output.cursor_frozen {
                CursorVisualMode::Locked
            } else if output.gesture == GestureKind::Scroll {
                CursorVisualMode::Scroll
            } else {
                CursorVisualMode::Move
            };
            overlay.update(true, last_cursor_px.0, last_cursor_px.1, mode);
        } else {
            overlay.hide();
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
                cursor_frozen: output.cursor_frozen,
                dragging: output.dragging,
                pinch_ratio: output.pinch_ratio,
                fps: current_fps,
            });
        }
        ctx.request_repaint();

        // 按性能档位节流，兼顾低延迟与笔记本静音省电
        let min_interval = params.power_profile.min_frame_interval_ms();
        if min_interval > 0 {
            let used = loop_start.elapsed();
            let target = Duration::from_millis(min_interval);
            if used < target {
                thread::sleep(target - used);
            }
        }
    }

    overlay.hide();
    if let Some(m) = mouse.as_mut() {
        m.release_all();
    }
    let _ = cap_handle.join();
}
