use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CursorVisualMode {
    Move,
    Locked,
    Dragging,
    Scroll,
}

#[derive(Debug, Clone)]
pub struct OverlayState {
    pub visible: bool,
    pub x: i32,
    pub y: i32,
    pub mode: CursorVisualMode,
    pub click_pulse_at: Option<Instant>,
}

impl Default for OverlayState {
    fn default() -> Self {
        Self {
            visible: false,
            x: 0,
            y: 0,
            mode: CursorVisualMode::Move,
            click_pulse_at: None,
        }
    }
}

/// 跨平台手势光标悬浮特效控制器（Windows 下使用原生透明点击穿透分层窗口，零系统光标污染）
pub struct CursorOverlay {
    state: Arc<Mutex<OverlayState>>,
    stop: Arc<AtomicBool>,
    #[cfg(target_os = "windows")]
    thread: Option<std::thread::JoinHandle<()>>,
}

impl CursorOverlay {
    pub fn new() -> Self {
        let state = Arc::new(Mutex::new(OverlayState::default()));
        let stop = Arc::new(AtomicBool::new(false));

        #[cfg(target_os = "windows")]
        let thread = {
            let st = Arc::clone(&state);
            let sp = Arc::clone(&stop);
            Some(std::thread::spawn(move || {
                win32_overlay::run_overlay_thread(st, sp);
            }))
        };

        Self {
            state,
            stop,
            #[cfg(target_os = "windows")]
            thread,
        }
    }

    pub fn update(&self, visible: bool, x: i32, y: i32, mode: CursorVisualMode) {
        if let Ok(mut s) = self.state.lock() {
            s.visible = visible;
            s.x = x;
            s.y = y;
            s.mode = mode;
        }
    }

    pub fn trigger_click_ripple(&self) {
        if let Ok(mut s) = self.state.lock() {
            s.click_pulse_at = Some(Instant::now());
        }
    }

    pub fn hide(&self) {
        if let Ok(mut s) = self.state.lock() {
            s.visible = false;
        }
    }
}

impl Drop for CursorOverlay {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        #[cfg(target_os = "windows")]
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

#[cfg(target_os = "windows")]
mod win32_overlay {
    use super::{CursorVisualMode, OverlayState};
    use std::f32::consts::TAU;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};
    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, SIZE, WPARAM};
    use windows_sys::Win32::Graphics::Gdi::{
        CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, SelectObject, AC_SRC_ALPHA,
        AC_SRC_OVER, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, BLENDFUNCTION, DIB_RGB_COLORS,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, PeekMessageW,
        RegisterClassW, ShowWindow, TranslateMessage, UpdateLayeredWindow, CS_HREDRAW, CS_VREDRAW,
        HWND_TOPMOST, MSG, PM_REMOVE, SW_HIDE, SW_SHOWNOACTIVATE, ULW_ALPHA, WNDCLASSW,
        WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT,
        WS_POPUP,
    };

    const OVERLAY_SIZE: i32 = 80;

    unsafe extern "system" fn wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        DefWindowProcW(hwnd, msg, wparam, lparam)
    }

    pub fn run_overlay_thread(state: Arc<Mutex<OverlayState>>, stop: Arc<AtomicBool>) {
        unsafe {
            let class_name: Vec<u16> = "RustGestureCursorOverlay\0".encode_utf16().collect();
            let wc = WNDCLASSW {
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(wnd_proc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: null_mut(),
                hIcon: null_mut(),
                hCursor: null_mut(),
                hbrBackground: null_mut(),
                lpszMenuName: null(),
                lpszClassName: class_name.as_ptr(),
            };
            RegisterClassW(&wc);

            let ex_style = WS_EX_LAYERED
                | WS_EX_TRANSPARENT
                | WS_EX_TOPMOST
                | WS_EX_TOOLWINDOW
                | WS_EX_NOACTIVATE;

            let hwnd = CreateWindowExW(
                ex_style,
                class_name.as_ptr(),
                class_name.as_ptr(),
                WS_POPUP,
                0,
                0,
                OVERLAY_SIZE,
                OVERLAY_SIZE,
                null_mut(),
                null_mut(),
                null_mut(),
                null(),
            );
            if hwnd.is_null() {
                return;
            }

            let mem_dc = CreateCompatibleDC(null_mut());
            if mem_dc.is_null() {
                DestroyWindow(hwnd);
                return;
            }

            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: OVERLAY_SIZE,
                    biHeight: -OVERLAY_SIZE, // top-down DIB
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB,
                    biSizeImage: 0,
                    biXPelsPerMeter: 0,
                    biYPelsPerMeter: 0,
                    biClrUsed: 0,
                    biClrImportant: 0,
                },
                bmiColors: [std::mem::zeroed()],
            };

            let mut bits: *mut std::ffi::c_void = null_mut();
            let hbitmap = CreateDIBSection(
                mem_dc,
                &bmi,
                DIB_RGB_COLORS,
                &mut bits,
                null_mut(),
                0,
            );
            if hbitmap.is_null() || bits.is_null() {
                DeleteDC(mem_dc);
                DestroyWindow(hwnd);
                return;
            }

            let old_obj = SelectObject(mem_dc, hbitmap);
            let pixel_slice = std::slice::from_raw_parts_mut(
                bits as *mut u8,
                (OVERLAY_SIZE * OVERLAY_SIZE * 4) as usize,
            );

            let start_time = Instant::now();
            let mut currently_visible = false;
            let mut msg: MSG = std::mem::zeroed();

            while !stop.load(Ordering::Relaxed) {
                while PeekMessageW(&mut msg, hwnd, 0, 0, PM_REMOVE) != 0 {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }

                let snap = state.lock().map(|s| s.clone()).unwrap_or_default();
                if !snap.visible {
                    if currently_visible {
                        ShowWindow(hwnd, SW_HIDE);
                        currently_visible = false;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                    continue;
                }

                let t = start_time.elapsed().as_secs_f32();
                let ripple = snap
                    .click_pulse_at
                    .map(|ct| {
                        let dt = ct.elapsed().as_secs_f32();
                        if dt < 0.32 {
                            Some(dt / 0.32)
                        } else {
                            None
                        }
                    })
                    .flatten();

                render_sci_fi_cursor(pixel_slice, OVERLAY_SIZE as usize, snap.mode, t, ripple);

                if !currently_visible {
                    ShowWindow(hwnd, SW_SHOWNOACTIVATE);
                    currently_visible = true;
                }

                let half = OVERLAY_SIZE / 2;
                let dst_pt = POINT {
                    x: snap.x - half,
                    y: snap.y - half,
                };
                let src_pt = POINT { x: 0, y: 0 };
                let size = SIZE {
                    cx: OVERLAY_SIZE,
                    cy: OVERLAY_SIZE,
                };
                let blend = BLENDFUNCTION {
                    BlendOp: AC_SRC_OVER as u8,
                    BlendFlags: 0,
                    SourceConstantAlpha: 255,
                    AlphaFormat: AC_SRC_ALPHA as u8,
                };

                UpdateLayeredWindow(
                    hwnd,
                    null_mut(),
                    &dst_pt,
                    &size,
                    mem_dc,
                    &src_pt,
                    0,
                    &blend,
                    ULW_ALPHA,
                );

                // 确保始终置顶
                let _ = HWND_TOPMOST;
                std::thread::sleep(Duration::from_millis(16));
            }

            ShowWindow(hwnd, SW_HIDE);
            SelectObject(mem_dc, old_obj);
            DeleteObject(hbitmap);
            DeleteDC(mem_dc);
            DestroyWindow(hwnd);
        }
    }

    /// 渲染带发光、旋转能量弧与点击涟漪的科幻手势光标（Premultiplied BGRA8）
    fn render_sci_fi_cursor(
        buf: &mut [u8],
        size: usize,
        mode: CursorVisualMode,
        t: f32,
        ripple: Option<f32>,
    ) {
        let half = size as f32 * 0.5;
        let (cr, cg, cb) = match mode {
            CursorVisualMode::Move => (16.0_f32, 230.0_f32, 155.0_f32),     // 翡翠青绿
            CursorVisualMode::Locked => (59.0_f32, 155.0_f32, 255.0_f32),   // 电光蓝锁定
            CursorVisualMode::Dragging => (255.0_f32, 168.0_f32, 28.0_f32), // 琥珀橙拖拽
            CursorVisualMode::Scroll => (56.0_f32, 210.0_f32, 255.0_f32),   // 冰蓝滚轮
        };

        let breathe = 1.0 + 0.06 * (t * 4.0).sin();
        let base_r = match mode {
            CursorVisualMode::Locked => 12.5,
            CursorVisualMode::Dragging => 16.5,
            _ => 15.0 * breathe,
        };
        let rot = t * 2.2;

        for y in 0..size {
            for x in 0..size {
                let dx = x as f32 + 0.5 - half;
                let dy = y as f32 + 0.5 - half;
                let dist = dx.hypot(dy);
                let angle = dy.atan2(dx);

                let mut alpha = 0.0_f32;
                let mut r = cr;
                let mut g = cg;
                let mut b = cb;

                // 1. 中心亮白核心点
                if dist < 3.6 {
                    let core = ((3.6 - dist) / 1.4).clamp(0.0, 1.0);
                    alpha = alpha.max(core * 0.96);
                    r = r * 0.3 + 255.0 * 0.7;
                    g = g * 0.3 + 255.0 * 0.7;
                    b = b * 0.3 + 255.0 * 0.7;
                }

                // 2. 主科技光环 + 外发光晕
                let ring_d = (dist - base_r).abs();
                if ring_d < 7.0 {
                    let glow = (1.0 - ring_d / 7.0).powi(2) * 0.42;
                    let sharp = ((1.8 - ring_d) / 1.2).clamp(0.0, 1.0) * 0.92;
                    alpha = alpha.max(glow.max(sharp));
                }

                // 3. 外圈三段旋转能量弧
                let outer_r = base_r + 6.5;
                let outer_d = (dist - outer_r).abs();
                if outer_d < 1.8 {
                    let norm_a = (angle + rot).rem_euclid(TAU);
                    let sector = (norm_a * 3.0 / TAU).fract();
                    if sector < 0.52 {
                        let arc_a = ((1.8 - outer_d) / 1.4).clamp(0.0, 1.0) * 0.85;
                        alpha = alpha.max(arc_a);
                    }
                }

                // 4. 点击扩散涟漪动画
                if let Some(p) = ripple {
                    let rip_r = 10.0 + p * 26.0;
                    let rip_d = (dist - rip_r).abs();
                    if rip_d < 3.0 {
                        let rip_a = ((3.0 - rip_d) / 3.0) * (1.0 - p) * 0.9;
                        alpha = alpha.max(rip_a);
                    }
                }

                let idx = (y * size + x) * 4;
                let a = alpha.clamp(0.0, 1.0);
                // Windows UpdateLayeredWindow 需要预乘 Alpha 的 BGRA
                buf[idx] = (b * a).clamp(0.0, 255.0) as u8;
                buf[idx + 1] = (g * a).clamp(0.0, 255.0) as u8;
                buf[idx + 2] = (r * a).clamp(0.0, 255.0) as u8;
                buf[idx + 3] = (a * 255.0).clamp(0.0, 255.0) as u8;
            }
        }
    }
}
