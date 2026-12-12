use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};

/// 生成现代圆角深色底 + 翡翠绿准星/光点图标（RGBA8），零外部图片依赖
pub fn generate_app_icon_rgba(size: u32) -> Vec<u8> {
    let s = size as f32;
    let half = s * 0.5;
    let corner_r = s * 0.24;
    let mut rgba = vec![0u8; (size * size * 4) as usize];

    for y in 0..size {
        for x in 0..size {
            let fx = x as f32 + 0.5;
            let fy = y as f32 + 0.5;

            // 圆角矩形 SDF
            let qx = (fx - half).abs() - (half - corner_r - 1.0);
            let qy = (fy - half).abs() - (half - corner_r - 1.0);
            let sdf = qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - corner_r;
            if sdf > 0.5 {
                continue;
            }
            let alpha = (0.5 - sdf).clamp(0.0, 1.0);

            // 深空蓝灰背景
            let mut r = 20.0_f32;
            let mut g = 25.0_f32;
            let mut b = 38.0_f32;

            // 细微边框高亮
            if sdf > -1.4 {
                r = 48.0;
                g = 62.0;
                b = 88.0;
            }

            // 中心翡翠绿光环 + 准星光点
            let dist = (fx - half).hypot(fy - half);
            let ring_r = s * 0.27;
            if (dist - ring_r).abs() < s * 0.055 {
                r = 16.0;
                g = 185.0;
                b = 129.0;
            } else if dist < s * 0.11 {
                r = 56.0;
                g = 235.0;
                b = 175.0;
            } else if dist < s * 0.22 {
                // 柔和内光晕
                let glow = (1.0 - dist / (s * 0.22)) * 0.35;
                r += 16.0 * glow;
                g += 185.0 * glow;
                b += 129.0 * glow;
            }

            let idx = ((y * size + x) * 4) as usize;
            rgba[idx] = r.clamp(0.0, 255.0) as u8;
            rgba[idx + 1] = g.clamp(0.0, 255.0) as u8;
            rgba[idx + 2] = b.clamp(0.0, 255.0) as u8;
            rgba[idx + 3] = (alpha * 255.0) as u8;
        }
    }

    rgba
}

/// 全局快捷键管理器：Ctrl + Alt + P 一键暂停 / 恢复手势接管
pub struct GlobalPauseHotkey {
    _manager: GlobalHotKeyManager,
    hotkey_id: u32,
}

impl GlobalPauseHotkey {
    pub fn register() -> Result<Self, String> {
        let manager =
            GlobalHotKeyManager::new().map_err(|e| format!("初始化全局快捷键失败: {e}"))?;
        let hotkey = HotKey::new(Some(Modifiers::CONTROL | Modifiers::ALT), Code::KeyP);
        let hotkey_id = hotkey.id();
        manager
            .register(hotkey)
            .map_err(|e| format!("注册 Ctrl+Alt+P 失败: {e}"))?;
        Ok(Self {
            _manager: manager,
            hotkey_id,
        })
    }

    pub fn id(&self) -> u32 {
        self.hotkey_id
    }
}

/// 线程安全轮询全局快捷键（可在窗口隐藏到托盘时由后台线程直接调用）
pub fn poll_hotkey_toggled(hotkey_id: u32) -> bool {
    let mut triggered = false;
    while let Ok(ev) = GlobalHotKeyEvent::receiver().try_recv() {
        if ev.id == hotkey_id && ev.state == HotKeyState::Pressed {
            triggered = true;
        }
    }
    triggered
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayAction {
    ShowWindow,
    TogglePause,
    Quit,
}

#[cfg(target_os = "windows")]
mod tray_impl {
    use super::{generate_app_icon_rgba, TrayAction};
    use tray_icon::menu::{Menu, MenuEvent, MenuId, MenuItem};
    use tray_icon::{Icon, MouseButton, TrayIcon, TrayIconBuilder, TrayIconEvent};

    #[derive(Clone)]
    pub struct TrayPoller {
        show_id: MenuId,
        pause_id: MenuId,
        quit_id: MenuId,
    }

    impl TrayPoller {
        pub fn poll_event(&self) -> Option<TrayAction> {
            if let Ok(ev) = MenuEvent::receiver().try_recv() {
                if ev.id == self.show_id {
                    return Some(TrayAction::ShowWindow);
                } else if ev.id == self.pause_id {
                    return Some(TrayAction::TogglePause);
                } else if ev.id == self.quit_id {
                    return Some(TrayAction::Quit);
                }
            }

            while let Ok(ev) = TrayIconEvent::receiver().try_recv() {
                if matches!(
                    ev,
                    TrayIconEvent::DoubleClick {
                        button: MouseButton::Left,
                        ..
                    }
                ) {
                    return Some(TrayAction::ShowWindow);
                }
            }
            None
        }
    }

    pub struct SystemTray {
        _tray: TrayIcon,
        poller: TrayPoller,
    }

    impl SystemTray {
        pub fn new() -> Result<Self, String> {
            let menu = Menu::new();
            let show_item = MenuItem::new("显示主窗口", true, None);
            let pause_item = MenuItem::new("暂停 / 恢复鼠标接管 (Ctrl+Alt+P)", true, None);
            let quit_item = MenuItem::new("退出 Rust Gesture Mouse", true, None);

            let poller = TrayPoller {
                show_id: show_item.id().clone(),
                pause_id: pause_item.id().clone(),
                quit_id: quit_item.id().clone(),
            };

            menu.append(&show_item)
                .and_then(|_| menu.append(&pause_item))
                .and_then(|_| menu.append(&quit_item))
                .map_err(|e| format!("创建托盘菜单失败: {e}"))?;

            let icon_rgba = generate_app_icon_rgba(32);
            let icon =
                Icon::from_rgba(icon_rgba, 32, 32).map_err(|e| format!("生成托盘图标失败: {e}"))?;

            let tray = TrayIconBuilder::new()
                .with_tooltip("Rust Gesture Mouse — 摄像头手势虚拟鼠标")
                .with_icon(icon)
                .with_menu(Box::new(menu))
                .build()
                .map_err(|e| format!("创建系统托盘失败: {e}"))?;

            Ok(Self {
                _tray: tray,
                poller,
            })
        }

        pub fn poller(&self) -> TrayPoller {
            self.poller.clone()
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod tray_impl {
    use super::TrayAction;

    #[derive(Clone)]
    pub struct TrayPoller;

    impl TrayPoller {
        pub fn poll_event(&self) -> Option<TrayAction> {
            None
        }
    }

    pub struct SystemTray;

    impl SystemTray {
        pub fn new() -> Result<Self, String> {
            Err("当前平台暂未启用托盘最小化".to_string())
        }

        pub fn poller(&self) -> TrayPoller {
            TrayPoller
        }
    }
}

pub use tray_impl::SystemTray;

/// 使用原生 Win32 API 同步显示并置顶主窗口（彻底绕过窗口隐藏后 winit/egui 队列休眠的问题）
#[cfg(target_os = "windows")]
pub fn show_main_window_native(title: &str) {
    use std::ptr::null;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        FindWindowW, SetForegroundWindow, ShowWindow, SW_RESTORE, SW_SHOW,
    };

    let mut wide: Vec<u16> = title.encode_utf16().collect();
    wide.push(0);
    unsafe {
        let hwnd = FindWindowW(null(), wide.as_ptr());
        if !hwnd.is_null() {
            ShowWindow(hwnd, SW_SHOW);
            ShowWindow(hwnd, SW_RESTORE);
            SetForegroundWindow(hwnd);
        }
    }
}

#[cfg(not(target_os = "windows"))]
pub fn show_main_window_native(_title: &str) {}

/// 检查是否已启用开机自启动（Windows 用户级 HKCU Run，无需管理员权限）
#[cfg(target_os = "windows")]
pub fn is_autostart_enabled() -> bool {
    use std::os::windows::process::CommandExt;
    use std::process::Command;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    Command::new("reg")
        .args([
            "query",
            r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run",
            "/v",
            "RustGestureMouse",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

#[cfg(not(target_os = "windows"))]
pub fn is_autostart_enabled() -> bool {
    false
}

/// 开启或关闭 Windows 开机自启动
#[cfg(target_os = "windows")]
pub fn set_autostart(enabled: bool) -> Result<(), String> {
    use std::os::windows::process::CommandExt;
    use std::process::Command;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let key = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";
    if enabled {
        let exe = std::env::current_exe().map_err(|e| format!("无法获取程序路径: {e}"))?;
        let val = format!("\"{}\"", exe.display());
        let out = Command::new("reg")
            .args(["add", key, "/v", "RustGestureMouse", "/t", "REG_SZ", "/d", &val, "/f"])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .map_err(|e| format!("写入注册表失败: {e}"))?;
        if !out.status.success() {
            return Err("写入开机自启注册表项失败".to_string());
        }
    } else {
        let _ = Command::new("reg")
            .args(["delete", key, "/v", "RustGestureMouse", "/f"])
            .creation_flags(CREATE_NO_WINDOW)
            .output();
    }
    Ok(())
}

#[cfg(not(target_os = "windows"))]
pub fn set_autostart(_enabled: bool) -> Result<(), String> {
    Err("当前平台暂未内置开机自启设置".to_string())
}
