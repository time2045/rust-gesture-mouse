use crate::config::{DisplayScope, SwipePreset};
use crate::gesture::MouseAction;
use anyhow::{Context, Result};
use enigo::{Axis, Button, Coordinate, Direction, Enigo, Key, Keyboard, Mouse, Settings};

#[derive(Debug, Clone, Copy)]
pub struct DisplayBounds {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

pub struct MouseController {
    enigo: Enigo,
    bounds: DisplayBounds,
    scope: DisplayScope,
    swipe_preset: SwipePreset,
    left_held: bool,
    cur_x: f32,
    cur_y: f32,
}

impl MouseController {
    pub fn new(scope: DisplayScope, swipe_preset: SwipePreset) -> Result<Self> {
        let enigo = Enigo::new(&Settings::default())
            .context("初始化系统鼠标控制器 (enigo) 失败，请检查辅助功能/输入权限")?;
        let bounds = query_display_bounds(&enigo, scope);
        let (init_x, init_y) = enigo
            .location()
            .unwrap_or((bounds.x + bounds.width / 2, bounds.y + bounds.height / 2));

        Ok(Self {
            enigo,
            bounds,
            scope,
            swipe_preset,
            left_held: false,
            cur_x: init_x as f32,
            cur_y: init_y as f32,
        })
    }

    pub fn bounds(&self) -> DisplayBounds {
        self.bounds
    }

    pub fn update_runtime(&mut self, scope: DisplayScope, swipe_preset: SwipePreset) {
        if self.scope != scope {
            self.scope = scope;
            self.bounds = query_display_bounds(&self.enigo, scope);
        }
        self.swipe_preset = swipe_preset;
    }

    /// 执行鼠标/快捷键动作；若产生光标位置变化，返回最新屏幕像素坐标供炫酷悬浮光环同步
    pub fn execute(&mut self, action: &MouseAction) -> Result<Option<(i32, i32)>> {
        match *action {
            MouseAction::Move { x, y } => {
                let px = self.bounds.x
                    + (x.clamp(0.0, 1.0) * (self.bounds.width - 1).max(1) as f32).round() as i32;
                let py = self.bounds.y
                    + (y.clamp(0.0, 1.0) * (self.bounds.height - 1).max(1) as f32).round() as i32;
                self.cur_x = px as f32;
                self.cur_y = py as f32;
                self.enigo
                    .move_mouse(px, py, Coordinate::Abs)
                    .context("移动光标失败")?;
                return Ok(Some((px, py)));
            }
            MouseAction::MoveRelative { dx, dy } => {
                // 若物理鼠标刚被移动过，同步真实光标位置作为基准
                if let Ok((rx, ry)) = self.enigo.location() {
                    if (rx as f32 - self.cur_x).abs() > 24.0 || (ry as f32 - self.cur_y).abs() > 24.0
                    {
                        self.cur_x = rx as f32;
                        self.cur_y = ry as f32;
                    }
                }
                let max_x = (self.bounds.x + self.bounds.width - 1) as f32;
                let max_y = (self.bounds.y + self.bounds.height - 1) as f32;
                self.cur_x = (self.cur_x + dx * self.bounds.width as f32)
                    .clamp(self.bounds.x as f32, max_x);
                self.cur_y = (self.cur_y + dy * self.bounds.height as f32)
                    .clamp(self.bounds.y as f32, max_y);
                let px = self.cur_x.round() as i32;
                let py = self.cur_y.round() as i32;
                self.enigo
                    .move_mouse(px, py, Coordinate::Abs)
                    .context("相对移动光标失败")?;
                return Ok(Some((px, py)));
            }
            MouseAction::LeftClick => {
                self.enigo
                    .button(Button::Left, Direction::Click)
                    .context("左键单击失败")?;
            }
            MouseAction::LeftDoubleClick => {
                self.enigo
                    .button(Button::Left, Direction::Click)
                    .context("左键双击(第1次)失败")?;
                self.enigo
                    .button(Button::Left, Direction::Click)
                    .context("左键双击(第2次)失败")?;
            }
            MouseAction::LeftDown => {
                if !self.left_held {
                    self.enigo
                        .button(Button::Left, Direction::Press)
                        .context("左键按下失败")?;
                    self.left_held = true;
                }
            }
            MouseAction::LeftUp => {
                if self.left_held {
                    self.enigo
                        .button(Button::Left, Direction::Release)
                        .context("左键释放失败")?;
                    self.left_held = false;
                }
            }
            MouseAction::RightClick => {
                self.enigo
                    .button(Button::Right, Direction::Click)
                    .context("右键单击失败")?;
            }
            MouseAction::Scroll(delta) => {
                if delta != 0 {
                    self.enigo
                        .scroll(delta, Axis::Vertical)
                        .context("滚轮滚动失败")?;
                }
            }
            MouseAction::SwipeLeft => {
                self.trigger_swipe(false)?;
            }
            MouseAction::SwipeRight => {
                self.trigger_swipe(true)?;
            }
            MouseAction::TogglePause(_) => {
                self.release_all();
            }
        }
        Ok(None)
    }

    fn trigger_swipe(&mut self, right: bool) -> Result<()> {
        match self.swipe_preset {
            SwipePreset::Disabled => {}
            SwipePreset::Browser => {
                let arrow = if right { Key::RightArrow } else { Key::LeftArrow };
                self.send_combo(&[Key::Alt], arrow)?;
            }
            SwipePreset::Presentation => {
                let arrow = if right { Key::RightArrow } else { Key::LeftArrow };
                self.enigo
                    .key(arrow, Direction::Click)
                    .context("发送翻页按键失败")?;
            }
            SwipePreset::WindowSwitch => {
                if right {
                    self.send_combo(&[Key::Alt], Key::Tab)?;
                } else {
                    self.send_combo(&[Key::Alt, Key::Shift], Key::Tab)?;
                }
            }
        }
        Ok(())
    }

    fn send_combo(&mut self, modifiers: &[Key], key: Key) -> Result<()> {
        for &m in modifiers {
            self.enigo.key(m, Direction::Press).context("按下修饰键失败")?;
        }
        let click_res = self.enigo.key(key, Direction::Click);
        for &m in modifiers.iter().rev() {
            let _ = self.enigo.key(m, Direction::Release);
        }
        click_res.context("发送组合快捷键失败")
    }

    /// 退出或暂停时强制释放按住的按键，防止鼠标卡死
    pub fn release_all(&mut self) {
        if self.left_held {
            let _ = self.enigo.button(Button::Left, Direction::Release);
            self.left_held = false;
        }
    }
}

impl Drop for MouseController {
    fn drop(&mut self) {
        self.release_all();
    }
}

fn query_display_bounds(enigo: &Enigo, scope: DisplayScope) -> DisplayBounds {
    #[cfg(target_os = "windows")]
    if scope == DisplayScope::AllDisplays {
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
            SM_YVIRTUALSCREEN,
        };
        unsafe {
            let x = GetSystemMetrics(SM_XVIRTUALSCREEN);
            let y = GetSystemMetrics(SM_YVIRTUALSCREEN);
            let w = GetSystemMetrics(SM_CXVIRTUALSCREEN);
            let h = GetSystemMetrics(SM_CYVIRTUALSCREEN);
            if w > 0 && h > 0 {
                return DisplayBounds {
                    x,
                    y,
                    width: w,
                    height: h,
                };
            }
        }
    }

    let _ = scope;
    let (w, h) = enigo.main_display().unwrap_or((1920, 1080));
    DisplayBounds {
        x: 0,
        y: 0,
        width: w.max(1),
        height: h.max(1),
    }
}
