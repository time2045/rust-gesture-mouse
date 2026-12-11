use crate::gesture::MouseAction;
use anyhow::{Context, Result};
use enigo::{Axis, Button, Coordinate, Direction, Enigo, Mouse, Settings};

pub struct MouseController {
    enigo: Enigo,
    screen_w: i32,
    screen_h: i32,
    left_held: bool,
}

impl MouseController {
    pub fn new() -> Result<Self> {
        let enigo = Enigo::new(&Settings::default())
            .context("初始化系统鼠标控制器 (enigo) 失败，请检查辅助功能/输入权限")?;
        let (screen_w, screen_h) = enigo.main_display().unwrap_or((1920, 1080));

        Ok(Self {
            enigo,
            screen_w: screen_w.max(1),
            screen_h: screen_h.max(1),
            left_held: false,
        })
    }

    pub fn screen_size(&self) -> (i32, i32) {
        (self.screen_w, self.screen_h)
    }

    pub fn execute(&mut self, action: &MouseAction) -> Result<()> {
        match *action {
            MouseAction::Move { x, y } => {
                let px = (x.clamp(0.0, 1.0) * (self.screen_w - 1) as f32).round() as i32;
                let py = (y.clamp(0.0, 1.0) * (self.screen_h - 1) as f32).round() as i32;
                self.enigo
                    .move_mouse(px, py, Coordinate::Abs)
                    .context("移动光标失败")?;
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
            MouseAction::TogglePause(_) => {
                // 暂停状态切换由外层日志与预览窗口反馈，若当前按住左键则顺带安全释放
                self.release_all();
            }
        }
        Ok(())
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
