use crate::detector::HandDetection;
use crate::gesture::GestureOutput;
use anyhow::{Context, Result};
use image::RgbImage;
use minifb::{Key, Window, WindowOptions};

/// MediaPipe 21 手部关键点骨骼连接关系
const HAND_CONNECTIONS: &[(usize, usize)] = &[
    // 拇指
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    // 食指
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    // 中指
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    // 无名指
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    // 小指
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
];

pub struct PreviewWindow {
    window: Window,
    width: usize,
    height: usize,
    buffer: Vec<u32>,
    base_title: String,
}

impl PreviewWindow {
    pub fn new(title: &str, width: usize, height: usize) -> Result<Self> {
        let mut window = Window::new(
            title,
            width,
            height,
            WindowOptions {
                resize: false,
                ..WindowOptions::default()
            },
        )
        .context("创建 minifb 预览窗口失败")?;

        window.set_target_fps(60);

        Ok(Self {
            window,
            width,
            height,
            buffer: vec![0; width * height],
            base_title: title.to_string(),
        })
    }

    /// 渲染一帧画面、ROI 有效区框、21 关键点骨骼与状态指示；返回 false 表示用户关闭了窗口
    pub fn render(
        &mut self,
        frame: &RgbImage,
        roi_ratio: f32,
        hand: Option<&HandDetection>,
        gesture: &GestureOutput,
        fps: f32,
    ) -> Result<bool> {
        if !self.window.is_open() || self.window.is_key_down(Key::Escape) {
            return Ok(false);
        }

        let fw = frame.width() as usize;
        let fh = frame.height() as usize;
        if fw != self.width || fh != self.height {
            self.width = fw;
            self.height = fh;
            self.buffer.resize(fw * fh, 0);
        }

        // 1. 拷贝 RGB 图像到 0x00RRGGBB 缓冲
        let raw = frame.as_raw();
        for (dst, px) in self.buffer.iter_mut().zip(raw.chunks_exact(3)) {
            *dst = ((px[0] as u32) << 16) | ((px[1] as u32) << 8) | (px[2] as u32);
        }

        // 2. 绘制中央 ROI Padding 有效区框（暂停时为橙红色，正常为青绿色）
        let ratio = roi_ratio.clamp(0.30, 1.0);
        let margin = (1.0 - ratio) * 0.5;
        let rx0 = (margin * self.width as f32) as i32;
        let ry0 = (margin * self.height as f32) as i32;
        let rx1 = ((1.0 - margin) * self.width as f32) as i32;
        let ry1 = ((1.0 - margin) * self.height as f32) as i32;
        let roi_color = if gesture.paused { 0xFF5533 } else { 0x00E676 };
        self.draw_rect(rx0, ry0, rx1, ry1, roi_color);

        // 3. 绘制手部 ROI 框与 21 关键点骨骼
        if let Some(det) = hand {
            let bx0 = (det.roi.x_min * self.width as f32) as i32;
            let by0 = (det.roi.y_min * self.height as f32) as i32;
            let bx1 = (det.roi.x_max * self.width as f32) as i32;
            let by1 = (det.roi.y_max * self.height as f32) as i32;
            self.draw_rect(bx0, by0, bx1, by1, 0xFFD54F);

            for &(a, b) in HAND_CONNECTIONS {
                let pa = det.landmarks[a];
                let pb = det.landmarks[b];
                self.draw_line(
                    (pa.x * self.width as f32) as i32,
                    (pa.y * self.height as f32) as i32,
                    (pb.x * self.width as f32) as i32,
                    (pb.y * self.height as f32) as i32,
                    0x29B6F6,
                );
            }

            for (idx, p) in det.landmarks.iter().enumerate() {
                let cx = (p.x * self.width as f32) as i32;
                let cy = (p.y * self.height as f32) as i32;
                // 食指指尖(8)高亮为亮绿色，拇指(4)/中指(12)为洋红色，其余为红色
                let color = match idx {
                    8 => 0x00FF88,
                    4 | 12 => 0xFF4081,
                    _ => 0xFF5252,
                };
                self.draw_filled_circle(cx, cy, 4, color);
            }
        }

        // 4. 顶部绘制五指张开暂停切换进度条（如有进度）
        if gesture.pause_progress > 0.01 {
            let bar_w = ((self.width as f32) * gesture.pause_progress.clamp(0.0, 1.0)) as i32;
            self.fill_rect(0, 0, bar_w, 8, 0xFFB300);
        }

        // 5. 更新窗口标题显示实时状态
        let status = if gesture.paused { "PAUSED" } else { "ACTIVE" };
        let title = format!(
            "{} | [{}] {} | {:.1} FPS",
            self.base_title,
            status,
            gesture.gesture.label(),
            fps
        );
        self.window.set_title(&title);

        self.window
            .update_with_buffer(&self.buffer, self.width, self.height)
            .context("刷新预览窗口缓冲失败")?;

        Ok(true)
    }

    #[inline]
    fn put_pixel(&mut self, x: i32, y: i32, color: u32) {
        if x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height {
            self.buffer[y as usize * self.width + x as usize] = color;
        }
    }

    fn draw_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, color: u32) {
        self.draw_line(x0, y0, x1, y0, color);
        self.draw_line(x1, y0, x1, y1, color);
        self.draw_line(x1, y1, x0, y1, color);
        self.draw_line(x0, y1, x0, y0, color);
    }

    fn fill_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, color: u32) {
        let min_x = x0.min(x1).max(0);
        let max_x = x0.max(x1).min(self.width as i32 - 1);
        let min_y = y0.min(y1).max(0);
        let max_y = y0.max(y1).min(self.height as i32 - 1);
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                self.put_pixel(x, y, color);
            }
        }
    }

    fn draw_filled_circle(&mut self, cx: i32, cy: i32, radius: i32, color: u32) {
        let r2 = radius * radius;
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy <= r2 {
                    self.put_pixel(cx + dx, cy + dy, color);
                }
            }
        }
    }

    fn draw_line(&mut self, mut x0: i32, mut y0: i32, x1: i32, y1: i32, color: u32) {
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;

        loop {
            self.put_pixel(x0, y0, color);
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                err += dx;
                y0 += sy;
            }
        }
    }
}
