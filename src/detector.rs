use crate::config::ModelsConfig;
use anyhow::{anyhow, Context, Result};
use image::{imageops, RgbImage};
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use std::f32::consts::{FRAC_PI_2, TAU};
use std::path::Path;

const PALM_INPUT_SIZE: usize = 192;
const LANDMARK_INPUT_SIZE: usize = 224;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TensorLayout {
    Nchw,
    Nhwc,
}

#[derive(Debug, Clone, Copy)]
pub struct Point3D {
    /// 归一化到原图坐标系的 x ([0.0, 1.0])
    pub x: f32,
    /// 归一化到原图坐标系的 y ([0.0, 1.0])
    pub y: f32,
    /// 相对手腕的深度值
    #[allow(dead_code)]
    pub z: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct BoundingBox {
    /// 归一化坐标 [0.0, 1.0]
    pub x_min: f32,
    pub y_min: f32,
    pub x_max: f32,
    pub y_max: f32,
}

/// 带旋转角度的手部裁剪区域（像素坐标系），严格对齐 MediaPipe / OpenCV Zoo 官方流水线
#[derive(Debug, Clone, Copy)]
struct RotatedRoi {
    /// 中心点（原图像素坐标）
    cx: f32,
    cy: f32,
    /// 正方形裁剪边长（像素）
    size: f32,
    /// 旋转弧度（将手部旋转为手指竖直朝上）
    rotation: f32,
}

#[derive(Debug, Clone)]
pub struct HandDetection {
    pub landmarks: [Point3D; 21],
    #[allow(dead_code)]
    pub score: f32,
    pub roi: BoundingBox,
}

#[derive(Debug, Clone, Copy)]
struct Anchor {
    cx: f32,
    cy: f32,
}

#[derive(Debug, Clone, Copy)]
struct PalmCandidate {
    roi: RotatedRoi,
    score: f32,
}

pub struct HandDetector {
    palm_session: Session,
    landmark_session: Session,
    palm_layout: TensorLayout,
    landmark_layout: TensorLayout,
    anchors: Vec<Anchor>,
    palm_threshold: f32,
    landmark_threshold: f32,
    /// 上一帧有效手部的旋转 ROI（用于帧间快速跟踪，跳过阶段 1）
    tracked_roi: Option<RotatedRoi>,
    /// 连续跟踪丢失帧计数
    track_miss_frames: u32,
}

impl HandDetector {
    pub fn new(cfg: &ModelsConfig) -> Result<Self> {
        let palm_path = Path::new(&cfg.palm_detection);
        let landmark_path = Path::new(&cfg.hand_landmark);

        if !palm_path.exists() {
            return Err(anyhow!(
                "未找到手掌检测模型: {}。请先运行下载脚本或在界面点击一键下载。",
                palm_path.display()
            ));
        }
        if !landmark_path.exists() {
            return Err(anyhow!(
                "未找到手部关键点模型: {}。请先运行下载脚本或在界面点击一键下载。",
                landmark_path.display()
            ));
        }

        let palm_session = build_session(palm_path, cfg.intra_threads)
            .with_context(|| format!("加载手掌检测模型失败: {}", palm_path.display()))?;
        let landmark_session = build_session(landmark_path, cfg.intra_threads)
            .with_context(|| format!("加载手部关键点模型失败: {}", landmark_path.display()))?;

        let palm_layout = detect_layout(&palm_session);
        let landmark_layout = detect_layout(&landmark_session);

        Ok(Self {
            palm_session,
            landmark_session,
            palm_layout,
            landmark_layout,
            anchors: generate_blazepalm_anchors(),
            palm_threshold: cfg.palm_score_threshold,
            landmark_threshold: cfg.landmark_score_threshold,
            tracked_roi: None,
            track_miss_frames: 0,
        })
    }

    pub fn model_summary(&self) -> String {
        let fmt_ios = |ios: &[ort::session::Output]| -> String {
            ios.iter()
                .map(|o| format!("{}:{:?}", o.name, o.output_type.tensor_shape()))
                .collect::<Vec<_>>()
                .join(", ")
        };
        format!(
            "Palm[{:?}] out({}) | Landmark[{:?}] out({})",
            self.palm_layout,
            fmt_ios(&self.palm_session.outputs),
            self.landmark_layout,
            fmt_ios(&self.landmark_session.outputs)
        )
    }

    /// 对一帧 RGB 图像执行手部检测与 21 关键点推理（带旋转对齐与帧间跟踪）
    pub fn detect(&mut self, frame: &RgbImage) -> Result<Option<HandDetection>> {
        // 1. 优先复用上一帧跟踪到的旋转 ROI，避免每帧都运行手掌检测
        if let Some(roi) = self.tracked_roi {
            if let Some(hand) = self.run_landmark_on_roi(frame, roi)? {
                let next_roi = rotated_roi_from_landmarks(&hand.landmarks, frame.width(), frame.height());
                self.tracked_roi = Some(lerp_rotated_roi(roi, next_roi, 0.6));
                self.track_miss_frames = 0;
                return Ok(Some(hand));
            }
            self.track_miss_frames += 1;
            if self.track_miss_frames <= 2 {
                self.tracked_roi = Some(RotatedRoi {
                    size: roi.size * 1.15,
                    ..roi
                });
            } else {
                self.tracked_roi = None;
                self.track_miss_frames = 0;
            }
        }

        // 2. 跟踪丢失时运行阶段一：手掌检测（输出带旋转角度的 ROI）
        let Some(palm_roi) = self.run_palm_detection(frame)? else {
            return Ok(None);
        };

        // 3. 运行阶段二：旋转对齐裁剪 + 21 关键点推理
        if let Some(hand) = self.run_landmark_on_roi(frame, palm_roi)? {
            self.tracked_roi = Some(rotated_roi_from_landmarks(
                &hand.landmarks,
                frame.width(),
                frame.height(),
            ));
            self.track_miss_frames = 0;
            return Ok(Some(hand));
        }

        Ok(None)
    }

    fn run_palm_detection(&mut self, frame: &RgbImage) -> Result<Option<RotatedRoi>> {
        let (letterboxed, scale, pad_x, pad_y) = letterbox_square(frame, PALM_INPUT_SIZE as u32);
        let input_tensor = image_to_tensor(&letterboxed, self.palm_layout)?;
        let outputs = self.palm_session.run(ort::inputs![input_tensor])?;

        // 自动定位 regressors ([1, 2016, 18]) 与 scores ([1, 2016, 1])
        let mut regressors: Option<Vec<f32>> = None;
        let mut scores: Option<Vec<f32>> = None;
        for (_, value) in outputs.iter() {
            if let Ok((shape, data)) = value.try_extract_tensor::<f32>() {
                let len = data.len();
                if len == self.anchors.len() * 18 || (shape.len() >= 2 && shape.last() == Some(&18))
                {
                    regressors = Some(data.to_vec());
                } else if len == self.anchors.len() || (shape.len() >= 2 && shape.last() == Some(&1))
                {
                    scores = Some(data.to_vec());
                }
            }
        }

        let regressors =
            regressors.ok_or_else(|| anyhow!("手掌检测模型输出缺少回归张量 ([1, 2016, 18])"))?;
        let scores =
            scores.ok_or_else(|| anyhow!("手掌检测模型输出缺少置信度张量 ([1, 2016, 1])"))?;

        let mut best: Option<PalmCandidate> = None;
        let inv_size = 1.0 / PALM_INPUT_SIZE as f32;
        let to_orig_px_x = |nx: f32| -> f32 { (nx * PALM_INPUT_SIZE as f32 - pad_x) / scale };
        let to_orig_px_y = |ny: f32| -> f32 { (ny * PALM_INPUT_SIZE as f32 - pad_y) / scale };

        for (i, anchor) in self.anchors.iter().enumerate() {
            if i >= scores.len() || (i + 1) * 18 > regressors.len() {
                break;
            }
            let score = sigmoid(scores[i]);
            if score < self.palm_threshold {
                continue;
            }
            if best.is_some_and(|b| score <= b.score) {
                continue;
            }

            let base = i * 18;
            let cx_n = anchor.cx + regressors[base] * inv_size;
            let cy_n = anchor.cy + regressors[base + 1] * inv_size;
            let w_n = (regressors[base + 2] * inv_size).abs();
            let h_n = (regressors[base + 3] * inv_size).abs();

            // 严格对齐 opencv_zoo mp_handpose.py：
            // 关键点 0 = 手腕中心 (PALM_BASE)，关键点 2 = 中指指根 (MIDDLE_FINGER_BASE)
            let kp0_x = to_orig_px_x(anchor.cx + regressors[base + 4] * inv_size);
            let kp0_y = to_orig_px_y(anchor.cy + regressors[base + 5] * inv_size);
            let kp2_x = to_orig_px_x(anchor.cx + regressors[base + 8] * inv_size);
            let kp2_y = to_orig_px_y(anchor.cy + regressors[base + 9] * inv_size);

            // 计算手部朝向角度，使手掌旋转后手指竖直朝上（-Y 方向）
            let rotation = normalize_angle(FRAC_PI_2 - (kp0_y - kp2_y).atan2(kp2_x - kp0_x));

            let palm_cx = to_orig_px_x(cx_n);
            let palm_cy = to_orig_px_y(cy_n);
            let palm_w = w_n * PALM_INPUT_SIZE as f32 / scale;
            let palm_h = h_n * PALM_INPUT_SIZE as f32 / scale;
            let palm_size = palm_w.max(palm_h).max(24.0);

            // 沿手掌朝向（手指方向）前移 0.45 倍手掌长度，并按官方 2.9 倍放大覆盖整只手与指尖
            let shift = -0.45 * palm_size;
            let (sin_r, cos_r) = rotation.sin_cos();
            let roi_cx = palm_cx - shift * sin_r;
            let roi_cy = palm_cy + shift * cos_r;
            let roi_size = (palm_size * 2.9).max(96.0);

            best = Some(PalmCandidate {
                roi: RotatedRoi {
                    cx: roi_cx,
                    cy: roi_cy,
                    size: roi_size,
                    rotation,
                },
                score,
            });
        }

        Ok(best.map(|b| b.roi))
    }

    fn run_landmark_on_roi(
        &mut self,
        frame: &RgbImage,
        roi: RotatedRoi,
    ) -> Result<Option<HandDetection>> {
        if roi.size < 24.0 {
            return Ok(None);
        }

        // 一步完成旋转对齐 + 裁剪 + 缩放到 224x224（极速逆仿射采样，零中间大图分配）
        let aligned = warp_rotated_square(frame, roi, LANDMARK_INPUT_SIZE as u32);
        let input_tensor = image_to_tensor(&aligned, self.landmark_layout)?;
        let outputs = self.landmark_session.run(ort::inputs![input_tensor])?;

        // 精准区分图像平面 21 关键点 (landmarks, 值域 [0..224]) 与 3D 世界坐标 (world_landmarks)
        // 以及手部存在置信度 (conf/Identity_1) 与左右手分数 (handedness/Identity_2)
        let mut raw_landmarks: Option<Vec<f32>> = None;
        let mut fallback_landmarks: Option<Vec<f32>> = None;
        let mut named_score: Option<f32> = None;
        let mut scalar_outputs: Vec<(String, f32)> = Vec::new();

        for (name, value) in outputs.iter() {
            let lower = name.to_ascii_lowercase();
            if let Ok((_, data)) = value.try_extract_tensor::<f32>() {
                if data.len() == 63 {
                    let max_abs = data.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
                    if !lower.contains("world") && (max_abs > 1.5 || raw_landmarks.is_none()) {
                        raw_landmarks = Some(data.to_vec());
                    } else if fallback_landmarks.is_none() {
                        fallback_landmarks = Some(data.to_vec());
                    }
                } else if data.len() == 1 {
                    let s = data[0];
                    let prob = if (0.0..=1.0).contains(&s) { s } else { sigmoid(s) };
                    if lower.contains("conf") || lower.contains("score") || lower.contains("flag") {
                        named_score = Some(prob);
                    } else if !lower.contains("hand") && !lower.contains("lr") {
                        scalar_outputs.push((lower, prob));
                    }
                }
            }
        }

        let raw_landmarks = raw_landmarks
            .or(fallback_landmarks)
            .ok_or_else(|| anyhow!("手部关键点模型缺少 21x3 关键点输出"))?;

        let score = named_score.unwrap_or_else(|| {
            if let Some((_, p)) = scalar_outputs.iter().find(|(n, _)| n.ends_with("_1")) {
                *p
            } else if let Some((_, p)) = scalar_outputs.first() {
                *p
            } else {
                1.0
            }
        });
        if score < self.landmark_threshold {
            return Ok(None);
        }

        // 兼容输出像素坐标 [0, 224] 与归一化坐标 [0, 1]
        let max_xy = raw_landmarks
            .chunks_exact(3)
            .map(|c| c[0].abs().max(c[1].abs()))
            .fold(0.0_f32, f32::max);
        let coord_scale = if max_xy > 2.0 {
            1.0 / LANDMARK_INPUT_SIZE as f32
        } else {
            1.0
        };

        let fw = frame.width().max(1) as f32;
        let fh = frame.height().max(1) as f32;
        let (sin_r, cos_r) = roi.rotation.sin_cos();

        let mut landmarks = [Point3D {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }; 21];
        let mut x_min = 1.0_f32;
        let mut y_min = 1.0_f32;
        let mut x_max = 0.0_f32;
        let mut y_max = 0.0_f32;

        for (i, chunk) in raw_landmarks.chunks_exact(3).enumerate() {
            // 相对 224x224 中心的局部像素偏移
            let lx = (chunk[0] * coord_scale - 0.5) * roi.size;
            let ly = (chunk[1] * coord_scale - 0.5) * roi.size;
            let lz = chunk[2] * coord_scale;

            // 逆旋转映射回原图像素坐标
            let orig_x = roi.cx + lx * cos_r - ly * sin_r;
            let orig_y = roi.cy + lx * sin_r + ly * cos_r;

            let nx = (orig_x / fw).clamp(0.0, 1.0);
            let ny = (orig_y / fh).clamp(0.0, 1.0);
            landmarks[i] = Point3D {
                x: nx,
                y: ny,
                z: lz,
            };

            x_min = x_min.min(nx);
            y_min = y_min.min(ny);
            x_max = x_max.max(nx);
            y_max = y_max.max(ny);
        }

        Ok(Some(HandDetection {
            landmarks,
            score,
            roi: BoundingBox {
                x_min,
                y_min,
                x_max,
                y_max,
            },
        }))
    }
}

/// 一步完成旋转对齐裁剪 + 缩放到 target x target（纯 Rust 逆仿射最近邻采样，极快且越界自动补黑）
fn warp_rotated_square(frame: &RgbImage, roi: RotatedRoi, target: u32) -> RgbImage {
    let fw = frame.width() as i32;
    let fh = frame.height() as i32;
    let src = frame.as_raw();
    let stride = frame.width() as usize * 3;

    let t = target as usize;
    let mut out = vec![0u8; t * t * 3];
    let (sin_r, cos_r) = roi.rotation.sin_cos();
    let step = roi.size / target as f32;
    let half_t = target as f32 * 0.5;

    for dy in 0..t {
        let ly = (dy as f32 + 0.5 - half_t) * step;
        let row_cx = roi.cx - ly * sin_r;
        let row_cy = roi.cy + ly * cos_r;
        let out_row = dy * t * 3;

        for dx in 0..t {
            let lx = (dx as f32 + 0.5 - half_t) * step;
            let sx = (row_cx + lx * cos_r).round() as i32;
            let sy = (row_cy + lx * sin_r).round() as i32;

            if sx >= 0 && sx < fw && sy >= 0 && sy < fh {
                let s_idx = sy as usize * stride + sx as usize * 3;
                let d_idx = out_row + dx * 3;
                out[d_idx] = src[s_idx];
                out[d_idx + 1] = src[s_idx + 1];
                out[d_idx + 2] = src[s_idx + 2];
            }
        }
    }

    RgbImage::from_raw(target, target, out).expect("warp_rotated_square 尺寸固定有效")
}

/// 基于上一帧 21 关键点生成下一帧的旋转跟踪 ROI（对齐 MediaPipe 官方 HAND_BOX_ENLARGE = 1.85）
fn rotated_roi_from_landmarks(landmarks: &[Point3D; 21], frame_w: u32, frame_h: u32) -> RotatedRoi {
    let fw = frame_w.max(1) as f32;
    let fh = frame_h.max(1) as f32;

    // 手腕(0) -> 中指指根(9) 决定手部朝向
    let w_x = landmarks[0].x * fw;
    let w_y = landmarks[0].y * fh;
    let m_x = landmarks[9].x * fw;
    let m_y = landmarks[9].y * fh;
    let rotation = normalize_angle(FRAC_PI_2 - (w_y - m_y).atan2(m_x - w_x));

    // 在旋转对齐后的局部坐标系中求 21 点精确包围盒
    let (sin_r, cos_r) = rotation.sin_cos();
    let mut min_lx = f32::INFINITY;
    let mut max_lx = f32::NEG_INFINITY;
    let mut min_ly = f32::INFINITY;
    let mut max_ly = f32::NEG_INFINITY;

    for p in landmarks {
        let px = p.x * fw;
        let py = p.y * fh;
        let lx = px * cos_r + py * sin_r;
        let ly = -px * sin_r + py * cos_r;
        min_lx = min_lx.min(lx);
        max_lx = max_lx.max(lx);
        min_ly = min_ly.min(ly);
        max_ly = max_ly.max(ly);
    }

    let box_w = max_lx - min_lx;
    let box_h = max_ly - min_ly;
    let center_lx = (min_lx + max_lx) * 0.5;
    let center_ly = (min_ly + max_ly) * 0.5 - 0.08 * box_h;

    let cx = center_lx * cos_r - center_ly * sin_r;
    let cy = center_lx * sin_r + center_ly * cos_r;
    let size = (box_w.max(box_h) * 1.85).max(96.0);

    RotatedRoi {
        cx,
        cy,
        size,
        rotation,
    }
}

fn lerp_rotated_roi(a: RotatedRoi, b: RotatedRoi, alpha: f32) -> RotatedRoi {
    // 静止滞回锁：当手部中心位移 < 10px、尺寸变化 < 10px 且旋转角变化 < 6° 时极慢更新裁剪框，
    // 彻底斩断「关键点微抖 -> 裁剪框微抖 -> 关键点更大抖动」的自激震荡闭环！
    let dist_px = (b.cx - a.cx).hypot(b.cy - a.cy);
    let size_diff = (b.size - a.size).abs();
    let diff_r = normalize_angle(b.rotation - a.rotation);

    let t = if dist_px < 10.0 && size_diff < 10.0 && diff_r.abs() < 0.10 {
        0.06
    } else {
        alpha.clamp(0.0, 1.0)
    };

    RotatedRoi {
        cx: a.cx + (b.cx - a.cx) * t,
        cy: a.cy + (b.cy - a.cy) * t,
        size: a.size + (b.size - a.size) * t,
        rotation: normalize_angle(a.rotation + diff_r * t),
    }
}

#[inline]
fn normalize_angle(angle: f32) -> f32 {
    let mut a = angle;
    while a > std::f32::consts::PI {
        a -= TAU;
    }
    while a < -std::f32::consts::PI {
        a += TAU;
    }
    a
}

fn build_session(path: &Path, intra_threads: usize) -> Result<Session> {
    let mut builder = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?;
    if intra_threads > 0 {
        builder = builder.with_intra_threads(intra_threads)?;
    }
    Ok(builder.commit_from_file(path)?)
}

fn detect_layout(session: &Session) -> TensorLayout {
    if let Some(input) = session.inputs.first() {
        if let Some(shape) = input.input_type.tensor_shape() {
            if shape.len() == 4 && shape[3] == 3 {
                return TensorLayout::Nhwc;
            }
        }
    }
    TensorLayout::Nchw
}

fn image_to_tensor(img: &RgbImage, layout: TensorLayout) -> Result<Tensor<f32>> {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let raw = img.as_raw();
    let inv_255 = 1.0 / 255.0;

    match layout {
        TensorLayout::Nhwc => {
            let mut data = Vec::with_capacity(h * w * 3);
            for &px in raw {
                data.push(px as f32 * inv_255);
            }
            Ok(Tensor::from_array(([1, h, w, 3], data))?)
        }
        TensorLayout::Nchw => {
            let plane = h * w;
            let mut data = vec![0.0_f32; 3 * plane];
            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    let base = idx * 3;
                    data[idx] = raw[base] as f32 * inv_255;
                    data[plane + idx] = raw[base + 1] as f32 * inv_255;
                    data[2 * plane + idx] = raw[base + 2] as f32 * inv_255;
                }
            }
            Ok(Tensor::from_array(([1, 3, h, w], data))?)
        }
    }
}

/// 等比缩放并居中填充为正方形，返回 (正方形图像, 缩放比, X 方向黑边像素, Y 方向黑边像素)
fn letterbox_square(frame: &RgbImage, target: u32) -> (RgbImage, f32, f32, f32) {
    let w = frame.width() as f32;
    let h = frame.height() as f32;
    let scale = (target as f32 / w).min(target as f32 / h);
    let new_w = (w * scale).round().max(1.0) as u32;
    let new_h = (h * scale).round().max(1.0) as u32;

    let resized = imageops::resize(frame, new_w, new_h, imageops::FilterType::Nearest);
    let mut canvas = RgbImage::new(target, target);
    let pad_x = (target - new_w) / 2;
    let pad_y = (target - new_h) / 2;
    imageops::overlay(&mut canvas, &resized, pad_x as i64, pad_y as i64);

    (canvas, scale, pad_x as f32, pad_y as f32)
}

/// 生成 MediaPipe BlazePalm 192x192 对应的 2016 个 SSD Anchor
fn generate_blazepalm_anchors() -> Vec<Anchor> {
    let mut anchors = Vec::with_capacity(2016);
    // Stride 8 -> 24x24, 每格 2 个 anchor (1152)
    // Stride 16 -> 12x12, 每格 6 个 anchor (864)
    let specs = [(24usize, 2usize), (12usize, 6usize)];
    for (grid, count) in specs {
        let inv = 1.0 / grid as f32;
        for y in 0..grid {
            let cy = (y as f32 + 0.5) * inv;
            for x in 0..grid {
                let cx = (x as f32 + 0.5) * inv;
                for _ in 0..count {
                    anchors.push(Anchor { cx, cy });
                }
            }
        }
    }
    anchors
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-40.0, 40.0)).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn test_warp_rotated_square_and_inverse_mapping() {
        let mut frame = RgbImage::new(320, 240);
        // 在原图 (190, 100) 放一个 5x5 亮红色标记块，测试旋转采样与逆旋转还原闭环
        let target_x = 190.0_f32;
        let target_y = 100.0_f32;
        for dy in -2..=2 {
            for dx in -2..=2 {
                frame.put_pixel(
                    (target_x as i32 + dx) as u32,
                    (target_y as i32 + dy) as u32,
                    Rgb([255, 0, 0]),
                );
            }
        }

        for deg in [0.0_f32, 30.0, -45.0, 90.0] {
            let roi = RotatedRoi {
                cx: 160.0,
                cy: 120.0,
                size: 140.0,
                rotation: deg.to_radians(),
            };
            let warped = warp_rotated_square(&frame, roi, 224);

            // 找到 warped 图像中红色标记的质心
            let mut sum_x = 0.0_f32;
            let mut sum_y = 0.0_f32;
            let mut count = 0.0_f32;
            for y in 0..224 {
                for x in 0..224 {
                    if warped.get_pixel(x, y)[0] > 200 {
                        sum_x += x as f32 + 0.5;
                        sum_y += y as f32 + 0.5;
                        count += 1.0;
                    }
                }
            }
            assert!(count >= 4.0, "角度 {deg}° 应能采样到红色标记块");
            let wx = sum_x / count;
            let wy = sum_y / count;

            // 使用与 run_landmark_on_roi 完全一致的逆旋转公式还原回原图坐标
            let (sin_r, cos_r) = roi.rotation.sin_cos();
            let lx = (wx / 224.0 - 0.5) * roi.size;
            let ly = (wy / 224.0 - 0.5) * roi.size;
            let restored_x = roi.cx + lx * cos_r - ly * sin_r;
            let restored_y = roi.cy + lx * sin_r + ly * cos_r;

            let err = ((restored_x - target_x).powi(2) + (restored_y - target_y).powi(2)).sqrt();
            assert!(
                err < 2.0,
                "角度 {deg}° 逆旋转还原误差过大: err={err:.2}px (got=({restored_x:.1},{restored_y:.1}))"
            );
        }
    }
}
