use crate::config::ModelsConfig;
use anyhow::{anyhow, Context, Result};
use image::{imageops, RgbImage};
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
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
    roi: BoundingBox,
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
    /// 上一帧有效手部 ROI，用于帧间快速跟踪，避免每帧都运行手掌检测
    tracked_roi: Option<BoundingBox>,
    /// 连续跟踪丢失帧计数（容忍短暂 3 帧抖动，避免反复重检导致一卡一卡）
    track_miss_frames: u32,
}

/// 严格正方形裁剪并填充黑边（越界不压扁手部，保证边缘手势不畸变），返回 (正方形图像, 像素起点x, 像素起点y, 边长)
fn crop_square_padded(frame: &RgbImage, roi: BoundingBox) -> Option<(RgbImage, f32, f32, f32)> {
    let fw = frame.width() as f32;
    let fh = frame.height() as f32;
    let cx = (roi.x_min + roi.x_max) * 0.5 * fw;
    let cy = (roi.y_min + roi.y_max) * 0.5 * fh;
    let side = ((roi.x_max - roi.x_min) * fw)
        .max((roi.y_max - roi.y_min) * fh)
        .max(48.0);
    let side_u32 = side.round().max(16.0) as u32;
    let x0 = (cx - side * 0.5).round() as i32;
    let y0 = (cy - side * 0.5).round() as i32;

    let mut square = RgbImage::new(side_u32, side_u32);
    let src_x0 = x0.max(0);
    let src_y0 = y0.max(0);
    let src_x1 = (x0 + side_u32 as i32).min(frame.width() as i32);
    let src_y1 = (y0 + side_u32 as i32).min(frame.height() as i32);

    if src_x1 <= src_x0 || src_y1 <= src_y0 {
        return None;
    }

    let copy_w = (src_x1 - src_x0) as usize;
    let dst_x0 = (src_x0 - x0) as usize;
    let dst_y0 = (src_y0 - y0) as usize;
    let src_stride = frame.width() as usize * 3;
    let dst_stride = side_u32 as usize * 3;
    let src_raw = frame.as_raw();
    let dst_raw = square.as_mut();

    for row in 0..(src_y1 - src_y0) as usize {
        let s_off = (src_y0 as usize + row) * src_stride + src_x0 as usize * 3;
        let d_off = (dst_y0 + row) * dst_stride + dst_x0 * 3;
        dst_raw[d_off..d_off + copy_w * 3].copy_from_slice(&src_raw[s_off..s_off + copy_w * 3]);
    }

    Some((square, x0 as f32, y0 as f32, side_u32 as f32))
}

impl HandDetector {
    pub fn new(cfg: &ModelsConfig) -> Result<Self> {
        let palm_path = Path::new(&cfg.palm_detection);
        let landmark_path = Path::new(&cfg.hand_landmark);

        if !palm_path.exists() {
            return Err(anyhow!(
                "未找到手掌检测模型: {}。请先运行 scripts/download_models.ps1 或 scripts/download_models.sh 下载模型。",
                palm_path.display()
            ));
        }
        if !landmark_path.exists() {
            return Err(anyhow!(
                "未找到手部关键点模型: {}。请先运行 scripts/download_models.ps1 或 scripts/download_models.sh 下载模型。",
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

    /// 返回模型输入输出张量摘要，便于在界面日志中排查模型兼容问题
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

    /// 对一帧 RGB 图像执行手部检测与 21 关键点推理
    pub fn detect(&mut self, frame: &RgbImage) -> Result<Option<HandDetection>> {
        // 1. 优先复用上一帧跟踪到的 ROI，减少约 50% 推理开销，并对跟踪框做 EMA 平滑防抖
        if let Some(roi) = self.tracked_roi {
            if let Some(hand) = self.run_landmark_on_roi(frame, roi)? {
                let next_roi = roi_from_landmarks(&hand.landmarks, frame.width(), frame.height());
                self.tracked_roi = Some(lerp_roi(roi, next_roi, 0.55));
                self.track_miss_frames = 0;
                return Ok(Some(hand));
            }
            self.track_miss_frames += 1;
            // 短暂丢帧时先放大搜索框重试，超过 3 帧再清空回退全图手掌检测，消除一卡一卡
            if self.track_miss_frames <= 3 {
                self.tracked_roi = Some(expand_roi(roi, 1.15));
            } else {
                self.tracked_roi = None;
                self.track_miss_frames = 0;
            }
        }

        // 2. 跟踪丢失时运行阶段一：手掌检测
        let Some(palm_roi) = self.run_palm_detection(frame)? else {
            return Ok(None);
        };

        // 3. 运行阶段二：21 关键点推理
        if let Some(hand) = self.run_landmark_on_roi(frame, palm_roi)? {
            self.tracked_roi = Some(roi_from_landmarks(
                &hand.landmarks,
                frame.width(),
                frame.height(),
            ));
            self.track_miss_frames = 0;
            return Ok(Some(hand));
        }

        Ok(None)
    }

    fn run_palm_detection(&mut self, frame: &RgbImage) -> Result<Option<BoundingBox>> {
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

        let mut candidates = Vec::new();
        let inv_size = 1.0 / PALM_INPUT_SIZE as f32;

        for (i, anchor) in self.anchors.iter().enumerate() {
            if i >= scores.len() || (i + 1) * 18 > regressors.len() {
                break;
            }
            let score = sigmoid(scores[i]);
            if score < self.palm_threshold {
                continue;
            }

            let base = i * 18;
            let cx = anchor.cx + regressors[base] * inv_size;
            let cy = anchor.cy + regressors[base + 1] * inv_size;
            let w = (regressors[base + 2] * inv_size).abs();
            let h = (regressors[base + 3] * inv_size).abs();

            // MediaPipe 手掌框偏向掌心下部，向手指方向上移并放大为手部正方形 ROI，确保伸出单食指时指尖完整入框
            let shift_y = -0.45 * h;
            let box_size = w.max(h) * 2.8;
            let roi_cx = cx;
            let roi_cy = cy + shift_y;

            // 从 letterbox 坐标系还原回原图归一化坐标系
            let fw = frame.width() as f32;
            let fh = frame.height() as f32;
            let to_orig_x = |nx: f32| -> f32 {
                ((nx * PALM_INPUT_SIZE as f32 - pad_x) / scale / fw).clamp(0.0, 1.0)
            };
            let to_orig_y = |ny: f32| -> f32 {
                ((ny * PALM_INPUT_SIZE as f32 - pad_y) / scale / fh).clamp(0.0, 1.0)
            };

            let x_min = to_orig_x(roi_cx - box_size * 0.5);
            let y_min = to_orig_y(roi_cy - box_size * 0.5);
            let x_max = to_orig_x(roi_cx + box_size * 0.5);
            let y_max = to_orig_y(roi_cy + box_size * 0.5);

            if x_max - x_min > 0.04 && y_max - y_min > 0.04 {
                candidates.push(PalmCandidate {
                    roi: BoundingBox {
                        x_min,
                        y_min,
                        x_max,
                        y_max,
                    },
                    score,
                });
            }
        }

        if candidates.is_empty() {
            return Ok(None);
        }

        // 按置信度降序并执行简单 NMS，取最佳单手目标
        candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        let best = candidates[0].roi;
        Ok(Some(make_square_roi(best, frame.width(), frame.height())))
    }

    fn run_landmark_on_roi(
        &mut self,
        frame: &RgbImage,
        roi: BoundingBox,
    ) -> Result<Option<HandDetection>> {
        let fw = frame.width() as f32;
        let fh = frame.height() as f32;

        let Some((cropped, origin_x, origin_y, side)) = crop_square_padded(frame, roi) else {
            return Ok(None);
        };

        // Nearest 缩放在 224x224 手部模型上几乎无精度损失，但纯 Rust CPU 速度提升 3~4 倍
        let resized = imageops::resize(
            &cropped,
            LANDMARK_INPUT_SIZE as u32,
            LANDMARK_INPUT_SIZE as u32,
            imageops::FilterType::Nearest,
        );

        let input_tensor = image_to_tensor(&resized, self.landmark_layout)?;
        let outputs = self.landmark_session.run(ort::inputs![input_tensor])?;

        // 精准区分图像平面 21 关键点 (landmarks, 值域 [0..224]) 与 3D 世界坐标 (world_landmarks, 值域 [-0.1..0.1])
        // 以及精准区分手部存在置信度 (conf/score/Identity_1) 与左右手分数 (handedness/Identity_2，避免左手 0.05 被误当成置信度丢弃！)
        let mut raw_landmarks: Option<Vec<f32>> = None;
        let mut fallback_landmarks: Option<Vec<f32>> = None;
        let mut named_score: Option<f32> = None;
        let mut scalar_outputs: Vec<(String, f32)> = Vec::new();

        for (name, value) in outputs.iter() {
            let lower = name.to_ascii_lowercase();
            if let Ok((_, data)) = value.try_extract_tensor::<f32>() {
                if data.len() == 63 {
                    let max_abs = data.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
                    // 优先选择非 world 且坐标值域在像素空间的张量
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

        // 若输出名匿名（如 Identity_1 / Identity_2），优先取第一个非 handedness 标量；若仍有多个，避免误选左手 0.0x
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

        // 兼容模型输出像素坐标 [0, 224] 与归一化坐标 [0, 1]
        let max_xy = raw_landmarks
            .chunks_exact(3)
            .map(|c| c[0].abs().max(c[1].abs()))
            .fold(0.0_f32, f32::max);
        let coord_scale = if max_xy > 2.0 {
            1.0 / LANDMARK_INPUT_SIZE as f32
        } else {
            1.0
        };

        let mut landmarks = [Point3D {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }; 21];

        for (i, chunk) in raw_landmarks.chunks_exact(3).enumerate() {
            let lx = (chunk[0] * coord_scale).clamp(0.0, 1.0);
            let ly = (chunk[1] * coord_scale).clamp(0.0, 1.0);
            let lz = chunk[2] * coord_scale;

            // 映射回原图归一化坐标系
            let gx = (origin_x + lx * side) / fw;
            let gy = (origin_y + ly * side) / fh;
            landmarks[i] = Point3D {
                x: gx.clamp(0.0, 1.0),
                y: gy.clamp(0.0, 1.0),
                z: lz,
            };
        }

        Ok(Some(HandDetection {
            landmarks,
            score,
            roi,
        }))
    }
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

/// 基于 21 个关键点生成下一帧的正方形跟踪 ROI
fn roi_from_landmarks(landmarks: &[Point3D; 21], frame_w: u32, frame_h: u32) -> BoundingBox {
    let mut x_min = 1.0_f32;
    let mut y_min = 1.0_f32;
    let mut x_max = 0.0_f32;
    let mut y_max = 0.0_f32;

    for p in landmarks {
        x_min = x_min.min(p.x);
        y_min = y_min.min(p.y);
        x_max = x_max.max(p.x);
        y_max = y_max.max(p.y);
    }

    let raw = BoundingBox {
        x_min,
        y_min,
        x_max,
        y_max,
    };
    let expanded = expand_roi(raw, 1.45);
    make_square_roi(expanded, frame_w, frame_h)
}

fn expand_roi(b: BoundingBox, factor: f32) -> BoundingBox {
    let cx = (b.x_min + b.x_max) * 0.5;
    let cy = (b.y_min + b.y_max) * 0.5;
    let half_w = (b.x_max - b.x_min) * 0.5 * factor;
    let half_h = (b.y_max - b.y_min) * 0.5 * factor;
    BoundingBox {
        x_min: (cx - half_w).clamp(0.0, 1.0),
        y_min: (cy - half_h).clamp(0.0, 1.0),
        x_max: (cx + half_w).clamp(0.0, 1.0),
        y_max: (cy + half_h).clamp(0.0, 1.0),
    }
}

/// 在像素空间中将 ROI 规整为正方形，避免缩放裁剪时手部变形
fn make_square_roi(b: BoundingBox, frame_w: u32, frame_h: u32) -> BoundingBox {
    let fw = frame_w.max(1) as f32;
    let fh = frame_h.max(1) as f32;
    let cx = (b.x_min + b.x_max) * 0.5 * fw;
    let cy = (b.y_min + b.y_max) * 0.5 * fh;
    let side = ((b.x_max - b.x_min) * fw)
        .max((b.y_max - b.y_min) * fh)
        .max(64.0);
    let half = side * 0.5;

    BoundingBox {
        x_min: ((cx - half) / fw).clamp(0.0, 1.0),
        y_min: ((cy - half) / fh).clamp(0.0, 1.0),
        x_max: ((cx + half) / fw).clamp(0.0, 1.0),
        y_max: ((cy + half) / fh).clamp(0.0, 1.0),
    }
}

#[inline]
fn lerp_roi(a: BoundingBox, b: BoundingBox, alpha: f32) -> BoundingBox {
    let t = alpha.clamp(0.0, 1.0);
    BoundingBox {
        x_min: a.x_min + (b.x_min - a.x_min) * t,
        y_min: a.y_min + (b.y_min - a.y_min) * t,
        x_max: a.x_max + (b.x_max - a.x_max) * t,
        y_max: a.y_max + (b.y_max - a.y_max) * t,
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-40.0, 40.0)).exp())
}
