use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub camera: CameraConfig,
    pub models: ModelsConfig,
    pub cursor: CursorConfig,
    pub gesture: GestureConfig,
    pub preview: PreviewConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            camera: CameraConfig::default(),
            models: ModelsConfig::default(),
            cursor: CursorConfig::default(),
            gesture: GestureConfig::default(),
            preview: PreviewConfig::default(),
        }
    }
}

impl AppConfig {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let content = fs::read_to_string(path)
            .with_context(|| format!("无法读取配置文件: {}", path.display()))?;
        let cfg: Self = toml::from_str(&content)
            .with_context(|| format!("配置文件解析失败: {}", path.display()))?;
        Ok(cfg)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let content = toml::to_string_pretty(self).context("序列化配置失败")?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).ok();
            }
        }
        fs::write(path, content)
            .with_context(|| format!("无法写入配置文件: {}", path.display()))?;
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraConfig {
    pub index: u32,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub flip_horizontal: bool,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            index: 0,
            width: 640,
            height: 480,
            fps: 30,
            flip_horizontal: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelsConfig {
    pub palm_detection: String,
    pub hand_landmark: String,
    pub palm_score_threshold: f32,
    pub landmark_score_threshold: f32,
    pub intra_threads: usize,
}

impl Default for ModelsConfig {
    fn default() -> Self {
        Self {
            palm_detection: "models/palm_detection_mediapipe_2023feb.onnx".to_string(),
            hand_landmark: "models/handpose_estimation_mediapipe_2023feb.onnx".to_string(),
            palm_score_threshold: 0.50,
            landmark_score_threshold: 0.50,
            intra_threads: 2,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CursorConfig {
    pub roi_ratio: f32,
    pub deadzone: f32,
    pub sensitivity: f32,
    pub filter_min_cutoff: f32,
    pub filter_beta: f32,
    pub filter_d_cutoff: f32,
}

impl Default for CursorConfig {
    fn default() -> Self {
        Self {
            roi_ratio: 0.65,
            deadzone: 0.0025,
            sensitivity: 1.0,
            filter_min_cutoff: 1.2,
            filter_beta: 0.025,
            filter_d_cutoff: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GestureConfig {
    pub debounce_frames: u32,
    pub pinch_enter_ratio: f32,
    pub pinch_exit_ratio: f32,
    pub drag_hold_ms: u64,
    pub double_click_ms: u64,
    pub right_click_cooldown_ms: u64,
    pub scroll_finger_gap_ratio: f32,
    pub scroll_sensitivity: f32,
    pub scroll_invert: bool,
    pub pause_hold_ms: u64,
    pub hand_lost_release_ms: u64,
}

impl Default for GestureConfig {
    fn default() -> Self {
        Self {
            debounce_frames: 3,
            pinch_enter_ratio: 0.34,
            pinch_exit_ratio: 0.44,
            drag_hold_ms: 260,
            double_click_ms: 420,
            right_click_cooldown_ms: 550,
            scroll_finger_gap_ratio: 0.32,
            scroll_sensitivity: 22.0,
            scroll_invert: false,
            pause_hold_ms: 1500,
            hand_lost_release_ms: 350,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PreviewConfig {
    pub enabled: bool,
    pub title: String,
}

impl Default for PreviewConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            title: "Rust Gesture Mouse - 调试预览 (ESC 退出)".to_string(),
        }
    }
}
