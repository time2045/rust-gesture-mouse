use crate::config::ModelsConfig;
use anyhow::{anyhow, Context, Result};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use std::time::Duration;

const PALM_MODEL_PATH: &str =
    "opencv/palm_detection_mediapipe/resolve/main/palm_detection_mediapipe_2023feb.onnx";
const LANDMARK_MODEL_PATH: &str =
    "opencv/handpose_estimation_mediapipe/resolve/main/handpose_estimation_mediapipe_2023feb.onnx";

/// 优先尝试国内镜像，失败自动回退到 HuggingFace 官方源
const MIRROR_HOSTS: &[&str] = &["https://hf-mirror.com", "https://huggingface.co"];

#[derive(Debug, Clone)]
pub struct DownloadProgress {
    pub current_file: String,
    pub file_index: usize,
    pub total_files: usize,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
}

impl DownloadProgress {
    pub fn fraction(&self) -> f32 {
        let base = (self.file_index as f32) / (self.total_files.max(1) as f32);
        let file_part = match self.total_bytes {
            Some(total) if total > 0 => {
                (self.downloaded_bytes as f32 / total as f32).clamp(0.0, 1.0)
            }
            _ => 0.0,
        };
        (base + file_part / self.total_files.max(1) as f32).clamp(0.0, 1.0)
    }
}

/// 检查两个 ONNX 模型是否均已存在且非空
pub fn models_ready(cfg: &ModelsConfig) -> bool {
    file_non_empty(Path::new(&cfg.palm_detection))
        && file_non_empty(Path::new(&cfg.hand_landmark))
}

fn file_non_empty(path: &Path) -> bool {
    fs::metadata(path)
        .map(|m| m.is_file() && m.len() > 1024)
        .unwrap_or(false)
}

/// 流式下载缺失的 ONNX 模型，支持镜像回退与实时进度回调
pub fn download_missing_models<F>(cfg: &ModelsConfig, mut on_progress: F) -> Result<()>
where
    F: FnMut(DownloadProgress),
{
    let items = [
        ("手掌检测模型", PALM_MODEL_PATH, Path::new(&cfg.palm_detection)),
        ("21关键点模型", LANDMARK_MODEL_PATH, Path::new(&cfg.hand_landmark)),
    ];

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(12))
        .timeout_read(Duration::from_secs(90))
        .build();

    let total_files = items.len();
    for (idx, (label, rel_path, dest)) in items.iter().enumerate() {
        if file_non_empty(dest) {
            on_progress(DownloadProgress {
                current_file: format!("{label} (已就绪)"),
                file_index: idx + 1,
                total_files,
                downloaded_bytes: 1,
                total_bytes: Some(1),
            });
            continue;
        }

        if let Some(parent) = dest.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("无法创建模型目录: {}", parent.display()))?;
            }
        }

        let mut last_err = None;
        let mut resp_opt = None;
        for host in MIRROR_HOSTS {
            let url = format!("{host}/{rel_path}");
            match agent.get(&url).call() {
                Ok(r) => {
                    resp_opt = Some(r);
                    break;
                }
                Err(e) => {
                    last_err = Some(format!("{host}: {e}"));
                }
            }
        }

        let resp = resp_opt.ok_or_else(|| {
            anyhow!(
                "下载 {label} 失败（已尝试镜像与官方源）: {}",
                last_err.unwrap_or_default()
            )
        })?;

        let total_bytes = resp
            .header("Content-Length")
            .and_then(|v| v.parse::<u64>().ok());

        let tmp_path = dest.with_extension("onnx.part");
        let mut out = File::create(&tmp_path)
            .with_context(|| format!("无法创建临时文件: {}", tmp_path.display()))?;
        let mut reader = resp.into_reader();
        let mut buf = [0u8; 32 * 1024];
        let mut downloaded = 0u64;

        loop {
            let n = reader
                .read(&mut buf)
                .with_context(|| format!("读取 {label} 下载流失败"))?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])
                .with_context(|| format!("写入 {label} 失败"))?;
            downloaded += n as u64;

            on_progress(DownloadProgress {
                current_file: (*label).to_string(),
                file_index: idx,
                total_files,
                downloaded_bytes: downloaded,
                total_bytes,
            });
        }

        out.flush()?;
        drop(out);
        fs::rename(&tmp_path, dest)
            .with_context(|| format!("保存模型文件失败: {}", dest.display()))?;
    }

    Ok(())
}
