use crate::config::CameraConfig;
use anyhow::{anyhow, Context, Result};
use image::{imageops, RgbImage};
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{
    CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType, Resolution,
};
use nokhwa::Camera;

pub struct Webcam {
    camera: Camera,
    flip_horizontal: bool,
    width: u32,
    height: u32,
}

impl Webcam {
    pub fn open(cfg: &CameraConfig) -> Result<Self> {
        let index = CameraIndex::Index(cfg.index);
        let preferred = RequestedFormat::new::<RgbFormat>(RequestedFormatType::Closest(
            CameraFormat::new(
                Resolution::new(cfg.width, cfg.height),
                FrameFormat::MJPEG,
                cfg.fps,
            ),
        ));

        let mut camera = Camera::new(index.clone(), preferred)
            .or_else(|_| {
                let fallback =
                    RequestedFormat::new::<RgbFormat>(RequestedFormatType::AbsoluteHighestFrameRate);
                Camera::new(index, fallback)
            })
            .with_context(|| format!("无法打开索引为 {} 的摄像头", cfg.index))?;

        camera
            .open_stream()
            .context("无法启动摄像头视频流，请检查摄像头权限或是否被其他程序占用")?;

        let res = camera.resolution();
        Ok(Self {
            camera,
            flip_horizontal: cfg.flip_horizontal,
            width: res.width_x,
            height: res.height_y,
        })
    }

    pub fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn set_flip_horizontal(&mut self, flip: bool) {
        self.flip_horizontal = flip;
    }

    /// 采集一帧 RGB 图像，并根据配置执行水平镜像翻转
    pub fn capture_rgb(&mut self) -> Result<RgbImage> {
        let frame = self.camera.frame().context("读取摄像头帧失败")?;
        let decoded = frame
            .decode_image::<RgbFormat>()
            .context("摄像头帧解码为 RGB 失败")?;

        let w = decoded.width();
        let h = decoded.height();
        self.width = w;
        self.height = h;

        // 通过原始字节缓冲区桥接 nokhwa 内部 image 版本与主工程 image 0.25
        let mut rgb = RgbImage::from_raw(w, h, decoded.into_raw())
            .ok_or_else(|| anyhow!("RGB 图像缓冲区尺寸异常: {}x{}", w, h))?;

        if self.flip_horizontal {
            imageops::flip_horizontal_in_place(&mut rgb);
        }
        Ok(rgb)
    }
}
