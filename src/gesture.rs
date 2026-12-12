use crate::config::{CursorConfig, CursorMode, GestureConfig, SwipePreset};
use crate::detector::Point3D;
use std::f32::consts::PI;
use std::time::{Duration, Instant};

// MediaPipe 21 手部关键点索引
const WRIST: usize = 0;
const THUMB_MCP: usize = 2;
const THUMB_IP: usize = 3;
const THUMB_TIP: usize = 4;
const INDEX_MCP: usize = 5;
const INDEX_PIP: usize = 6;
const INDEX_DIP: usize = 7;
const INDEX_TIP: usize = 8;
const MIDDLE_MCP: usize = 9;
const MIDDLE_PIP: usize = 10;
const MIDDLE_TIP: usize = 12;
const RING_PIP: usize = 14;
const RING_TIP: usize = 16;
const PINKY_MCP: usize = 17;
const PINKY_PIP: usize = 18;
const PINKY_TIP: usize = 20;

/// 识别出的高层手势语义（用于状态机与调试预览显示）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GestureKind {
    None,
    Move,
    LeftPinch,
    RightPinch,
    Scroll,
    ThreeFingerSwipe,
    OpenPalm,
}

impl GestureKind {
    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        match self {
            GestureKind::None => "IDLE",
            GestureKind::Move => "MOVE",
            GestureKind::LeftPinch => "LEFT_PINCH",
            GestureKind::RightPinch => "RIGHT_PINCH",
            GestureKind::Scroll => "SCROLL",
            GestureKind::ThreeFingerSwipe => "SWIPE",
            GestureKind::OpenPalm => "OPEN_PALM",
        }
    }
}

/// 输出给鼠标控制器的离散或连续动作指令
#[derive(Debug, Clone, PartialEq)]
pub enum MouseAction {
    /// 移动光标到归一化屏幕坐标 [0.0, 1.0]
    Move { x: f32, y: f32 },
    /// 相对触控板模式位移增量（归一化屏幕比例）
    MoveRelative { dx: f32, dy: f32 },
    /// 左键单击
    LeftClick,
    /// 左键双击
    LeftDoubleClick,
    /// 按下左键开始拖拽
    LeftDown,
    /// 松开左键结束拖拽
    LeftUp,
    /// 右键单击
    RightClick,
    /// 垂直滚轮滚动（正负方向由 enigo 平台与配置决定）
    Scroll(i32),
    /// 三指向左挥动快捷手势
    SwipeLeft,
    /// 三指向右挥动快捷手势
    SwipeRight,
    /// 暂停/恢复接管状态发生变化
    TogglePause(bool),
}

#[derive(Debug, Clone)]
pub struct GestureOutput {
    pub gesture: GestureKind,
    pub paused: bool,
    pub pause_progress: f32,
    pub cursor_frozen: bool,
    pub dragging: bool,
    /// 当前帧实时测量的拇指-食指捏合比例（相对掌心），供一键校准向导采样
    pub pinch_ratio: Option<f32>,
    pub actions: Vec<MouseAction>,
}

/// 一维低通滤波器（One-Euro Filter 内部组件）
#[derive(Debug, Clone)]
struct LowPassFilter {
    y: Option<f32>,
}

impl LowPassFilter {
    fn new() -> Self {
        Self { y: None }
    }

    fn reset(&mut self) {
        self.y = None;
    }

    fn filter(&mut self, value: f32, alpha: f32) -> f32 {
        let a = alpha.clamp(0.0, 1.0);
        let next = match self.y {
            Some(prev) => a * value + (1.0 - a) * prev,
            None => value,
        };
        self.y = Some(next);
        next
    }

    fn last(&self) -> Option<f32> {
        self.y
    }
}

/// One-Euro Filter（一欧元滤波器）
/// 静止时采用低截止频率消除微抖；快速移动时根据速度动态提高截止频率以降低延迟。
#[derive(Debug, Clone)]
pub struct OneEuroFilter {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x_filter: LowPassFilter,
    dx_filter: LowPassFilter,
}

impl OneEuroFilter {
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            min_cutoff: min_cutoff.max(0.01),
            beta: beta.max(0.0),
            d_cutoff: d_cutoff.max(0.01),
            x_filter: LowPassFilter::new(),
            dx_filter: LowPassFilter::new(),
        }
    }

    pub fn reset(&mut self) {
        self.x_filter.reset();
        self.dx_filter.reset();
    }

    pub fn filter(&mut self, x: f32, dt_secs: f32) -> f32 {
        let dt = dt_secs.clamp(1.0 / 240.0, 0.25);
        let dx = match self.x_filter.last() {
            Some(prev) => (x - prev) / dt,
            None => 0.0,
        };
        let ed_x = self.dx_filter.filter(dx, Self::alpha(self.d_cutoff, dt));
        let cutoff = self.min_cutoff + self.beta * ed_x.abs();
        self.x_filter.filter(x, Self::alpha(cutoff, dt))
    }

    #[inline]
    fn alpha(cutoff: f32, dt: f32) -> f32 {
        let tau = 1.0 / (2.0 * PI * cutoff);
        1.0 / (1.0 + tau / dt)
    }
}

/// 将摄像头中央有效区（ROI Padding）线性映射到全屏归一化坐标 [0.0, 1.0]
pub fn map_roi_to_screen(raw_x: f32, raw_y: f32, roi_ratio: f32, sensitivity: f32) -> (f32, f32) {
    let ratio = roi_ratio.clamp(0.30, 1.0);
    let margin = (1.0 - ratio) * 0.5;
    let norm_x = ((raw_x - margin) / ratio).clamp(0.0, 1.0);
    let norm_y = ((raw_y - margin) / ratio).clamp(0.0, 1.0);

    // 以屏幕中心 (0.5, 0.5) 为基准应用灵敏度倍率
    let sx = (0.5 + (norm_x - 0.5) * sensitivity).clamp(0.0, 1.0);
    let sy = (0.5 + (norm_y - 0.5) * sensitivity).clamp(0.0, 1.0);
    (sx, sy)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PinchState {
    Open,
    /// 捏合已开始，尚未超过拖拽阈值
    Holding { started_at: Instant },
    /// 已超过拖拽阈值，正处于左键按住拖拽状态
    Dragging,
}

/// 手势识别、多帧防抖状态机与光标平滑处理器
pub struct GestureProcessor {
    cursor_cfg: CursorConfig,
    gesture_cfg: GestureConfig,
    filter_x: OneEuroFilter,
    filter_y: OneEuroFilter,
    last_frame_at: Option<Instant>,
    last_hand_seen_at: Option<Instant>,
    last_cursor_pos: Option<(f32, f32)>,

    // 多帧防抖状态
    candidate_gesture: GestureKind,
    candidate_frames: u32,
    stable_gesture: GestureKind,

    // 迟滞捏合状态
    left_pinch_active: bool,
    right_pinch_active: bool,
    pinch_state: PinchState,
    last_left_click_at: Option<Instant>,
    last_right_click_at: Option<Instant>,

    // 滚轮状态
    last_scroll_y: Option<f32>,
    scroll_accumulator: f32,

    // 相对触控板模式参考点
    last_rel_anchor: Option<(f32, f32)>,

    // 三指挥动快捷手势状态
    swipe_anchor_x: Option<f32>,
    last_swipe_at: Option<Instant>,

    // 安全暂停开关状态
    paused: bool,
    open_palm_started_at: Option<Instant>,
    open_palm_toggled: bool,
}

impl GestureProcessor {
    pub fn new(cursor_cfg: CursorConfig, gesture_cfg: GestureConfig) -> Self {
        let filter_x = OneEuroFilter::new(
            cursor_cfg.filter_min_cutoff,
            cursor_cfg.filter_beta,
            cursor_cfg.filter_d_cutoff,
        );
        let filter_y = OneEuroFilter::new(
            cursor_cfg.filter_min_cutoff,
            cursor_cfg.filter_beta,
            cursor_cfg.filter_d_cutoff,
        );

        Self {
            cursor_cfg,
            gesture_cfg,
            filter_x,
            filter_y,
            last_frame_at: None,
            last_hand_seen_at: None,
            last_cursor_pos: None,
            candidate_gesture: GestureKind::None,
            candidate_frames: 0,
            stable_gesture: GestureKind::None,
            left_pinch_active: false,
            right_pinch_active: false,
            pinch_state: PinchState::Open,
            last_left_click_at: None,
            last_right_click_at: None,
            last_scroll_y: None,
            scroll_accumulator: 0.0,
            last_rel_anchor: None,
            swipe_anchor_x: None,
            last_swipe_at: None,
            paused: false,
            open_palm_started_at: None,
            open_palm_toggled: false,
        }
    }

    #[allow(dead_code)]
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        if paused {
            self.last_scroll_y = None;
            self.scroll_accumulator = 0.0;
            self.last_rel_anchor = None;
            self.swipe_anchor_x = None;
        }
    }

    pub fn update_runtime_params(
        &mut self,
        cursor_cfg: CursorConfig,
        scroll_sensitivity: f32,
        scroll_invert: bool,
        pinch_enter_ratio: f32,
        pinch_exit_ratio: f32,
        swipe_preset: SwipePreset,
    ) {
        let mode_changed = self.cursor_cfg.mode != cursor_cfg.mode;
        let filter_changed = (self.cursor_cfg.filter_min_cutoff - cursor_cfg.filter_min_cutoff)
            .abs()
            > 1e-4
            || (self.cursor_cfg.filter_beta - cursor_cfg.filter_beta).abs() > 1e-4
            || (self.cursor_cfg.filter_d_cutoff - cursor_cfg.filter_d_cutoff).abs() > 1e-4;
        if filter_changed || mode_changed {
            self.filter_x = OneEuroFilter::new(
                cursor_cfg.filter_min_cutoff,
                cursor_cfg.filter_beta,
                cursor_cfg.filter_d_cutoff,
            );
            self.filter_y = OneEuroFilter::new(
                cursor_cfg.filter_min_cutoff,
                cursor_cfg.filter_beta,
                cursor_cfg.filter_d_cutoff,
            );
            self.last_rel_anchor = None;
            self.last_cursor_pos = None;
        }
        self.cursor_cfg = cursor_cfg;
        self.gesture_cfg.scroll_sensitivity = scroll_sensitivity;
        self.gesture_cfg.scroll_invert = scroll_invert;
        self.gesture_cfg.pinch_enter_ratio = pinch_enter_ratio;
        self.gesture_cfg.pinch_exit_ratio = pinch_exit_ratio;
        self.gesture_cfg.swipe_preset = swipe_preset;
    }

    #[allow(dead_code)]
    pub fn is_dragging(&self) -> bool {
        matches!(self.pinch_state, PinchState::Dragging)
    }

    /// 处理单帧 21 关键点（或 None 表示当前帧未检测到手）
    pub fn update(&mut self, landmarks: Option<&[Point3D; 21]>, now: Instant) -> GestureOutput {
        let dt = self
            .last_frame_at
            .map(|prev| now.saturating_duration_since(prev).as_secs_f32())
            .unwrap_or(1.0 / 30.0);
        self.last_frame_at = Some(now);

        let mut actions = Vec::new();

        let Some(lm) = landmarks else {
            self.reset_transient_on_hand_lost(now, &mut actions);
            return GestureOutput {
                gesture: GestureKind::None,
                paused: self.paused,
                pause_progress: 0.0,
                cursor_frozen: false,
                dragging: self.is_dragging(),
                pinch_ratio: None,
                actions,
            };
        };

        self.last_hand_seen_at = Some(now);

        // 计算捏合接近比例，用于「预冻结区」防点击偏移
        let palm_size = dist2d(lm[WRIST], lm[MIDDLE_MCP]).max(1e-4);
        let left_pinch_ratio = dist2d(lm[THUMB_TIP], lm[INDEX_TIP]) / palm_size;
        let right_pinch_ratio = dist2d(lm[THUMB_TIP], lm[MIDDLE_TIP]) / palm_size;
        let middle_not_curled_into_palm =
            dist2d(lm[MIDDLE_TIP], lm[WRIST]) > dist2d(lm[MIDDLE_MCP], lm[WRIST]) * 1.05;
        let pre_pinch_threshold = self.gesture_cfg.pinch_enter_ratio * 1.22;
        let in_pre_pinch_zone = left_pinch_ratio < pre_pinch_threshold
            || (middle_not_curled_into_palm && right_pinch_ratio < pre_pinch_threshold);

        // 1. 瞬时几何分类（带宽迟滞阈值，捏合优先级最高）
        let raw_gesture = self.classify_raw_gesture(lm);

        // 2. 多帧防抖状态机（用于滚轮/挥动/暂停等离散手势；左键捏合已带宽迟滞，直接零帧延迟触发避免漏点）
        let stable = self.update_debounce(raw_gesture);

        // 3. 安全暂停开关（五指张开保持 1.5s），无论是否处于暂停态都生效
        let pause_progress = self.handle_pause_gesture(stable, now, &mut actions);
        if self.paused {
            self.release_drag_if_needed(&mut actions);
            self.last_scroll_y = None;
            self.scroll_accumulator = 0.0;
            self.last_rel_anchor = None;
            self.swipe_anchor_x = None;
            return GestureOutput {
                gesture: stable,
                paused: true,
                pause_progress,
                cursor_frozen: false,
                dragging: false,
                pinch_ratio: Some(left_pinch_ratio),
                actions,
            };
        }

        // 4. 左键单击 / 双击 / 拖拽状态机直接响应带迟滞的 LeftPinch，避免防抖吃掉短促点击
        let pinch_effective = if raw_gesture == GestureKind::LeftPinch {
            GestureKind::LeftPinch
        } else {
            stable
        };
        self.handle_pinch_and_drag(pinch_effective, now, &mut actions);
        let dragging = matches!(self.pinch_state, PinchState::Dragging);

        // 预冻结判定：准备点击或短捏合期间锁定光标，避免拇指食指靠拢带偏光标
        let cursor_frozen = !dragging
            && (in_pre_pinch_zone
                || raw_gesture == GestureKind::LeftPinch
                || stable == GestureKind::RightPinch);

        // 5. 动作分发：移动通道零帧延迟，离散动作走防抖后状态
        if dragging {
            self.last_scroll_y = None;
            self.scroll_accumulator = 0.0;
            self.swipe_anchor_x = None;
            let mid_x = (lm[THUMB_TIP].x + lm[INDEX_TIP].x) * 0.5;
            let mid_y = (lm[THUMB_TIP].y + lm[INDEX_TIP].y) * 0.5;
            self.emit_cursor_move(mid_x, mid_y, dt, &mut actions);
        } else {
            match stable {
                GestureKind::RightPinch => {
                    self.last_scroll_y = None;
                    self.scroll_accumulator = 0.0;
                    self.last_rel_anchor = None;
                    self.swipe_anchor_x = None;
                    let cooldown = Duration::from_millis(self.gesture_cfg.right_click_cooldown_ms);
                    let ready = self
                        .last_right_click_at
                        .map(|t| now.saturating_duration_since(t) >= cooldown)
                        .unwrap_or(true);
                    if ready {
                        actions.push(MouseAction::RightClick);
                        self.last_right_click_at = Some(now);
                    }
                }
                GestureKind::Scroll => {
                    self.last_rel_anchor = None;
                    self.swipe_anchor_x = None;
                    let mid_y = (lm[INDEX_TIP].y + lm[MIDDLE_TIP].y) * 0.5;
                    if let Some(prev_y) = self.last_scroll_y {
                        let dy = mid_y - prev_y;
                        if dy.abs() > 0.0035 {
                            let dir = if self.gesture_cfg.scroll_invert {
                                -1.0
                            } else {
                                1.0
                            };
                            self.scroll_accumulator +=
                                dy * self.gesture_cfg.scroll_sensitivity * dir;
                            let steps = self.scroll_accumulator.trunc() as i32;
                            if steps != 0 {
                                actions.push(MouseAction::Scroll(steps));
                                self.scroll_accumulator -= steps as f32;
                            }
                        }
                    }
                    self.last_scroll_y = Some(mid_y);
                }
                GestureKind::ThreeFingerSwipe => {
                    self.last_scroll_y = None;
                    self.scroll_accumulator = 0.0;
                    self.last_rel_anchor = None;
                    let cx = (lm[INDEX_TIP].x + lm[MIDDLE_TIP].x + lm[RING_TIP].x) / 3.0;
                    if let Some(anchor_x) = self.swipe_anchor_x {
                        let dx = cx - anchor_x;
                        let cooldown = Duration::from_millis(self.gesture_cfg.swipe_cooldown_ms);
                        let ready = self
                            .last_swipe_at
                            .map(|t| now.saturating_duration_since(t) >= cooldown)
                            .unwrap_or(true);
                        if ready && dx.abs() >= self.gesture_cfg.swipe_threshold {
                            if dx > 0.0 {
                                actions.push(MouseAction::SwipeRight);
                            } else {
                                actions.push(MouseAction::SwipeLeft);
                            }
                            self.last_swipe_at = Some(now);
                            self.swipe_anchor_x = Some(cx);
                        }
                    } else {
                        self.swipe_anchor_x = Some(cx);
                    }
                }
                GestureKind::OpenPalm => {
                    self.last_scroll_y = None;
                    self.scroll_accumulator = 0.0;
                    self.last_rel_anchor = None;
                    self.swipe_anchor_x = None;
                }
                GestureKind::Move | GestureKind::LeftPinch | GestureKind::None => {
                    self.last_scroll_y = None;
                    self.scroll_accumulator = 0.0;
                    self.swipe_anchor_x = None;
                    if cursor_frozen {
                        self.last_rel_anchor = None;
                    } else if raw_gesture == GestureKind::Move {
                        // 用 0.7*指尖 + 0.3*末节关节作为稳定锚点，显著抑制指尖单点抖动
                        let anchor_x = lm[INDEX_TIP].x * 0.7 + lm[INDEX_DIP].x * 0.3;
                        let anchor_y = lm[INDEX_TIP].y * 0.7 + lm[INDEX_DIP].y * 0.3;
                        self.emit_cursor_move(anchor_x, anchor_y, dt, &mut actions);
                    }
                }
            }
        }

        let display_gesture = if raw_gesture == GestureKind::LeftPinch {
            GestureKind::LeftPinch
        } else if stable == GestureKind::None && raw_gesture == GestureKind::Move {
            GestureKind::Move
        } else {
            stable
        };

        GestureOutput {
            gesture: display_gesture,
            paused: self.paused,
            pause_progress,
            cursor_frozen,
            dragging,
            pinch_ratio: Some(left_pinch_ratio),
            actions,
        }
    }

    fn classify_raw_gesture(&mut self, lm: &[Point3D; 21]) -> GestureKind {
        let palm_size = dist2d(lm[WRIST], lm[MIDDLE_MCP]).max(1e-4);

        // 各手指伸直判定：指尖到手腕距离 > PIP 关节到手腕距离 * 系数
        let index_ext = is_finger_extended(lm, INDEX_TIP, INDEX_PIP, 1.08);
        let middle_ext = is_finger_extended(lm, MIDDLE_TIP, MIDDLE_PIP, 1.08);
        let ring_ext = is_finger_extended(lm, RING_TIP, RING_PIP, 1.06);
        let pinky_ext = is_finger_extended(lm, PINKY_TIP, PINKY_PIP, 1.06);
        // 拇指张开判定：拇指指尖到小指指根距离明显大于拇指 MCP 到小指指根距离
        let thumb_ext =
            dist2d(lm[THUMB_TIP], lm[PINKY_MCP]) > dist2d(lm[THUMB_MCP], lm[PINKY_MCP]) * 1.12
                && dist2d(lm[THUMB_TIP], lm[INDEX_MCP]) > dist2d(lm[THUMB_IP], lm[INDEX_MCP]) * 0.95;

        // 捏合距离（相对掌心归一化）+ 迟滞阈值
        let left_pinch_ratio = dist2d(lm[THUMB_TIP], lm[INDEX_TIP]) / palm_size;
        let right_pinch_ratio = dist2d(lm[THUMB_TIP], lm[MIDDLE_TIP]) / palm_size;
        // 避免握拳收起中指时指尖碰触拇指导致误触右键：中指指尖需高于中指掌指关节(MCP)
        let middle_not_curled_into_palm =
            dist2d(lm[MIDDLE_TIP], lm[WRIST]) > dist2d(lm[MIDDLE_MCP], lm[WRIST]) * 1.05;

        self.left_pinch_active = if self.left_pinch_active {
            left_pinch_ratio < self.gesture_cfg.pinch_exit_ratio
        } else {
            left_pinch_ratio < self.gesture_cfg.pinch_enter_ratio
        };

        self.right_pinch_active = if !middle_not_curled_into_palm {
            false
        } else if self.right_pinch_active {
            right_pinch_ratio < self.gesture_cfg.pinch_exit_ratio
        } else {
            right_pinch_ratio < self.gesture_cfg.pinch_enter_ratio
        };

        // 优先级 1：拇指 + 食指捏合（最高优先级，避免 OK 手势伸直其余三指时被 OpenPalm 抢断！）
        if self.left_pinch_active
            && (!self.right_pinch_active || left_pinch_ratio <= right_pinch_ratio)
        {
            return GestureKind::LeftPinch;
        }

        // 优先级 2：拇指 + 中指捏合（右键单击）
        if self.right_pinch_active {
            return GestureKind::RightPinch;
        }

        // 优先级 3：五指张开（安全暂停/恢复开关）
        if thumb_ext && index_ext && middle_ext && ring_ext && pinky_ext {
            return GestureKind::OpenPalm;
        }

        // 优先级 4：三指伸直（食指+中指+无名指伸直，小指弯曲）→ 左右挥动快捷手势
        if self.gesture_cfg.swipe_preset != SwipePreset::Disabled
            && index_ext
            && middle_ext
            && ring_ext
            && !pinky_ext
        {
            return GestureKind::ThreeFingerSwipe;
        }

        // 优先级 5：食指 + 中指伸直且并拢（无名指、小指弯曲）→ 滚轮滚动
        let index_middle_gap = dist2d(lm[INDEX_TIP], lm[MIDDLE_TIP]) / palm_size;
        if index_ext
            && middle_ext
            && !ring_ext
            && !pinky_ext
            && index_middle_gap < self.gesture_cfg.scroll_finger_gap_ratio
        {
            return GestureKind::Scroll;
        }

        // 优先级 6：只要检测到有效手部且不是上述功能手势，默认平滑跟随食指指尖移动（极简自然，不强迫握拳）
        GestureKind::Move
    }

    fn update_debounce(&mut self, raw: GestureKind) -> GestureKind {
        let required = self.gesture_cfg.debounce_frames.max(1);
        if raw == self.candidate_gesture {
            self.candidate_frames = self.candidate_frames.saturating_add(1);
        } else {
            self.candidate_gesture = raw;
            self.candidate_frames = 1;
        }

        if self.candidate_frames >= required {
            self.stable_gesture = self.candidate_gesture;
        }
        self.stable_gesture
    }

    fn handle_pause_gesture(
        &mut self,
        stable: GestureKind,
        now: Instant,
        actions: &mut Vec<MouseAction>,
    ) -> f32 {
        if stable == GestureKind::OpenPalm {
            let started = *self.open_palm_started_at.get_or_insert(now);
            let elapsed_ms = now.saturating_duration_since(started).as_millis() as f32;
            let target_ms = self.gesture_cfg.pause_hold_ms.max(200) as f32;
            let progress = (elapsed_ms / target_ms).clamp(0.0, 1.0);

            if elapsed_ms >= target_ms && !self.open_palm_toggled {
                self.paused = !self.paused;
                self.open_palm_toggled = true;
                actions.push(MouseAction::TogglePause(self.paused));
            }
            progress
        } else {
            self.open_palm_started_at = None;
            self.open_palm_toggled = false;
            0.0
        }
    }

    fn handle_pinch_and_drag(
        &mut self,
        stable: GestureKind,
        now: Instant,
        actions: &mut Vec<MouseAction>,
    ) {
        let drag_hold = Duration::from_millis(self.gesture_cfg.drag_hold_ms);
        let double_click_win = Duration::from_millis(self.gesture_cfg.double_click_ms);

        match (self.pinch_state, stable == GestureKind::LeftPinch) {
            (PinchState::Open, true) => {
                self.pinch_state = PinchState::Holding { started_at: now };
            }
            (PinchState::Holding { started_at }, true) => {
                if now.saturating_duration_since(started_at) >= drag_hold {
                    self.pinch_state = PinchState::Dragging;
                    actions.push(MouseAction::LeftDown);
                }
            }
            (PinchState::Holding { .. }, false) => {
                // 短捏合释放：判定单击或双击
                let is_double = self
                    .last_left_click_at
                    .map(|prev| now.saturating_duration_since(prev) <= double_click_win)
                    .unwrap_or(false);
                if is_double {
                    actions.push(MouseAction::LeftDoubleClick);
                    self.last_left_click_at = None;
                } else {
                    actions.push(MouseAction::LeftClick);
                    self.last_left_click_at = Some(now);
                }
                self.pinch_state = PinchState::Open;
            }
            (PinchState::Dragging, false) => {
                actions.push(MouseAction::LeftUp);
                self.pinch_state = PinchState::Open;
            }
            (PinchState::Open, false) | (PinchState::Dragging, true) => {}
        }
    }

    fn emit_cursor_move(&mut self, raw_x: f32, raw_y: f32, dt: f32, actions: &mut Vec<MouseAction>) {
        match self.cursor_cfg.mode {
            CursorMode::Absolute => {
                let (mapped_x, mapped_y) = map_roi_to_screen(
                    raw_x,
                    raw_y,
                    self.cursor_cfg.roi_ratio,
                    self.cursor_cfg.sensitivity,
                );
                let smooth_x = self.filter_x.filter(mapped_x, dt).clamp(0.0, 1.0);
                let smooth_y = self.filter_y.filter(mapped_y, dt).clamp(0.0, 1.0);

                if let Some((lx, ly)) = self.last_cursor_pos {
                    let delta = ((smooth_x - lx).powi(2) + (smooth_y - ly).powi(2)).sqrt();
                    if delta < self.cursor_cfg.deadzone {
                        return;
                    }
                }

                self.last_cursor_pos = Some((smooth_x, smooth_y));
                actions.push(MouseAction::Move {
                    x: smooth_x,
                    y: smooth_y,
                });
            }
            CursorMode::Relative => {
                let smooth_x = self.filter_x.filter(raw_x, dt);
                let smooth_y = self.filter_y.filter(raw_y, dt);

                if let Some((px, py)) = self.last_rel_anchor {
                    let dx = smooth_x - px;
                    let dy = smooth_y - py;
                    let dist = dx.hypot(dy);
                    if dist >= self.cursor_cfg.deadzone {
                        // 非线性触控板加速曲线：慢移极精微调，快挥瞬间跨屏
                        let gain = self.cursor_cfg.relative_speed
                            * (1.0 + self.cursor_cfg.relative_accel * (dist * 45.0).min(2.5));
                        actions.push(MouseAction::MoveRelative {
                            dx: dx * gain,
                            dy: dy * gain,
                        });
                        self.last_rel_anchor = Some((smooth_x, smooth_y));
                    }
                } else {
                    self.last_rel_anchor = Some((smooth_x, smooth_y));
                }
            }
        }
    }

    fn reset_transient_on_hand_lost(&mut self, now: Instant, actions: &mut Vec<MouseAction>) {
        self.candidate_gesture = GestureKind::None;
        self.candidate_frames = 0;
        self.stable_gesture = GestureKind::None;
        self.left_pinch_active = false;
        self.right_pinch_active = false;
        self.last_scroll_y = None;
        self.scroll_accumulator = 0.0;
        self.last_rel_anchor = None;
        self.swipe_anchor_x = None;
        self.open_palm_started_at = None;
        self.open_palm_toggled = false;

        let lost_too_long = self
            .last_hand_seen_at
            .map(|t| {
                now.saturating_duration_since(t)
                    >= Duration::from_millis(self.gesture_cfg.hand_lost_release_ms)
            })
            .unwrap_or(true);

        if lost_too_long {
            self.release_drag_if_needed(actions);
            self.filter_x.reset();
            self.filter_y.reset();
            self.last_cursor_pos = None;
        }
    }

    fn release_drag_if_needed(&mut self, actions: &mut Vec<MouseAction>) {
        if matches!(self.pinch_state, PinchState::Dragging) {
            actions.push(MouseAction::LeftUp);
        }
        self.pinch_state = PinchState::Open;
    }
}

#[inline]
fn dist2d(a: Point3D, b: Point3D) -> f32 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn is_finger_extended(lm: &[Point3D; 21], tip: usize, pip: usize, ratio: f32) -> bool {
    dist2d(lm[tip], lm[WRIST]) > dist2d(lm[pip], lm[WRIST]) * ratio
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pt(x: f32, y: f32) -> Point3D {
        Point3D { x, y, z: 0.0 }
    }

    /// 构造标准手部骨架，方便测试各手势状态机
    fn make_hand(
        index_ext: bool,
        middle_ext: bool,
        ring_ext: bool,
        pinky_ext: bool,
        thumb_open: bool,
        left_pinch: bool,
        right_pinch: bool,
        index_middle_close: bool,
    ) -> [Point3D; 21] {
        let mut lm = [pt(0.5, 0.8); 21];
        lm[WRIST] = pt(0.50, 0.80);
        lm[THUMB_MCP] = pt(0.42, 0.72);
        lm[THUMB_IP] = pt(0.39, 0.66);
        lm[INDEX_MCP] = pt(0.46, 0.62);
        lm[MIDDLE_MCP] = pt(0.50, 0.60); // palm_size = 0.20
        lm[PINKY_MCP] = pt(0.58, 0.64);

        // PIP 关节
        lm[INDEX_PIP] = pt(0.46, 0.50);
        lm[MIDDLE_PIP] = pt(0.50, 0.48);
        lm[RING_PIP] = pt(0.54, 0.50);
        lm[PINKY_PIP] = pt(0.58, 0.54);

        // 指尖与 DIP
        lm[INDEX_DIP] = if index_ext { pt(0.46, 0.42) } else { pt(0.46, 0.56) };
        lm[INDEX_TIP] = if index_ext { pt(0.46, 0.34) } else { pt(0.46, 0.60) };
        lm[MIDDLE_TIP] = if middle_ext {
            if index_middle_close {
                pt(0.49, 0.34)
            } else {
                pt(0.52, 0.32)
            }
        } else {
            pt(0.50, 0.60)
        };
        lm[RING_TIP] = if ring_ext { pt(0.56, 0.36) } else { pt(0.54, 0.62) };
        lm[PINKY_TIP] = if pinky_ext { pt(0.62, 0.42) } else { pt(0.58, 0.64) };

        lm[THUMB_TIP] = if left_pinch {
            pt(lm[INDEX_TIP].x + 0.02, lm[INDEX_TIP].y + 0.01)
        } else if right_pinch {
            pt(lm[MIDDLE_TIP].x + 0.02, lm[MIDDLE_TIP].y + 0.01)
        } else if thumb_open {
            pt(0.30, 0.58)
        } else {
            pt(0.48, 0.66)
        };

        lm
    }

    #[test]
    fn test_roi_mapping_bounds() {
        let (x0, y0) = map_roi_to_screen(0.5, 0.5, 0.65, 1.0);
        assert!((x0 - 0.5).abs() < 1e-5);
        assert!((y0 - 0.5).abs() < 1e-5);

        // ROI 边缘应映射到屏幕 0.0 和 1.0
        let (xl, yt) = map_roi_to_screen(0.10, 0.10, 0.65, 1.0);
        assert_eq!((xl, yt), (0.0, 0.0));
        let (xr, yb) = map_roi_to_screen(0.90, 0.90, 0.65, 1.0);
        assert_eq!((xr, yb), (1.0, 1.0));
    }

    #[test]
    fn test_one_euro_filter_smooths_jitter_and_tracks_step() {
        // 归一化坐标系 [0, 1] 下的黄金参数：静止极稳 (0.50Hz) + 快速跟手 (beta = 4.5)
        let mut f = OneEuroFilter::new(0.50, 4.5, 1.0);
        let dt = 1.0 / 30.0;

        // 围绕 0.5 轻微抖动，输出波动应显著小于输入波动
        let mut max_dev = 0.0_f32;
        for i in 0..30 {
            let input = 0.5 + if i % 2 == 0 { 0.008 } else { -0.008 };
            let out = f.filter(input, dt);
            if i > 5 {
                max_dev = max_dev.max((out - 0.5).abs());
            }
        }
        assert!(max_dev < 0.003, "期望抖动被明显抑制，实际偏差: {}", max_dev);

        // 快速阶跃到 0.9，应在短帧数内跟上
        let mut out = 0.5;
        for _ in 0..10 {
            out = f.filter(0.9, dt);
        }
        assert!(out > 0.85, "期望快速移动跟手，实际输出: {}", out);
    }

    #[test]
    fn test_left_click_and_drag_state_machine() {
        let mut g_cfg = GestureConfig::default();
        g_cfg.debounce_frames = 2;
        g_cfg.drag_hold_ms = 200;
        let mut proc = GestureProcessor::new(CursorConfig::default(), g_cfg);

        let t0 = Instant::now();
        let pinch = make_hand(true, false, false, false, false, true, false, false);
        let move_hand = make_hand(true, false, false, false, false, false, false, false);

        // 连续 2 帧捏合进入 Holding
        proc.update(Some(&pinch), t0);
        let r1 = proc.update(Some(&pinch), t0 + Duration::from_millis(30));
        assert_eq!(r1.gesture, GestureKind::LeftPinch);
        assert!(r1.actions.is_empty());

        // 100ms 内松开 -> 触发单击
        proc.update(Some(&move_hand), t0 + Duration::from_millis(80));
        let r2 = proc.update(Some(&move_hand), t0 + Duration::from_millis(110));
        assert!(r2.actions.contains(&MouseAction::LeftClick));

        // 再次捏合并持续超过 200ms -> 触发 LeftDown，松开触发 LeftUp
        proc.update(Some(&pinch), t0 + Duration::from_millis(600));
        proc.update(Some(&pinch), t0 + Duration::from_millis(630));
        let r_drag = proc.update(Some(&pinch), t0 + Duration::from_millis(900));
        assert!(r_drag.actions.contains(&MouseAction::LeftDown));
        assert!(proc.is_dragging());

        proc.update(Some(&move_hand), t0 + Duration::from_millis(950));
        let r_up = proc.update(Some(&move_hand), t0 + Duration::from_millis(980));
        assert!(r_up.actions.contains(&MouseAction::LeftUp));
        assert!(!proc.is_dragging());
    }

    #[test]
    fn test_open_palm_pause_toggle() {
        let mut g_cfg = GestureConfig::default();
        g_cfg.debounce_frames = 1;
        g_cfg.pause_hold_ms = 1500;
        let mut proc = GestureProcessor::new(CursorConfig::default(), g_cfg);

        let t0 = Instant::now();
        let palm = make_hand(true, true, true, true, true, false, false, false);

        let r0 = proc.update(Some(&palm), t0);
        assert!(!r0.paused);

        let r1 = proc.update(Some(&palm), t0 + Duration::from_millis(1600));
        assert!(r1.paused);
        assert!(r1.actions.contains(&MouseAction::TogglePause(true)));

        // 保持张开不应重复切换
        let r2 = proc.update(Some(&palm), t0 + Duration::from_millis(3200));
        assert!(r2.paused);
        assert!(r2.actions.is_empty());
    }

    #[test]
    fn test_relative_trackpad_mode_and_three_finger_swipe() {
        let mut c_cfg = CursorConfig::default();
        c_cfg.mode = CursorMode::Relative;
        let mut g_cfg = GestureConfig::default();
        g_cfg.debounce_frames = 1;
        g_cfg.swipe_threshold = 0.08;
        let mut proc = GestureProcessor::new(c_cfg, g_cfg);

        let t0 = Instant::now();
        let mut h1 = make_hand(true, false, false, false, false, false, false, false);
        proc.update(Some(&h1), t0);

        // 向右移动食指 -> 应产生正向 MoveRelative
        h1[INDEX_TIP].x += 0.05;
        h1[INDEX_DIP].x += 0.05;
        let r_rel = proc.update(Some(&h1), t0 + Duration::from_millis(33));
        assert!(
            r_rel
                .actions
                .iter()
                .any(|a| matches!(a, MouseAction::MoveRelative { dx, .. } if *dx > 0.03)),
            "相对模式应输出加速后的正向位移"
        );

        // 三指伸直向右挥动 -> 触发 SwipeRight
        let mut swipe_hand = make_hand(true, true, true, false, false, false, false, false);
        proc.update(Some(&swipe_hand), t0 + Duration::from_millis(100));
        swipe_hand[INDEX_TIP].x += 0.12;
        swipe_hand[MIDDLE_TIP].x += 0.12;
        swipe_hand[RING_TIP].x += 0.12;
        let r_sw = proc.update(Some(&swipe_hand), t0 + Duration::from_millis(150));
        assert!(r_sw.actions.contains(&MouseAction::SwipeRight));
    }
}
