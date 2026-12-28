//! 判选常数，按仪器取值（管线 S4）。`blink catalog --out-dir` 用它，并原样写进 manifest。
//!
//! 判选的顺序：显著性 → 列车 → GRB（逐候选、再加同一个暴） → `vetoes` 逐条。每一步都计数。

use serde::{Deserialize, Serialize};

/// 列车阈值怎么定
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainThreshold {
    /// 固定的 ±10 min 邻居数。池在增长时阈不漂，已发布的结果不会被改判。
    Fixed(u32),
    /// 按池尺度定（`train::train_threshold`）：邻居数的期望正比于池率，池率高的仪器
    /// 用固定的 34 会把本底中位数当列车。池很小（几天）时不可靠。
    FromPool,
}

/// 这套常数定下来没有
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionStatus {
    /// 起步值，还没有按这台仪器定标
    Provisional,
    /// 已发表：常数、目录列、manifest 字段都不再改，`--selection` 等开关也不接受
    Frozen,
}

/// 预留：两支幂律的标定（每组 `N(<fa) = background·(fa/fa_max)^β₁ + signal·(fa/fa_max)^β₂`），
/// `p_tgf` 与 `far` 由它算出。字段照 `scripts/selection` 的输出。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    /// 标定的名字，如 `svom_v9a`
    pub name: String,
    pub fa_max: f64,
    pub live_years: f64,
    /// 最佳窗长的分界（µs）
    pub duration_edges_us: Vec<f64>,
    /// |纬度| 的分界（度）
    pub latitude_edges_deg: Vec<f64>,
    pub groups: Vec<CalibrationGroup>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationGroup {
    pub duration_bin: usize,
    pub latitude_bin: usize,
    pub background: f64,
    pub background_index: f64,
    pub signal: f64,
    pub signal_index: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectionConfig {
    pub status: SelectionStatus,
    /// 名义 `fa` 的上限（每年）
    pub max_false_positive_per_year: f64,
    pub train_threshold: TrainThreshold,
    /// 剔除 GRB 判据判中的候选
    pub grb_veto: bool,
    /// 被 GRB 判据判中的候选这么近（秒）以内的入选候选算同一个暴
    pub grb_same_burst_s: f64,
    /// 启用的仪器特有否决：`VetSource::checks` 的键，按此顺序执行
    pub vetoes: Vec<String>,
    /// 预留：`max_far` 与 `min_p_tgf` 依据的标定。还没有接进判选，必须为空
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<Calibration>,
    /// 预留：标定虚警率（每年活时间的本底事件数）的上限。还没有标定，必须为空
    pub max_far: Option<f64>,
    /// 预留：逐候选纯度的下限。还没有标定，必须为空
    pub min_p_tgf: Option<f64>,
}

impl SelectionConfig {
    /// HXMT 目录论文的直接显著档
    pub const PAPER_MAX_FA: f64 = 1e-5;

    /// 新仪器的起步值：显著性门槛照搬 HXMT 的名义值，列车阈按池尺度定
    pub fn provisional() -> Self {
        Self {
            status: SelectionStatus::Provisional,
            max_false_positive_per_year: Self::PAPER_MAX_FA,
            train_threshold: TrainThreshold::FromPool,
            grb_veto: true,
            grb_same_burst_s: 1.0,
            vetoes: Vec::new(),
            calibration: None,
            max_far: None,
            min_p_tgf: None,
        }
    }

    /// 预留字段没有实现，填了就报错，不能悄悄忽略
    pub fn validate(&self) -> Result<(), String> {
        if self.calibration.is_some() || self.max_far.is_some() || self.min_p_tgf.is_some() {
            return Err("calibration / max_far / min_p_tgf are reserved: not used by the selection yet".into());
        }
        if !(self.max_false_positive_per_year > 0.0) {
            return Err("max_false_positive_per_year must be positive".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserved_fields_are_refused_not_ignored() {
        let mut config = SelectionConfig::provisional();
        assert!(config.validate().is_ok());
        config.min_p_tgf = Some(0.9);
        assert!(config.validate().is_err());
    }
}
