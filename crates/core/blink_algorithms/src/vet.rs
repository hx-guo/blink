//! 候选复核（管线 S2）的仪器侧接口。`blink vet` 与 `blink catalog` 只认这里的
//! [`VetSource`]；每台仪器在自己的 crate 里实现（`src/vet.rs`），共享代码不出现仪器名。
//!
//! 一台新仪器要给的东西：
//!
//! 1. `Chunk::search_events`：搜索实际用到的事例流（准入、GTI、读出修正之后），或者直接
//!    覆写 [`VetSource::hour_stream`]（载入比整个 chunk 便宜时，如 HXMT）。
//! 2. 分组 [`VetSource::N_GROUPS`] / [`VetSource::group`]：GRB 判据拿它挡单组的仪器效应。
//!    各组对宇宙暴的响应相差很大时不要分组（单组只看 `Z`）。
//! 3. [`VetSource::extended_emission_config`]：时间窗、本底缺口的定义、组占比上限。
//! 4. 有独立的带电粒子探测器（GECAM 的 CPD）时给 [`VetSource::particles`]；有反符合或
//!    粒子标志时给 [`VetSource::acd`]。
//! 5. 仪器特有的逐候选判据走 [`VetSource::checks`]：vet 只记值与是否判中，**剔不剔由
//!    [`SelectionConfig::vetoes`] 决定**，开关改动不必重跑复核。
//! 6. 判选常数 [`VetSource::selection`]。

use crate::extended_emission::ExtendedEmissionConfig;
use crate::selection::SelectionConfig;
use blink_core::traits::{Chunk, Event, Instrument};
use blink_core::types::{AcdCounts, Position};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// 带电粒子探测器的一个事例。它是独立的一路数据，不是主探测器事例上的标志位。
#[derive(Clone, Debug, PartialEq)]
pub struct ParticleHit {
    pub met: f64,
    pub unit: u8,
    pub channel: u16,
}

/// 一段时间的数据，都按时间排好
#[derive(Clone, Debug)]
pub struct VetStream<E> {
    pub events: Vec<E>,
    /// 没有独立粒子探测器的仪器为空
    pub particles: Vec<ParticleHit>,
}

impl<E> VetStream<E> {
    pub fn new(events: Vec<E>) -> Self {
        Self {
            events,
            particles: Vec::new(),
        }
    }
}

/// 待复核的候选。时间为 MET 秒。
#[derive(Clone, Debug)]
pub struct Candidate {
    pub start: f64,
    pub stop: f64,
    pub peak: f64,
    /// 峰值时刻的卫星位置；对账模式（`vet --list`）没有
    pub position: Option<Position>,
    /// 搜索现场留下的形态量（`Signal::features`），没有时为空
    pub features: BTreeMap<String, f64>,
}

/// 一条仪器特有判据的结果
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Check {
    /// 判据用的量；算不出来为 `None`
    pub value: Option<f64>,
    /// 是否判中；数据不足、判不了为 `None`（不等于没判中）
    pub flagged: Option<bool>,
}

/// 电子束检验（顶部与侧面 ACD 的比例）
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ElectronBeam {
    pub top_only: u32,
    pub side_only: u32,
    /// 单边二项 `P`
    pub p: f64,
    pub flagged: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum StreamError {
    /// 仪器还没接上复核：调用方应当停下来，不能写出一份空判据
    NotImplemented,
    /// 这一小时没有可用数据（缺文件、被体检排除），附原因
    Unavailable(String),
}

pub trait VetSource: Instrument<Chunk: Chunk<Event = Self::Event>> {
    type Event: Event<Instrument = Self> + Clone;

    /// GRB 判据的分组数（单组时只看 `Z`，见 `extended_emission`）
    const N_GROUPS: usize;
    /// 组号，`0..N_GROUPS`
    fn group(event: &Self::Event) -> usize;
    /// 逐路探测器编号：单路占比与光变曲线用
    fn unit(event: &Self::Event) -> u8;
    fn lc_channel(event: &Self::Event) -> u16;
    /// 光变曲线里的 ACD 着火位；没有 ACD 的仪器为 0
    fn lc_acd(_event: &Self::Event) -> u32 {
        0
    }

    /// `[hour, hour + 1 h)` 内搜索所用的事例。相邻小时的文件有重叠时要截到本小时，
    /// 否则跨整点的窗里同一批事例会数两次。默认走搜索同一个 chunk、同一道体检。
    fn hour_stream(hour: &DateTime<Utc>) -> Result<VetStream<Self::Event>, StreamError> {
        let chunk =
            Self::Chunk::from_epoch(hour).map_err(|e| StreamError::Unavailable(e.to_string()))?;
        if let Some(reason) = chunk.exclusion() {
            return Err(StreamError::Unavailable(format!("excluded: {reason:?}")));
        }
        let events = chunk.search_events().ok_or(StreamError::NotImplemented)?;
        Ok(VetStream {
            events,
            particles: Self::particles(&chunk),
        })
    }

    /// 本小时的带电粒子探测器事例，按时间排好
    fn particles(_chunk: &Self::Chunk) -> Vec<ParticleHit> {
        Vec::new()
    }

    /// 这一小时数据文件的最后修改时间（数据重发会更新它）
    fn hour_modified(hour: &DateTime<Utc>) -> Option<DateTime<Utc>> {
        Self::Chunk::last_modified(hour).ok()
    }

    fn extended_emission_config() -> ExtendedEmissionConfig {
        ExtendedEmissionConfig::default()
    }

    /// 反符合（或粒子探测器）计数与电子束检验；没有的仪器为 `None`
    fn acd(
        _stream: &VetStream<Self::Event>,
        _candidate: &Candidate,
    ) -> Option<(AcdCounts, Option<ElectronBeam>)> {
        None
    }

    /// 仪器特有的逐候选判据：`(名字, 结果)`。名字是 vet JSON、目录列名与
    /// `SelectionConfig::vetoes` 共用的键，用小写加下划线，不含逗号。`stream` 覆盖候选
    /// 起点前后 2 s，不多；要更长时间的量在搜索时算好放进 `Signal::features`。
    fn checks(_stream: &VetStream<Self::Event>, _candidate: &Candidate) -> Vec<(&'static str, Check)> {
        Vec::new()
    }

    /// 判选常数
    fn selection() -> SelectionConfig;
}
