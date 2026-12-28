//! 候选复核的仪器侧（`blink vet`）：三个机箱分组，18 块 ACD 的电子束检验。

use crate::algorithms::acd::{BEAM_P_THRESHOLD, acd_counts, acd_top_side, beam_probability};
use crate::io::level_1k::EventFile;
use crate::types::{Event, HxmtHe};
use blink_algorithms::selection::{SelectionConfig, SelectionStatus, TrainThreshold};
use blink_algorithms::vet::{Candidate, ElectronBeam, StreamError, VetSource, VetStream};
use blink_core::traits::Event as _;
use blink_core::types::AcdCounts;
use chrono::{DateTime, Utc};

/// HE 三个机箱各 6 路：Box A = 0..=5，B = 6..=11，C = 12..=17
/// （见 `algorithms::detectors::N_DETECTORS` 的实测说明）。
impl VetSource for HxmtHe {
    type Event = Event;
    const N_GROUPS: usize = 3;
    fn group(event: &Event) -> usize {
        event.detector.id as usize / 6
    }
    fn unit(event: &Event) -> u8 {
        event.detector.id
    }
    fn lc_channel(event: &Event) -> u16 {
        event.channel()
    }
    fn lc_acd(event: &Event) -> u32 {
        event
            .acds
            .iter()
            .enumerate()
            .fold(0u32, |bits, (j, &fired)| bits | ((fired as u32) << j))
    }
    /// 只读 1K 事例文件：复核用不到 1B，整个 chunk 的载入贵得多
    fn hour_stream(hour: &DateTime<Utc>) -> Result<VetStream<Event>, StreamError> {
        let file = EventFile::from_epoch(hour).map_err(|e| StreamError::Unavailable(e.to_string()))?;
        let mut events: Vec<Event> = file.into_iter().filter(|e| e.keep()).collect();
        events.sort_by_key(|e| e.time());
        Ok(VetStream::new(events))
    }
    fn hour_modified(hour: &DateTime<Utc>) -> Option<DateTime<Utc>> {
        EventFile::last_modified(hour).ok()
    }
    fn acd(stream: &VetStream<Event>, c: &Candidate) -> Option<(AcdCounts, Option<ElectronBeam>)> {
        let top_side = acd_top_side(&stream.events, c.start, c.stop);
        let p = beam_probability(top_side);
        Some((
            acd_counts(&stream.events, c.start, c.stop),
            Some(ElectronBeam {
                top_only: top_side.top_only,
                side_only: top_side.side_only,
                p,
                flagged: p < BEAM_P_THRESHOLD,
            }),
        ))
    }
    /// 已公开的目录用的值（HXMT 论文第 4 节的直接显著档）
    fn selection() -> SelectionConfig {
        SelectionConfig {
            status: SelectionStatus::Frozen,
            max_false_positive_per_year: SelectionConfig::PAPER_MAX_FA,
            train_threshold: TrainThreshold::Fixed(34),
            grb_veto: true,
            grb_same_burst_s: 1.0,
            vetoes: Vec::new(),
            calibration: None,
            max_far: None,
            min_p_tgf: None,
        }
    }
}
