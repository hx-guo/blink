//! 候选复核的仪器侧（`blink vet`）。

use crate::types::{Chunk, Detector, Event, FermiGbm};
use blink_algorithms::selection::SelectionConfig;
use blink_algorithms::vet::{Candidate, Check, ParticleHit, StreamError, VetSource, VetStream};
use blink_core::traits::Chunk as _;
use chrono::{DateTime, Utc};

/// `SelectionConfig::vetoes` 与 vet JSON 里的键
pub const OVERFLOW_PAIR: &str = "overflow_pair";
/// TTE 的溢出道（约 40 MeV 以上），`Event::keep` 不收，搜索看不到
const OVERFLOW: i16 = 127;
/// 溢出对：b0 与 b1 在同一时刻都落进溢出道。TTE 时戳量化 2 µs，允许差一格；取 1.5 格
/// 是因为 f64 在 MET 5e8 处的间隔约 0.1 µs，正好取 2 µs 时差一格的对会随舍入时有时无。
const PAIR_TOLERANCE: f64 = 3e-6;
/// 溢出对的回看窗：候选起点之前这么多秒内到候选末端之间。
///
/// 实测（2012-11..2016-07，1300 天）溢出对落在格起点前几十微秒或格内，窗长从 50 µs
/// 放到 1 ms 选出的集合不变，取 1 ms 只为留余量；偶然期望按 0.3/s 算是每候选 3e-4。
const PAIR_LOOKBACK: f64 = 1e-3;

/// `SelectionConfig::vetoes` 与 vet JSON 里的键
pub const DATA_GAP: &str = "data_gap";
/// 数据缺口：候选起点前后这么多秒内，BGO 相邻两个事例的最大间隔达到 `GAP_MIN` 秒。
///
/// 两块 BGO 合计每秒两千到五千个事例，20 ms 没有一个事例的随机概率不到 e⁻⁴⁰，只能是
/// 数据缺了一段而 GTI 没有标出。缺口使本底均值偏低，八九个计数也会显得显著。
const GAP_HALF: f64 = 0.5;
const GAP_MIN: f64 = 0.020;

/// 两个 BGO 的溢出对，每对给两个事例。一次高能宇宙线簇射同时穿过两块 BGO，各留一个
/// 溢出道事例，随后几百微秒内两路都冒出一串软计数。`b0`、`b1` 是各自溢出道的时刻，升序。
fn overflow_pairs(b0: &[f64], b1: &[f64]) -> Vec<ParticleHit> {
    let mut hits = Vec::new();
    for &t in b0 {
        let i = b1.partition_point(|x| *x < t - PAIR_TOLERANCE);
        if let Some(&u) = b1.get(i).filter(|x| **x - t <= PAIR_TOLERANCE) {
            for (met, name) in [(t, "b0"), (u, "b1")] {
                hits.push(ParticleHit {
                    met,
                    unit: Detector::unit_index(name).expect("known BGO"),
                    channel: OVERFLOW as u16,
                });
            }
        }
    }
    hits.sort_by(|a, b| a.met.total_cmp(&b.met));
    hits
}

/// 候选前 `PAIR_LOOKBACK` 到候选末端之间的溢出对数，有就判中。候选附近不是两块 BGO 都有
/// 数据时判不了。
fn overflow_pair_check(stream: &VetStream<Event>, candidate: &Candidate) -> Check {
    let present = |detector| stream.events.iter().any(|e| e.detector == detector);
    if !(present(Detector::Bgo0) && present(Detector::Bgo1)) {
        return Check { value: None, flagged: None };
    }
    let (lo, hi) = (candidate.start - PAIR_LOOKBACK, candidate.stop);
    // 每对两个事例，按 b0 的那个计
    let b0 = Detector::unit_index("b0");
    let n = stream
        .particles
        .iter()
        .filter(|p| Some(p.unit) == b0 && p.met >= lo && p.met <= hi)
        .count();
    Check { value: Some(n as f64), flagged: Some(n > 0) }
}

/// 候选前后 `GAP_HALF` 内的最大事例间隔（ms），达到 `GAP_MIN` 判中。只看两侧都有事例的
/// 间隔：数据到头（SAA、文件末尾）不算缺口。
fn data_gap_check(stream: &VetStream<Event>, candidate: &Candidate) -> Check {
    let (lo, hi) = (candidate.start - GAP_HALF, candidate.stop + GAP_HALF);
    let times: Vec<f64> = stream
        .events
        .iter()
        .filter(|e| e.detector != Detector::Nai)
        .map(|e| e.time.met())
        .filter(|t| *t >= lo && *t <= hi)
        .collect();
    let gap = times.windows(2).map(|w| w[1] - w[0]).reduce(f64::max);
    Check { value: gap.map(|g| g * 1e3), flagged: gap.map(|g| g >= GAP_MIN) }
}

/// GBM 不分组：12 个 NaI 与 2 个 BGO 朝向各不相同，GRB 的超出本来就不均匀，
/// 分组占比判据挡的是 HXMT 单机箱的时间标签错，这里没有对应物。没有 ACD。
impl VetSource for FermiGbm {
    type Event = Event;
    const N_GROUPS: usize = 1;
    fn group(_event: &Event) -> usize {
        0
    }
    fn unit(event: &Event) -> u8 {
        event.unit
    }
    fn lc_channel(event: &Event) -> u16 {
        // keep() 之后道址在 1..=126
        event.channel as u16
    }
    fn hour_stream(hour: &DateTime<Utc>) -> Result<VetStream<Event>, StreamError> {
        let chunk = Chunk::from_epoch(hour).map_err(|e| StreamError::Unavailable(e.to_string()))?;
        if let Some(reason) = chunk.exclusion() {
            return Err(StreamError::Unavailable(format!("excluded: {reason:?}")));
        }
        Ok(VetStream { events: chunk.events_in_gti().0, particles: Self::particles(&chunk) })
    }
    /// GBM 没有粒子探测器。这里给的是溢出对：两块 BGO 同时溢出，是带电粒子穿过的记录
    fn particles(chunk: &Chunk) -> Vec<ParticleHit> {
        let times = |detector: Detector| -> Vec<f64> {
            let mut times: Vec<f64> = chunk
                .tte_files
                .iter()
                .filter(|file| file.detector == detector)
                .flat_map(|file| file.time().iter().zip(file.pha().iter()))
                .filter(|(_, pha)| **pha == OVERFLOW)
                .map(|(time, _)| *time)
                .collect();
            times.sort_by(f64::total_cmp);
            times
        };
        // 逐小时文件带着整点前 120 s 的事例，那一截归上一小时
        let (start, stop) = (chunk.span[0].met(), chunk.span[1].met());
        let mut hits = overflow_pairs(&times(Detector::Bgo0), &times(Detector::Bgo1));
        hits.retain(|p| p.met >= start && p.met <= stop);
        hits
    }
    /// 溢出对与数据缺口。默认都不启用：`SelectionConfig::vetoes` 里没有它们，只记值
    fn checks(stream: &VetStream<Event>, candidate: &Candidate) -> Vec<(&'static str, Check)> {
        vec![
            (OVERFLOW_PAIR, overflow_pair_check(stream, candidate)),
            (DATA_GAP, data_gap_check(stream, candidate)),
        ]
    }
    fn selection() -> SelectionConfig {
        SelectionConfig::provisional()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blink_core::types::MissionElapsedTime;

    /// MET 5e8 附近的时刻，舍入误差与真实数据相当
    const T: f64 = 500_000_000.0;

    fn stream(units: &[u8], b0: &[f64], b1: &[f64]) -> VetStream<Event> {
        let events = units
            .iter()
            .map(|&unit| Event {
                time: MissionElapsedTime::new(T - 1.0),
                channel: 40,
                detector: match unit {
                    12 => Detector::Bgo0,
                    13 => Detector::Bgo1,
                    _ => Detector::Nai,
                },
                unit,
                group: 0,
            })
            .collect();
        VetStream { events, particles: overflow_pairs(b0, b1) }
    }

    fn check(stream: &VetStream<Event>) -> Check {
        let candidate = Candidate {
            start: T,
            stop: T + 3e-4,
            peak: T + 1e-4,
            position: None,
            features: Default::default(),
        };
        overflow_pair_check(stream, &candidate)
    }

    #[test]
    fn a_pair_needs_both_detectors_within_one_tick() {
        // 差一格（2 µs）的不能因舍入丢掉，差两格的不算
        let b0 = [T, T + 1.0, T + 2.0, T + 3.0];
        let b1 = [T, T + 1.0 + 2e-6, T + 2.0 + 4e-6, T + 3.0 - 2e-6];
        let hits = overflow_pairs(&b0, &b1);
        let first: Vec<f64> = hits.iter().filter(|p| p.unit == 12).map(|p| p.met).collect();
        assert_eq!(first, vec![b0[0], b0[1], b0[3]]);
        assert_eq!(hits.len(), 6);
        assert!(overflow_pairs(&b0, &[]).is_empty());
    }

    #[test]
    fn a_pair_counts_from_the_lookback_to_the_end_of_the_candidate() {
        for (dt, n) in [(-20e-6, 1.0), (1e-4, 1.0), (-1.1e-3, 0.0), (4e-4, 0.0)] {
            let c = check(&stream(&[12, 13], &[T + dt], &[T + dt]));
            assert_eq!((c.value, c.flagged), (Some(n), Some(n > 0.0)), "{dt}");
        }
    }

    #[test]
    fn one_missing_bgo_is_undecided_not_clean() {
        assert_eq!(check(&stream(&[0, 12], &[T], &[])).flagged, None);
    }

    #[test]
    fn a_gap_needs_events_on_both_sides() {
        let gap = |times: &[f64]| {
            let mut s = stream(&[], &[], &[]);
            s.events = times
                .iter()
                .map(|dt| Event {
                    time: MissionElapsedTime::new(T + dt),
                    channel: 40,
                    detector: Detector::Bgo0,
                    unit: 12,
                    group: 0,
                })
                .collect();
            let candidate =
                Candidate { start: T, stop: T + 3e-4, peak: T, position: None, features: Default::default() };
            data_gap_check(&s, &candidate).flagged
        };
        assert_eq!(gap(&[-0.1, -0.09, 0.0]), Some(true));
        assert_eq!(gap(&[-0.015, 0.0, 0.015]), Some(false), "数据到头不算缺口");
        assert_eq!(gap(&[-0.7, -0.6, 0.0]), None, "范围外的不看");
    }

    #[test]
    fn the_vetoes_are_off_by_default() {
        assert!(FermiGbm::selection().vetoes.is_empty());
    }
}
