use blink_core::error::Error;
use blink_core::types::{Coverage, ExclusionReason, ExposureSample, MissionElapsedTime};
use chrono::prelude::*;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::io::evt::clock_shift;
use crate::io::orbit_fit::OrbitFitFile;
use crate::io::posatt::{interpolate_sampled, position_trajectory};
use crate::io::{PassFile, PosAttFile};
use crate::types::Event;
use crate::types::instrument::{Grid, Satellite};

mod from_epoch;
mod search;

/// 一小时。天格是逐过境记录的，一天只有 1–21 次过境、0.5–10 小时数据，
/// 所以多数小时根本没有文件（记为 `missing_data`，曝光为零），有文件的小时
/// 里也只有过境那几段是活时间——曝光按 GTI 算，本底也按 GTI 归一。
pub struct Chunk<S: Satellite> {
    pub span: [MissionElapsedTime<Grid<S>>; 2],
    /// 与本小时有交集的过境事例文件
    pub passes: Vec<PassFile>,
    /// 同一天（及跨午夜时前一天）的全部位姿文件
    pub posatt: Vec<PosAttFile>,
    /// 位姿文件没有位置解时的后备：拟合出来的轨道表（见 `io::orbit_fit`）
    pub orbit_fit: Vec<OrbitFitFile>,
    /// 各过境的活时间：GTI 去掉读出空白与标定脉冲时段，截到本小时内，按时间排好
    pub gti: Vec<[f64; 2]>,
    /// 归档 GTI 去掉脉冲时段，**不**在读出缺口处断开。读出空洞否决按它夹窗：缺口边上的
    /// 候选窗外一片空白，按 `gti` 夹窗会把缺口当成过境边界放过去。
    pub(super) read_windows: Vec<[f64; 2]>,
    /// 本小时里标定脉冲开着、从活时间里挖掉的秒数
    pub(super) pulser_removed_s: f64,
    pub(super) dropped_no_ephemeris: AtomicUsize,
    /// 位姿文件没有位置解、位置来自拟合轨道表的候选数，见 `search`
    pub(super) positions_from_orbit_fit: AtomicUsize,
    pub(super) events_outside_gti: AtomicUsize,
    /// 本底窗里有读出空洞而被否决的候选数，见 `search`
    pub(super) dropped_dead_gap: AtomicUsize,
    /// 本底率超过读出可信上限而被否决的候选数，见 `search`
    pub(super) dropped_high_rate: AtomicUsize,
    /// 搜索前删掉的带电粒子事例数：GRID-03B 同一时戳 ≥ 3 路的簇（含标定脉冲），见 `search`
    pub(super) dropped_simultaneous: AtomicUsize,
    /// 峰值时刻没有姿态解（位姿文件整段 NaN）、姿态留空的候选数，见 `search`
    pub(super) without_attitude: AtomicUsize,
    /// 候选窗里单路探测器占比过高（单路毛刺）而被否决的候选数，见 `search`
    pub(super) dropped_single_detector: AtomicUsize,
    /// 搜索前删掉的片上标定脉冲事例数（v17 起；此前是被否决的候选数），见 `search`
    pub(super) dropped_pulser: AtomicUsize,
    /// 扣掉 ≥3 重同戳簇后最显著一格不足 `min_number` 而被否决的候选数，见 `search`
    pub(super) dropped_residual: AtomicUsize,
    /// 读不出来（如 0 字节）而跳过的位姿文件数
    pub(super) posatt_unreadable: usize,
    /// 位置解在黑名单上被抹掉的位姿文件数（见 `io::orbit_fit::posatt_blacklisted`）
    pub(super) posatt_positions_ignored: usize,
    _satellite: PhantomData<S>,
}

impl<S: Satellite> blink_core::traits::Chunk for Chunk<S> {
    type Event = Event<S>;

    fn from_epoch(epoch: &DateTime<Utc>) -> Result<Self, Error> {
        from_epoch::from_epoch::<S>(epoch)
    }

    fn search(&self) -> Vec<blink_core::types::Signal<Self::Event>> {
        search::search(self)
    }

    fn exclusion(&self) -> Option<ExclusionReason> {
        if self.passes.iter().all(PassFile::is_empty) {
            return Some(ExclusionReason::NoEvents);
        }
        // 与 GRM/GBM 同一道门：探测器内时间回跳会让搜索的窗长判据失效
        if self.passes.iter().any(|p| p.time_reversals() > 0) {
            return Some(ExclusionReason::UnorderedEvents);
        }
        None
    }

    fn coverage(&self) -> Coverage {
        let span_seconds = self.span[1].met() - self.span[0].met();
        let live: f64 = self.gti.iter().map(|g| g[1] - g[0]).sum();
        Coverage {
            span_seconds,
            masked_seconds: (span_seconds - live).max(0.0),
        }
    }

    /// 曝光与搜索同一口径：各过境的活时间段（GTI 去掉读出空白），位置取自位姿，没有位置解时
    /// 取拟合轨道表。
    fn exposure_samples(&self, step: f64) -> Option<Vec<ExposureSample>> {
        let positions = position_trajectory::<S>(&self.posatt);
        let fitted = crate::io::orbit_fit::trajectory::<S>(&self.orbit_fit);
        let mut samples = Vec::new();
        for &[a, b] in &self.gti {
            let mut t = a;
            while t < b {
                let seconds = (b - t).min(step);
                let met = t + seconds / 2.0;
                let at = MissionElapsedTime::new(met);
                let position = interpolate_sampled(&positions, at)
                    .or_else(|| interpolate_sampled(&fitted, at));
                samples.push(ExposureSample {
                    met,
                    seconds,
                    position,
                });
                t += step;
            }
        }
        Some(samples)
    }

    fn diagnostics(&self) -> Vec<(&'static str, f64)> {
        let mut d = vec![
            ("n_passes", self.passes.len() as f64),
            (
                "n_events",
                self.passes.iter().map(PassFile::len).sum::<usize>() as f64,
            ),
            (
                "time_reversals",
                self.passes
                    .iter()
                    .map(PassFile::time_reversals)
                    .sum::<usize>() as f64,
            ),
            (
                "posatt_rows",
                self.posatt.iter().map(PosAttFile::len).sum::<usize>() as f64,
            ),
            (
                "posatt_positioned_rows",
                self.posatt
                    .iter()
                    .map(PosAttFile::positioned_rows)
                    .sum::<usize>() as f64,
            ),
        ];
        if S::CLOCK_TICKS != 0 {
            d.push(("clock_correction_us", clock_shift::<S>() * 1e6));
        }
        if self.pulser_removed_s > 0.0 {
            d.push(("pulser_seconds_removed", self.pulser_removed_s));
        }
        if self.posatt_unreadable > 0 {
            d.push(("posatt_unreadable", self.posatt_unreadable as f64));
        }
        if self.posatt_positions_ignored > 0 {
            d.push((
                "posatt_positions_ignored",
                self.posatt_positions_ignored as f64,
            ));
        }
        let fitted = self.positions_from_orbit_fit.load(Ordering::Relaxed);
        if fitted > 0 {
            d.push(("positions_from_orbit_fit", fitted as f64));
        }
        let dropped = self.dropped_no_ephemeris.load(Ordering::Relaxed);
        if dropped > 0 {
            d.push(("dropped_no_ephemeris", dropped as f64));
        }
        let outside = self.events_outside_gti.load(Ordering::Relaxed);
        if outside > 0 {
            d.push(("events_outside_gti", outside as f64));
        }
        let dead = self.dropped_dead_gap.load(Ordering::Relaxed);
        if dead > 0 {
            d.push(("dropped_dead_gap", dead as f64));
        }
        let high = self.dropped_high_rate.load(Ordering::Relaxed);
        if high > 0 {
            d.push(("dropped_high_rate", high as f64));
        }
        let simultaneous = self.dropped_simultaneous.load(Ordering::Relaxed);
        if simultaneous > 0 {
            d.push(("particle_events_removed", simultaneous as f64));
        }
        let no_attitude = self.without_attitude.load(Ordering::Relaxed);
        if no_attitude > 0 {
            d.push(("without_attitude", no_attitude as f64));
        }
        let single = self.dropped_single_detector.load(Ordering::Relaxed);
        if single > 0 {
            d.push(("dropped_single_detector", single as f64));
        }
        let pulser = self.dropped_pulser.load(Ordering::Relaxed);
        if pulser > 0 {
            d.push(("pulser_events_removed", pulser as f64));
        }
        let residual = self.dropped_residual.load(Ordering::Relaxed);
        if residual > 0 {
            d.push(("dropped_residual", residual as f64));
        }
        d
    }

    fn last_modified(epoch: &DateTime<Utc>) -> Result<DateTime<Utc>, Error> {
        from_epoch::last_modified::<S>(epoch)
    }
}
