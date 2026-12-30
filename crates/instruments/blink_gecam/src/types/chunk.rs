use blink_core::error::Error;
use blink_core::types::{Coverage, ExclusionReason, ExposureSample, MissionElapsedTime};
use chrono::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::io::file::{find_cpd, find_grd, find_posatt};
use crate::io::{CpdFile, EvtFile, PosAttFile};
use crate::types::event::Event;
use crate::types::instrument::{Gecam, Satellite};

mod exposure;
mod features;
mod from_epoch;
mod search;

pub use search::SearchEvents;

/// 判为「整段重复」的时间回跳幅度下限（秒），口径与 SVOM/GRM 一致：小于搜索
/// 窗长的回跳排序即可消化，大于它的说明同一段物理时间被记录了两次，会让窗长
/// 判据失效、计数虚涨，必须整小时排除。
pub const REVERSAL_THRESHOLD: f64 = 1e-3;

pub struct Chunk<S: Satellite> {
    pub span: [MissionElapsedTime<Gecam<S>>; 2],
    pub evt_file: EvtFile<S>,
    /// 带电粒子探测器。只统计不否决——判据还没定标，见 `search`。
    ///
    /// **可以为空。** GECAM-A 在 2025-03-12 之前根本没有 CPD 事例产品
    /// （`CPD_evt` 目录都不存在），而那正是 A 星唯一落在 WWLLN 覆盖内的
    /// 那段。缺 CPD 时 GRD 照常搜，`Signal::acd` 留 `None`——**不是全零**，
    /// 「这一小时没有 CPD 数据」和「符合数为零」必须能分开，否则 CPD 判据
    /// 定标时会把空值当成物理结论统计进去。
    pub cpd_file: Option<CpdFile<S>>,
    pub posatt_file: PosAttFile,
    /// 峰值时刻取不到位置、只能丢掉的候选数，见 `search`。
    pub(super) dropped_no_ephemeris: AtomicUsize,
    /// 峰值时刻取不到姿态、姿态留空的候选数（位置有，候选照留）。
    pub(super) without_attitude: AtomicUsize,
    /// 候选窗里单路探测器占比过高（单路毛刺）而被否决的候选数。
    pub(super) dropped_single_detector: AtomicUsize,
    /// 落在 GTI 之外、搜索前就丢掉的事例数。
    pub(super) events_outside_gti: AtomicUsize,
    /// 双增益重复记录里被并掉的那一条，见 `search::dedupe_gain_pairs`。
    pub(super) merged_gain_duplicates: AtomicUsize,
}

/// 相邻小时文件的交接点在整点之前多少秒。小时文件的 GTI 通常从整点前 100 s 起、到
/// 整点后 3599 s 止，最后一秒只在下一小时的文件里。复核按整点截断会让每个整点都缺
/// 1 s，两侧的候选都判不了 GRB；按这个点截则首尾相接。
///
/// 例外：B 星约 1% 的小时文件整体早 69 s（−169 到 3530 s），它与下一小时之间仍缺
/// 69 s，紧挨着的候选没有 Z（记为没判）。只看本文件认不出邻居是不是这种，不处理。
const HOUR_HANDOVER_SECONDS: f64 = 1.0;

impl<S: Satellite> Chunk<S> {
    /// 复核时本文件负责的时间范围 `[start, stop)`（MET 秒）。
    fn unit_range(&self) -> (f64, f64) {
        (
            self.span[0].met() - HOUR_HANDOVER_SECONDS,
            self.span[1].met() - HOUR_HANDOVER_SECONDS,
        )
    }

    /// 本单元内的 CPD 事例 `(时刻, 路, 道址)`；没有 CPD 数据时为空。
    pub fn cpd_events(&self) -> impl Iterator<Item = (f64, u8, i16)> + '_ {
        let (start, stop) = self.unit_range();
        self.cpd_file
            .iter()
            .flat_map(move |file| file.events_from(start, stop))
    }
}

impl<S: Satellite> blink_core::traits::Chunk for Chunk<S> {
    type Event = Event<S>;

    fn from_epoch(epoch: &DateTime<Utc>) -> Result<Self, Error> {
        from_epoch::from_epoch(epoch)
    }

    fn search(&self) -> Vec<blink_core::types::Signal<Self::Event>> {
        search::search(self)
    }

    fn exclusion(&self) -> Option<ExclusionReason> {
        // 大幅时间回跳＝同一段物理时间被记了两次。搜索假设输入有序，乱序会让
        // max_duration 判据失效，把本来只有十几个事例的窗报成几百计数。
        if self.evt_file.time_reversals().max_magnitude > REVERSAL_THRESHOLD {
            return Some(ExclusionReason::UnorderedEvents);
        }
        if self.evt_file.is_empty() {
            return Some(ExclusionReason::NoEvents);
        }
        None
    }

    /// 曝光走事例文件自带的 GTI。GECAM 的小时文件远不覆盖整点到整点（抽查
    /// GECAM-C 某小时 1763 s / 3700 s、GECAM-A 某小时 1303 s / 3600 s），
    /// 而且文件像 SVOM 一样越过整点，所以 GTI 要先截到本小时内再累加，
    /// 否则重叠段会被相邻两小时各记一次。
    fn coverage(&self) -> Coverage {
        let (start, stop) = (self.span[0].met(), self.span[1].met());
        let gti_seconds = self.evt_file.gti_seconds_within(start, stop);
        let span_seconds = stop - start;

        Coverage {
            span_seconds,
            masked_seconds: (span_seconds - gti_seconds).max(0.0),
        }
    }

    /// 在 `search` 之后取：几个计数器是搜索过程中才写入的。
    fn diagnostics(&self) -> Vec<(&'static str, f64)> {
        let reversals = self.evt_file.time_reversals();
        let mut diagnostics = vec![
            ("n_detectors", self.evt_file.detector_count() as f64),
            // 空壳路：槽位在、数据没有。有数据的路数是两者之差
            ("n_stub_detectors", self.evt_file.stub_detectors() as f64),
            // 0 就是「这一小时没有 CPD 文件」，据此把空 acd 与真零区分开
            (
                "n_cpd_detectors",
                self.cpd_file.as_ref().map_or(0, CpdFile::detector_count) as f64,
            ),
            (
                "n_cpd_stub_tables",
                self.cpd_file.as_ref().map_or(0, CpdFile::stub_tables) as f64,
            ),
            ("n_events", self.evt_file.len() as f64),
            // 截断文件的 GTI 仍写整小时；没有事例的那部分已从活时间扣掉
            (
                "gti_seconds_without_events",
                self.evt_file.gti_seconds_without_events(),
            ),
            ("n_posatt_samples", self.posatt_file.len() as f64),
            // 地心距落在物理高度带之外而剔掉的位姿行。0 是常态；整小时全零
            // （GECAM-C 2022-08-03 .. 08-11 实测）会让它等于原始行数。
            (
                "posatt_rows_dropped",
                self.posatt_file.dropped_rows() as f64,
            ),
            ("time_reversals", reversals.count as f64),
            ("max_time_reversal", reversals.max_magnitude),
        ];
        // 只在有时间丢失的事例时写，其余小时的账本不变
        let cpd_without_time = self
            .cpd_file
            .as_ref()
            .map_or(0, CpdFile::events_without_time);
        for (name, value) in [
            (
                "events_without_time",
                self.evt_file.events_without_time() as f64,
            ),
            (
                "gti_seconds_without_time",
                self.evt_file.gti_seconds_without_time(),
            ),
            ("cpd_events_without_time", cpd_without_time as f64),
        ] {
            if value > 0.0 {
                diagnostics.push((name, value));
            }
        }
        for (name, counter) in [
            ("dropped_no_ephemeris", &self.dropped_no_ephemeris),
            ("without_attitude", &self.without_attitude),
            ("dropped_single_detector", &self.dropped_single_detector),
            ("events_outside_gti", &self.events_outside_gti),
            ("merged_gain_duplicates", &self.merged_gain_duplicates),
        ] {
            let value = counter.load(Ordering::Relaxed);
            if value > 0 {
                diagnostics.push((name, value as f64));
            }
        }
        diagnostics
    }

    /// 搜索所用的光子流，截到本单元（见 [`HOUR_HANDOVER_SECONDS`]）。簇流搜索
    /// （`GECAM_CLUSTER_SEARCH`）开着时给的仍是并簇前的光子。
    fn search_events(&self) -> Option<Vec<Self::Event>> {
        let mut events = self.search_stream().events;
        let (start, stop) = self.unit_range();
        let at = |t: f64| events.partition_point(|event| event.time.met() < t);
        let (lower, upper) = (at(start), at(stop));
        events.truncate(upper);
        events.drain(..lower);
        Some(events)
    }

    fn exposure_samples(&self, step_seconds: f64) -> Option<Vec<ExposureSample>> {
        Some(exposure::samples(self, step_seconds))
    }

    fn last_modified(epoch: &DateTime<Utc>) -> Result<DateTime<Utc>, Error> {
        let paths = [
            find_grd::<S>(epoch),
            find_cpd::<S>(epoch),
            find_posatt::<S>(epoch),
        ];

        paths
            .iter()
            .flatten()
            .map(|path| {
                let modified = std::fs::metadata(path)?.modified()?;
                Ok::<DateTime<Utc>, Error>(DateTime::<Utc>::from(modified))
            })
            .collect::<Result<Vec<_>, Error>>()?
            .into_iter()
            .max()
            .ok_or_else(|| Error::FileNotFound(format!("no GECAM files for {epoch}")))
    }
}
