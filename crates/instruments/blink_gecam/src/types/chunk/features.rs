//! 最佳格的形态量：候选生成时从**搜索自己用的那条事例流**现场算。
//!
//! 窗口是搜索的最佳格 `[start + delay, start + delay + bin_size_best]`（两端闭合），
//! 事例经过与搜索相同的准入、GTI 过滤与双增益去重，所以 `n_core` 应与候选的
//! `count` 相等——不等就说明窗口复原错了。离线重算要过的对账在这里不存在。
//!
//! 只记录，不判。判选用哪几个量、阈取多少，见 OPEN-QUESTIONS 第 42 条。

use blink_algorithms::poisson;
use blink_core::traits::Event as _;
use std::collections::{BTreeMap, BTreeSet};
use uom::si::f64::Time;

use super::Chunk;
use super::search::{SEARCH_HOLLOW_MILLISECONDS, SEARCH_NEIGHBOR_SECONDS};
use crate::types::Event;
use crate::types::instrument::Satellite;

/// 本底窗：最佳格两侧各 `[GUARD, HALF]` 秒，与搜索的 `neighbor / 2`、`hollow / 2`
/// 同宽；活时间按 GTI 交集算。
const BG_HALF_SECONDS: f64 = SEARCH_NEIGHBOR_SECONDS / 2.0;
const BG_GUARD_SECONDS: f64 = SEARCH_HOLLOW_MILLISECONDS / 2.0 / 1000.0;
/// CPD–GRD 近同戳的容差：覆盖双增益两支路约 100 ns 的固定延迟（第 32 条）。
const CPD_NEAR_SECONDS: f64 = 1.0e-7;

/// 簇计数的单链接尺度。取第 22 条量出来的那个常数：双增益两支路约 100 ns 的固定
/// 延迟加量化，与候选、阈值无关。GECAM-B 上按它并簇之后，安静段的事例流在
/// 1 µs–10 ms 五个尺度上与泊松一致，所以"簇数"是零假设站得住的计数。
/// **这里只数、不并**：搜索用的事例流不动，真 TGF 的光子一个不少。
pub(super) const CLUSTER_TAU_SECONDS: f64 = 150.0e-9;

/// 时间有序的事例按相邻间隔 ≤ `CLUSTER_TAU_SECONDS` 单链接，返回簇数。
fn clusters<S: Satellite>(events: &[Event<S>]) -> usize {
    let mut count = 0usize;
    let mut previous = f64::NEG_INFINITY;
    for event in events {
        let t = event.time().met();
        if t - previous > CLUSTER_TAU_SECONDS {
            count += 1;
        }
        previous = t;
    }
    count
}

/// 每个 150 ns 簇只留最早那一条：簇搜索用的事件流（见 `search`）。
pub(super) fn cluster_heads<S: Satellite>(events: &[Event<S>]) -> Vec<Event<S>> {
    let mut previous = f64::NEG_INFINITY;
    events
        .iter()
        .filter(|event| {
            let t = event.time().met();
            let head = t - previous > CLUSTER_TAU_SECONDS;
            previous = t;
            head
        })
        .cloned()
        .collect()
}

impl<S: Satellite> Chunk<S> {
    /// 候选最佳格 `[t0, t1]`（MET 秒）的形态量。`events` 是
    /// [`Chunk::search_stream`] 给的那条流。
    ///
    /// | 名字 | 含义 |
    /// |---|---|
    /// | `n_core` | 最佳格内 GRD 事例数（对账量） |
    /// | `n_grd_live` / `n_cpd_live` | 这一小时有数据的 GRD / CPD 路数（没有 CPD 产品时不写后者） |
    /// | `n_det_hit` | 最佳格内点亮的探头路数 |
    /// | `f2_n` / `f3_n` | 落在 ≥2 / ≥3 重严格同戳组里的事例数 |
    /// | `max_mult` | 最大同戳重数 |
    /// | `q` | 最佳格起点处 float64 的 ulp（秒），算同戳偶然期望要用 |
    /// | `hard_core` | 最佳格内 ≥ 200 keV 的事例数 |
    /// | `bg_n` / `bg_hard` / `bg_live_s` | 两侧本底窗的事例数、其中 ≥ 200 keV 的、活时间 |
    /// | `n_core_m150` / `bg_n_m150` | 最佳格内 / 本底窗内的 150 ns 簇数 |
    /// | `fa_m150` | 簇零假设下的 `P(X ≥ n_core_m150) × 年 / 窗长`，试验数口径与 `fa` 相同；本底活时间为零时不写 |
    /// | `cpd_core` | 最佳格内 CPD 事例数（没有 CPD 产品的小时不写这三项） |
    /// | `cpd_same0` / `cpd_near100ns` | 其中与某个 GRD 事例时戳相等 / 相差 ≤ 100 ns 的个数 |
    pub fn best_bin_features(
        &self,
        events: &[Event<S>],
        t0: f64,
        t1: f64,
    ) -> BTreeMap<String, f64> {
        let time = |event: &Event<S>| event.time().met();
        let lower = events.partition_point(|event| time(event) < t0);
        let upper = events.partition_point(|event| time(event) <= t1);
        let core = &events[lower..upper];
        let hard_channel = self.evt_file.hard_channel();
        let hard = |slice: &[Event<S>]| slice.iter().filter(|e| e.channel >= hard_channel).count();

        let (mut f2, mut f3, mut max_mult) = (0usize, 0usize, 0usize);
        for stamp in core.chunk_by(|a, b| time(a) == time(b)) {
            let multiplicity = stamp.len();
            f2 += if multiplicity >= 2 { multiplicity } else { 0 };
            f3 += if multiplicity >= 3 { multiplicity } else { 0 };
            max_mult = max_mult.max(multiplicity);
        }
        let detectors: BTreeSet<u8> = core.iter().map(|event| event.detector_id).collect();

        let (mut bg_n, mut bg_hard, mut bg_clusters, mut bg_live) = (0usize, 0usize, 0usize, 0.0);
        for (from, to) in [
            (t0 - BG_HALF_SECONDS, t0 - BG_GUARD_SECONDS),
            (t1 + BG_GUARD_SECONDS, t1 + BG_HALF_SECONDS),
        ] {
            let a = events.partition_point(|event| time(event) < from);
            let b = events.partition_point(|event| time(event) <= to);
            bg_n += b - a;
            bg_hard += hard(&events[a..b]);
            bg_clusters += clusters(&events[a..b]);
            bg_live += self.evt_file.gti_seconds_within(from, to);
        }
        let core_clusters = clusters(core);

        let mut out: BTreeMap<String, f64> = [
            ("n_core", core.len() as f64),
            (
                "n_grd_live",
                (self.evt_file.detector_count() - self.evt_file.stub_detectors()) as f64,
            ),
            ("n_det_hit", detectors.len() as f64),
            ("f2_n", f2 as f64),
            ("f3_n", f3 as f64),
            ("max_mult", max_mult as f64),
            ("q", t0.next_up() - t0),
            ("hard_core", hard(core) as f64),
            ("bg_n", bg_n as f64),
            ("bg_hard", bg_hard as f64),
            ("bg_live_s", bg_live),
            ("n_core_m150", core_clusters as f64),
            ("bg_n_m150", bg_clusters as f64),
        ]
        .into_iter()
        .map(|(name, value)| (name.to_string(), value))
        .collect();
        if let Some(fa) =
            cluster_false_alarms_per_year(core_clusters, bg_clusters, bg_live, t1 - t0)
        {
            out.insert("fa_m150".to_string(), fa);
        }

        if let Some(cpd) = self.cpd_file.as_ref() {
            let cpd_times = cpd.times_within(t0, t1);
            let (mut same, mut near) = (0usize, 0usize);
            for &t in cpd_times {
                // 最近的 GRD 事例（全流，不限于最佳格）
                let k = events.partition_point(|event| time(event) < t);
                let nearest = [k.checked_sub(1), Some(k)]
                    .into_iter()
                    .flatten()
                    .filter_map(|i| events.get(i))
                    .map(|event| (time(event) - t).abs())
                    .fold(f64::INFINITY, f64::min);
                same += (nearest == 0.0) as usize;
                near += (nearest <= CPD_NEAR_SECONDS) as usize;
            }
            out.insert("n_cpd_live".to_string(), cpd.detector_count() as f64);
            out.insert("cpd_core".to_string(), cpd_times.len() as f64);
            out.insert("cpd_same0".to_string(), same as f64);
            out.insert("cpd_near100ns".to_string(), near as f64);
        }
        out
    }
}

/// 簇零假设下的名义误报率：本底簇率 × 窗长当泊松期望。本底活时间或簇数为零时
/// 估不出率，返回 `None`。
fn cluster_false_alarms_per_year(
    core: usize,
    background: usize,
    background_live_s: f64,
    width_s: f64,
) -> Option<f64> {
    if background == 0 || background_live_s <= 0.0 || width_s <= 0.0 {
        return None;
    }
    let mean = background as f64 / background_live_s * width_s;
    Some(poisson::false_positive_per_year(
        poisson::sf(mean, core as u32),
        Time::new::<uom::si::time::second>(width_s),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::instrument::SatC;
    use blink_core::types::MissionElapsedTime;

    fn event(time: f64, detector_id: u8) -> Event<SatC> {
        Event {
            time: MissionElapsedTime::new(time),
            channel: 100,
            detector_id,
            gain_type: 0,
            dead_time: 4.0,
            evt_type: 1,
            flag: 0,
        }
    }

    #[test]
    fn clusters_link_neighbours_within_150_ns_and_chain_through_them() {
        let events = [
            event(1.0, 1),
            event(1.0 + 100e-9, 2),
            event(1.0 + 200e-9, 3), // 与上一条差 100 ns，链进同一簇
            event(1.0 + 1e-6, 4),   // 隔开 800 ns，另起一簇
            event(2.0, 5),
        ];
        assert_eq!(clusters(&events), 3);
        assert_eq!(clusters::<SatC>(&[]), 0);
        let heads: Vec<u8> = cluster_heads(&events)
            .iter()
            .map(|e| e.detector_id)
            .collect();
        assert_eq!(heads, vec![1, 4, 5]);
    }

    #[test]
    fn the_cluster_rate_uses_the_same_trials_convention_as_the_search() {
        // 本底 1000 簇/s、窗 100 µs → 期望 0.1；10 簇
        let fa = cluster_false_alarms_per_year(10, 1000, 1.0, 1e-4).unwrap();
        let reference = poisson::false_positive_per_year(
            poisson::sf(0.1, 10),
            Time::new::<uom::si::time::second>(1e-4),
        );
        assert!((fa / reference - 1.0).abs() < 1e-9);
    }

    #[test]
    fn no_background_gives_no_rate_rather_than_infinite_significance() {
        assert!(cluster_false_alarms_per_year(10, 0, 1.0, 1e-4).is_none());
        assert!(cluster_false_alarms_per_year(10, 5, 0.0, 1e-4).is_none());
    }
}
