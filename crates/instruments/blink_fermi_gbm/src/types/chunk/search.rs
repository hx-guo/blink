use blink_algorithms::detector_share::{MAX_DETECTOR_FRACTION, max_detector_fraction};
use blink_algorithms::snapshot_stepping::{SearchConfig, search_new};
use blink_core::traits::Event as _;
use blink_core::types::{
    Attitude, DetectorCounts, MissionElapsedTime, Position, Signal, Trajectory,
};
use std::sync::atomic::Ordering;
use uom::si::f64::*;

use super::Chunk;
use crate::types::{Detector, Event, FermiGbm};

/// 允许挤在同一个时间戳上的计数占窗内计数的最大比例。
///
/// 带电粒子穿过整星时十几个探头在同一个时间戳上各留一个沉积，而 TGF 的光子
/// 铺在几十到几百微秒上，这个比例是两者之间最干净的一刀。实测 2019-01-01 一
/// 天里 fa≤1e-5 的 41 个候选分成不重叠的两群：时长 54–394 µs、事例散在
/// 14–89 个时间戳上的那 9 个比例为 0.03–0.32，而时长 6–32 µs、8–14 个计数
/// 散在 6–10 个探头上（每探头一个）的那 32 个是 0.45–0.83。全体 47904 个
/// 候选里 96.3% 带后一种形态。
///
/// 阈值取在两群中间，还没有用更多天的数据定过，见本 crate 的
/// `OPEN-QUESTIONS.md`。
const MAX_SIMULTANEOUS_FRACTION: f64 = 0.35;

/// 窗内挤在同一个时间戳上的最大计数占窗内总计数的比例。
///
/// `events` 已按时间排序，时间相同的事例必然相邻，扫一遍取最长的一段即可。
/// 窗口两端都是事例的时刻本身（`Candidate` 的 start/stop 取自 `data[cursor]`
/// 与 `data[cursor + step]`），所以用闭区间比较，边界上的那一簇不会漏掉。
fn simultaneous_fraction(
    events: &[Event],
    start: MissionElapsedTime<FermiGbm>,
    stop: MissionElapsedTime<FermiGbm>,
) -> f64 {
    let low = events.partition_point(|event| event.time() < start);
    let high = events.partition_point(|event| event.time() <= stop);
    let window = &events[low..high];
    if window.is_empty() {
        return 0.0;
    }

    let (mut longest, mut run) = (1usize, 1usize);
    for pair in window.windows(2) {
        run = if pair[1].time() == pair[0].time() {
            run + 1
        } else {
            1
        };
        longest = longest.max(run);
    }

    longest as f64 / window.len() as f64
}

/// 溢出对：b0 与 b1 在同一时刻都落进溢出道（PHA 127，约 40 MeV 以上）。TTE 时戳
/// 量化 2 µs，允许差一格；取 1.5 格是因为 f64 在 MET 5e8 处的间隔约 0.1 µs，
/// 正好取 2 µs 时差一格的对会随舍入时有时无。
const OVERFLOW_PAIR_TOLERANCE: f64 = 3e-6;
/// 溢出对的回看窗：最佳格起点之前这么多秒内到格末之间。
///
/// 实测（2012-11..2016-07，1300 天）溢出对落在格起点前几十微秒或格内，窗长从
/// 50 µs 放到 1 ms 选出的集合不变，取 1 ms 只为留余量；偶然期望按溢出对速率
/// 0.3/s 算是每候选 3e-4。
const OVERFLOW_PAIR_LOOKBACK: f64 = 1e-3;

/// `b0` 里与 `b1` 某个时刻相差不超过容差的那些时刻（两边都已升序）。
fn coincident_times(b0: &[f64], b1: &[f64]) -> Vec<f64> {
    b0.iter()
        .filter(|t| {
            let i = b1.partition_point(|x| *x < **t - OVERFLOW_PAIR_TOLERANCE);
            b1.get(i).is_some_and(|x| *x - **t <= OVERFLOW_PAIR_TOLERANCE)
        })
        .copied()
        .collect()
}

/// `pairs`（升序）里有没有落在格前回看窗到格末之间的。
fn follows_overflow_pair(pairs: &[f64], best_start: f64, best_stop: f64) -> bool {
    let i = pairs.partition_point(|t| *t < best_start - OVERFLOW_PAIR_LOOKBACK);
    pairs.get(i).is_some_and(|t| *t <= best_stop)
}

/// 本小时两个 BGO 的溢出对时刻（升序）。
///
/// 一次高能宇宙线簇射同时穿过两块 BGO，两路各留一个溢出道事例，随后几百微秒内
/// 两路都冒出一串软计数——同时性判据看不到它，因为溢出道在 `Event::keep` 里就被
/// 丢掉了，而跟在后面的软计数分散在几十个时间戳上。所以这里直接回到原始事例流找。
fn overflow_pairs(chunk: &Chunk) -> Vec<f64> {
    const OVERFLOW: i16 = 127;
    let overflow_times = |detector: Detector| -> Vec<f64> {
        let mut times: Vec<f64> = chunk
            .tte_files
            .iter()
            .filter(|file| file.detector == detector)
            .flat_map(|file| {
                file.time()
                    .iter()
                    .zip(file.pha().iter())
                    .filter(|(_, pha)| **pha == OVERFLOW)
                    .map(|(time, _)| *time)
            })
            .collect();
        times.sort_by(f64::total_cmp);
        times
    };
    coincident_times(
        &overflow_times(Detector::Bgo0),
        &overflow_times(Detector::Bgo1),
    )
}

/// 逐路计数的基线窗半宽（秒）。与 GECAM 同口径。
const DETECTOR_BASELINE_SECONDS: f64 = 1.0;

/// 候选窗与邻域基线窗内的逐路计数，14 个槽按 `Detector::UNIT_NAMES` 排。
///
/// 这个量**事后无法从候选表复原**，不当场存下来，日后要做方向分析就得重读
/// 全部 TTE。用途是方向：12 个 NaI 朝向各不相同，逐路计数的相对高低就编码了
/// 入射方向；更省事的一问是"从天顶来还是从地球来"，朝地那几路亮不亮，
/// 直接分开 TGF 与 GRB、TGF 与 TEB。
///
/// 注意分组与逐路是两件事：搜索按**类型**分 3 组（12 个 NaI 合成一组 + b0 + b1），
/// 合成那一步正是把方向信息抹掉的地方，所以这里按 `Event::unit` 逐路数。
///
/// 基线窗一并存，否则分不清"这一路亮"和"这一路本来就快"。
///
/// 2017-10 之前的年份只有 2 路 BGO，12 个 NaI 的槽会是零——那是**如实记录
/// 没有数据**，不是这几路没响应。判方向前先看 `baseline` 是不是也为零。
fn detector_counts(
    events: &[Event],
    start: MissionElapsedTime<FermiGbm>,
    stop: MissionElapsedTime<FermiGbm>,
) -> DetectorCounts {
    let (start, stop) = (start.met(), stop.met());
    let (before, after) = (
        start - DETECTOR_BASELINE_SECONDS,
        stop + DETECTOR_BASELINE_SECONDS,
    );

    let slots = Detector::UNIT_NAMES.len();
    let mut window = vec![0u32; slots];
    let mut baseline = vec![0u32; slots];
    let lower = events.partition_point(|event| event.time().met() < before);
    let upper = events.partition_point(|event| event.time().met() <= after);
    for event in &events[lower..upper] {
        let slot = event.unit as usize;
        if slot >= slots {
            continue;
        }
        let time = event.time().met();
        if time >= start && time <= stop {
            window[slot] += 1;
        } else {
            baseline[slot] += 1;
        }
    }

    DetectorCounts {
        window,
        baseline,
        baseline_seconds: 2.0 * DETECTOR_BASELINE_SECONDS,
    }
}

impl Chunk {
    /// 本小时搜索所用的事例，按时间排序：准入（`keep`）、裁到本小时、落在各探头
    /// GTI 并集之内。第二个返回值是本小时内落在 GTI 之外而丢掉的事例数。
    /// 搜索与复核（`blink vet`）都从这里取，两边看到的是同一批事例。
    pub fn events_in_gti(&self) -> (Vec<Event>, usize) {
        // NaI 与 BGO 分组搜索：两者的响应差得太远，合成一路等于拿 BGO 的信号去
        // 配 NaI 的本底。`group_number` 取本小时实际到齐的类型数，这样只有 BGO
        // 的年份自动退回单组、不必付分组的试验次数惩罚。
        // 先按事例总数把容量要够：十几路加起来一小时有三千多万条，从零翻倍
        // 增长要重新分配二十几次、白搬约 1 GB。keep 之后只会更少，不会更多。
        let mut events: Vec<Event> =
            Vec::with_capacity(self.tte_files.iter().map(|file| file.len()).sum());
        for file in &self.tte_files {
            let group = self
                .groups
                .iter()
                .position(|detector| *detector == file.detector)
                .expect("每个 TTE 的类型都在 groups 里") as u8;
            events.extend(
                file.time()
                    .iter()
                    .zip(file.pha().iter())
                    .map(|(time, channel)| Event {
                        time: MissionElapsedTime::new(*time),
                        channel: *channel,
                        detector: file.detector,
                        unit: file.unit,
                        group,
                    })
                    .filter(Event::keep),
            );
        }
        // 十几路事例流拼起来必然是乱的，而 search_new 假定输入按时间有序。
        events.sort();

        // 逐小时文件带着整点前 120 s 的事例（TSTART = 整点 − 120 s，上一小时的文件到
        // 整点为止、不重叠），先按本小时裁掉——那一截归上一小时的 chunk 管，不是丢数据，
        // 不单独记账。再按各探头 GTI 的并集过滤并把它当活时间：GTI 在 SAA 进入处截止，
        // 之后到下一文件之前是死区，本底窗不能伸进去（见 `Chunk::gti_union`）。
        let (start, stop) = (self.span[0].met(), self.span[1].met());
        events.retain(|e| {
            let t = e.time().met();
            t >= start && t <= stop
        });
        let gti_seconds = self.gti_union();
        let inside = |t: f64| gti_seconds.iter().any(|g| t >= g[0] && t <= g[1]);
        let before = events.len();
        events.retain(|e| inside(e.time().met()));
        let n_outside = before - events.len();
        (events, n_outside)
    }
}

pub(super) fn search(chunk: &Chunk) -> Vec<Signal<Event>> {
    let (events, n_outside) = chunk.events_in_gti();
    let gti: Vec<[MissionElapsedTime<FermiGbm>; 2]> = chunk
        .gti_union()
        .iter()
        .map(|g| [MissionElapsedTime::new(g[0]), MissionElapsedTime::new(g[1])])
        .collect();

    let results = search_new(
        &events,
        chunk.groups.len(),
        chunk.span[0],
        chunk.span[1],
        &gti,
        SearchConfig {
            min_duration: Time::new::<uom::si::time::microsecond>(0.0),
            max_duration: Time::new::<uom::si::time::millisecond>(1.0),
            neighbor: Time::new::<uom::si::time::second>(1.0),
            hollow: Time::new::<uom::si::time::millisecond>(10.0),
            false_positive_per_year: 20.0,
            min_number: 8,
            // 三组里要求两组同时越线，用来挡穿过整星的宇宙线
            coincidence: 2,
        },
    );

    let attitudes = Trajectory::<MissionElapsedTime<FermiGbm>, Attitude>::from(&chunk.poshist);
    let positions = Trajectory::<MissionElapsedTime<FermiGbm>, Position>::from(&chunk.poshist);

    let mut n_dropped = 0usize;
    let mut n_without_attitude = 0usize;
    let mut n_single_detector = 0usize;
    let mut n_simultaneous = 0usize;
    let mut n_overflow_pair = 0usize;
    let pairs = overflow_pairs(chunk);
    let signals = results
        .into_iter()
        .filter_map(|candidate| {
            // 逐组符合挡不住穿过整星的带电粒子——它的定义特征恰恰就是多个
            // 探测器同时响应，组间符合反而在挑它。分开两者要看时间结构。
            // 判据用最显著的那一格，它由 start 偏移 delay 得到；两者都是事例
            // 的时刻，差与和都在 f64 下精确，复原不出偏差。
            let best_start = candidate.start + candidate.delay;
            let best_stop = best_start + candidate.bin_size_best;
            if simultaneous_fraction(&events, best_start, best_stop) > MAX_SIMULTANEOUS_FRACTION {
                n_simultaneous += 1;
                return None;
            }

            // 溢出对之后的软计数串。丢不丢由选项定，数目总是记下来。
            if follows_overflow_pair(&pairs, best_start.met(), best_stop.met()) {
                n_overflow_pair += 1;
                if chunk.options.overflow_pair_veto {
                    return None;
                }
            }

            // 单路毛刺否决：候选窗里一路探测器占了绝大多数计数就不是暴发。
            // 组间符合已经挡住只在 NaI 里的毛刺，试跑日没有候选超过 0.8；这里与其余
            // 仪器口径一致。
            if max_detector_fraction(&events, candidate.start, candidate.stop, |e| e.detector)
                > MAX_DETECTOR_FRACTION
            {
                n_single_detector += 1;
                return None;
            }
            let peak = candidate.start + candidate.bin_size_best / 2.0;
            let Some(position) = positions.interpolate(peak) else {
                n_dropped += 1;
                return None;
            };
            // 姿态只是元数据，缺了不丢候选，留空并记账
            let attitude = attitudes.interpolate(peak).map(|a| a.state);
            if attitude.is_none() {
                n_without_attitude += 1;
            }
            Some(Signal {
                start: candidate.start,
                stop: candidate.stop,
                bin_size_min: candidate.bin_size_min,
                bin_size_max: candidate.bin_size_max,
                bin_size_best: candidate.bin_size_best,
                delay: candidate.delay,
                count: candidate.count,
                mean: candidate.mean,
                sf: candidate.sf(),
                false_positive_per_year: candidate.false_positive_per_year(),
                attitude,
                position: position.state,
                // GBM 没有反符合探测器
                acd: None,
                // 暂未填：GBM 14 路 NaI 本可定向，但全量正在跑，不中途改产物内容
                // ——见 blink_core::DetectorCounts
                detectors: Some(detector_counts(&events, candidate.start, candidate.stop)),
                features: None,
            })
        })
        .collect::<Vec<_>>();

    chunk
        .dropped_no_ephemeris
        .store(n_dropped, Ordering::Relaxed);
    chunk
        .without_attitude
        .store(n_without_attitude, Ordering::Relaxed);
    chunk
        .dropped_single_detector
        .store(n_single_detector, Ordering::Relaxed);
    chunk
        .dropped_simultaneous
        .store(n_simultaneous, Ordering::Relaxed);
    chunk
        .overflow_pair_candidates
        .store(n_overflow_pair, Ordering::Relaxed);
    chunk.events_outside_gti.store(n_outside, Ordering::Relaxed);

    signals
}

#[cfg(test)]
mod tests {
    use super::*;

    fn events(times: &[f64]) -> Vec<Event> {
        times
            .iter()
            .map(|time| Event {
                time: MissionElapsedTime::new(*time),
                channel: 40,
                detector: Detector::Nai,
                unit: 0,
                group: 0,
            })
            .collect()
    }

    fn event_at(time: f64, unit: u8) -> Event {
        Event {
            time: MissionElapsedTime::new(time),
            channel: 40,
            detector: if unit < 12 {
                Detector::Nai
            } else if unit == 12 {
                Detector::Bgo0
            } else {
                Detector::Bgo1
            },
            unit,
            group: 0,
        }
    }

    #[test]
    fn per_unit_counts_split_the_window_from_the_baseline() {
        // 三条在窗内（n0, n0, b1），两条在基线窗内（n5 各一侧）。
        let events = vec![
            event_at(1000.0 - 0.5, 5),
            event_at(1000.001, 0),
            event_at(1000.002, 0),
            event_at(1000.003, 13),
            event_at(1000.01 + 0.5, 5),
        ];
        let counts = detector_counts(
            &events,
            MissionElapsedTime::new(1000.0),
            MissionElapsedTime::new(1000.01),
        );
        assert_eq!(counts.window.len(), 14);
        assert_eq!(counts.window[0], 2, "n0 窗内两条");
        assert_eq!(counts.window[13], 1, "b1 窗内一条");
        assert_eq!(counts.window[5], 0, "n5 的两条都在窗外");
        assert_eq!(counts.baseline[5], 2, "n5 基线窗内两条");
        assert_eq!(counts.baseline[0], 0);
        assert_eq!(counts.baseline_seconds, 2.0 * DETECTOR_BASELINE_SECONDS);
    }

    #[test]
    fn a_bgo_only_hour_leaves_the_nai_slots_zero() {
        // 2017-10 之前只有 2 路 BGO：12 个 NaI 的槽是「没有数据」而不是
        // 「没响应」，window 与 baseline 同时为零才是那个意思。
        let events = vec![
            event_at(1000.001, 12),
            event_at(1000.002, 13),
            event_at(1000.5, 12),
        ];
        let counts = detector_counts(
            &events,
            MissionElapsedTime::new(1000.0),
            MissionElapsedTime::new(1000.01),
        );
        assert_eq!(&counts.window[0..12], &[0u32; 12]);
        assert_eq!(&counts.baseline[0..12], &[0u32; 12]);
        assert_eq!(counts.window[12], 1);
        assert_eq!(counts.baseline[12], 1);
    }

    #[test]
    fn every_archive_detector_name_has_a_unit_index() {
        // 逐路计数的下标就是这个，认不出代号会在载入时 panic，
        // 所以归档里出现的每个代号都必须在表里。
        for (i, name) in Detector::UNIT_NAMES.iter().enumerate() {
            assert_eq!(Detector::unit_index(name), Some(i as u8), "{name}");
        }
        for detector in Detector::ALL {
            for name in detector.names() {
                assert!(
                    Detector::unit_index(name).is_some(),
                    "{name} 不在 UNIT_NAMES 里"
                );
            }
        }
        assert_eq!(Detector::unit_index("n12"), None);
    }

    #[test]
    fn overflow_pairs_need_both_detectors_within_one_tick() {
        // MET 5e8 处差一格（2 µs）的对不能因舍入丢掉，差两格的不算。
        let t = 500_000_000.0;
        let b0 = [t, t + 1.0, t + 2.0, t + 3.0];
        let b1 = [t, t + 1.0 + 2e-6, t + 2.0 + 4e-6, t + 3.0 - 2e-6];
        assert_eq!(coincident_times(&b0, &b1), vec![b0[0], b0[1], b0[3]]);
        assert!(coincident_times(&b0, &[]).is_empty());
    }

    #[test]
    fn an_overflow_pair_counts_from_the_lookback_to_the_bin_end() {
        let (start, stop) = (1000.0, 1000.0003);
        assert!(follows_overflow_pair(&[1000.0 - 20e-6], start, stop), "格前几十微秒");
        assert!(follows_overflow_pair(&[1000.0001], start, stop), "格内");
        assert!(!follows_overflow_pair(&[1000.0 - 1.1e-3], start, stop), "回看窗之前");
        assert!(!follows_overflow_pair(&[1000.0004], start, stop), "格末之后");
        assert!(!follows_overflow_pair(&[], start, stop));
        // 窗前窗后各一对、窗内没有
        assert!(!follows_overflow_pair(&[999.0, 1001.0], start, stop));
    }

    fn fraction(times: &[f64]) -> f64 {
        let events = events(times);
        let (start, stop) = (events[0].time(), events[events.len() - 1].time());
        simultaneous_fraction(&events, start, stop)
    }

    #[test]
    fn photons_spread_in_time_give_a_small_fraction() {
        // 十个各不相同的时刻，最长的一段就是一个事例。
        let times: Vec<f64> = (0..10).map(|i| 1000.0 + i as f64 * 1e-5).collect();
        assert!((fraction(&times) - 0.1).abs() < 1e-12);
    }

    #[test]
    fn a_particle_crossing_the_spacecraft_gives_a_large_fraction() {
        // 一个孤立事例加九个同时刻的沉积，正是宇宙线的形态。
        let mut times = vec![1000.0];
        times.extend(std::iter::repeat_n(1000.000_006, 9));
        assert!(fraction(&times) > MAX_SIMULTANEOUS_FRACTION);
        assert!((fraction(&times) - 0.9).abs() < 1e-12);
    }

    #[test]
    fn the_window_bounds_are_inclusive() {
        // 端点上的那一簇必须算进来：候选窗的两端本来就取自事例的时刻，
        // 用开区间会把整簇漏在窗外。
        let times = [1000.0, 1000.000_002, 1000.000_002, 1000.000_004];
        let events = events(&times);
        let low = MissionElapsedTime::new(1000.000_002);
        let high = MissionElapsedTime::new(1000.000_004);
        assert!((simultaneous_fraction(&events, low, high) - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn an_empty_window_is_not_rejected() {
        let events = events(&[1000.0, 1001.0]);
        let start = MissionElapsedTime::new(1000.5);
        let stop = MissionElapsedTime::new(1000.6);
        assert_eq!(simultaneous_fraction(&events, start, stop), 0.0);
    }
}
