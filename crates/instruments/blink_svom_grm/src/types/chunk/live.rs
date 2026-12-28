//! 搜索实际用到的事例流与活时间段。搜索、曝光（S5）、复核（S2）都从这里取，
//! 口径才一致：率的分子分母、候选本底与 GRB 判据的本底是同一批事例。

use super::Chunk;
use crate::types::{Event, SvomGrm};
use blink_core::traits::Event as _;
use blink_core::types::{ExposureSample, MissionElapsedTime, Position, Trajectory};

/// 一个小时文件里进入搜索的事例（准入、GTI 内、按时间排序）与活时间段。
/// 文件从整点前 100 s 起，那一截留作本底引导段，所以这里不截到本小时。
pub(super) struct LiveStream {
    pub events: Vec<Event>,
    /// 活时间段 (start, stop)，MET 秒：GTI 减去未标出的丢数
    pub segments: Vec<(f64, f64)>,
    /// 从 GTI 里切掉的丢数
    pub dropouts: Vec<(f64, f64)>,
    /// 落在 GTI 之外而丢掉的（准入）事例数
    pub outside_gti: usize,
}

impl Chunk {
    pub(super) fn live_stream(&self) -> LiveStream {
        let mut outside_gti = 0usize;
        let mut events = self
            .evt_file
            .into_iter()
            .filter(|event| event.keep())
            .filter(|event| {
                let inside = self.evt_file.gti_contains(event.time().met());
                if !inside {
                    outside_gti += 1;
                }
                inside
            })
            .collect::<Vec<_>>();
        // 三路各自内部会有几处微米级的时间抖动（1–5 个量化步），k 路归并把它
        // 原样传了出来，而 search_new 假定输入有序。幅度大到有害的回跳已在
        // `exclusion` 挡掉，剩下的排一下就干净了——数组本来就基本有序，代价很低。
        events.sort();
        // GTI 段内部还有没标出来的整段丢数（OPEN-QUESTIONS 第 36、37 条）：事例流里
        // 一段远长于泊松所能给出的空白，而 GTI 照算活时间。本底窗压在上面时分子少、
        // 分母不变，λ 被低估。把这类空白从活时间里切掉，交给 search_new 的多段夹取，
        // 与第 11 条处理 GTI 标出的缺口是同一个办法。
        let times: Vec<f64> = events.iter().map(|e| e.time().met()).collect();
        let (segments, dropouts) =
            split_at_dropouts(&self.evt_file.gti_segments(), &times, DROPOUT_MIN_GAP);
        LiveStream {
            events,
            segments,
            dropouts,
            outside_gti,
        }
    }

    /// 本小时 [整点, 下一整点) 内进入搜索的事例，按时间排序。整点前那 100 s 归上一
    /// 小时，跨小时拼接时不会重复。
    pub fn live_events(&self) -> Vec<Event> {
        let (start, stop) = (self.span[0].met(), self.span[1].met());
        let mut events = self.live_stream().events;
        events.retain(|e| (start..stop).contains(&e.time().met()));
        events
    }

    /// `live_events` 再补上本小时收尾处的事例。归档的小时文件在整点前 1 s 收尾，那 1 s 只在
    /// 下一小时文件的引导段里；不补的话，整点附近候选的本底窗会空出 1 s。`next` 为下一小时。
    pub(crate) fn live_events_to_hour_end(&self, next: Option<&Chunk>) -> Vec<Event> {
        let mut events = self.live_events();
        if let Some(next) = next {
            let own_end = self
                .live_segments()
                .last()
                .map_or(self.span[0].met(), |s| s.1);
            append_tail(
                &mut events,
                next.live_stream().events,
                own_end,
                self.span[1].met(),
                |e| e.time().met(),
            );
        }
        events
    }

    /// 本小时内的活时间段 (start, stop)，MET 秒
    pub fn live_segments(&self) -> Vec<(f64, f64)> {
        clip(
            &self.live_stream().segments,
            self.span[0].met(),
            self.span[1].met(),
        )
    }

    pub(super) fn exposure_samples_impl(&self, step: f64) -> Vec<ExposureSample> {
        let positions = Trajectory::<MissionElapsedTime<SvomGrm>, Position>::from(&self.orb_file);
        let mut samples = Vec::new();
        for (a, b) in self.live_segments() {
            let mut t = a;
            while t < b {
                // 每个采样点代表 [t, t + step) 与段的交集
                let seconds = (b - t).min(step);
                let met = t + seconds / 2.0;
                let position = positions
                    .interpolate(MissionElapsedTime::new(met))
                    .map(|p| p.state);
                samples.push(ExposureSample {
                    met,
                    seconds,
                    position,
                });
                t += step;
            }
        }
        samples
    }
}

/// 把 `tail` 里时刻在 `(own_end, hour_end)` 的接到 `events` 后面。自己文件覆盖到的
/// 时段一律用自己的，两个文件重叠处不会重复。
fn append_tail<E>(
    events: &mut Vec<E>,
    tail: Vec<E>,
    own_end: f64,
    hour_end: f64,
    met: impl Fn(&E) -> f64,
) {
    events.extend(tail.into_iter().filter(|e| {
        let t = met(e);
        t > own_end && t < hour_end
    }));
}

/// 各段截到 `[from, to]`，空段去掉。相邻小时文件重叠 100 s，不截会重复计时。
pub(super) fn clip(segments: &[(f64, f64)], from: f64, to: f64) -> Vec<(f64, f64)> {
    segments
        .iter()
        .map(|&(a, b)| (a.max(from), b.min(to)))
        .filter(|(a, b)| b > a)
        .collect()
}

/// 判为「丢数」的事例间隔下限（秒）。
///
/// 准入事例（ch25 起、扣标定源）在 GTI 内的速率实测不低于约 1 kc/s，20 ms 的空白
/// 在泊松下的期望计数 ≥ 20、概率 ≤ 2e-9；一天约 2e8 个间隔，最坏速率下也只会把
/// 不到一处真空白误切掉 20 ms，对曝光无影响。反过来，比它短的未切空白最多让 1 s
/// 本底窗的活时间多算 2%，λ 偏低不到 2%。全档案普查见 OPEN-QUESTIONS 第 37 条。
pub(super) const DROPOUT_MIN_GAP: f64 = 0.020;

/// 把 GTI 段在事例流的长空白处切开。`times` 是进入搜索的事例时刻（已排序、已按
/// GTI 过滤）。段内首个事例之前、末个事例之后的空白同样算（GTI 起止处数据晚到/早停）。
/// 返回 (切开后的活时间段, 被切掉的空白)。空白的两端取在相邻两个事例上。
pub(super) fn split_at_dropouts(
    gti: &[(f64, f64)],
    times: &[f64],
    min_gap: f64,
) -> (Vec<(f64, f64)>, Vec<(f64, f64)>) {
    let mut live = Vec::with_capacity(gti.len());
    let mut gaps = Vec::new();
    let mut i = 0usize;
    for &(a, b) in gti {
        while i < times.len() && times[i] < a {
            i += 1;
        }
        let mut seg_start = a;
        let mut prev = a;
        while i < times.len() && times[i] <= b {
            let t = times[i];
            if t - prev > min_gap {
                if prev > seg_start {
                    live.push((seg_start, prev));
                }
                gaps.push((prev, t));
                seg_start = t;
            }
            prev = t;
            i += 1;
        }
        if b - prev > min_gap {
            if prev > seg_start {
                live.push((seg_start, prev));
            }
            gaps.push((prev, b));
        } else if b > seg_start {
            live.push((seg_start, b));
        }
    }
    (live, gaps)
}

#[cfg(test)]
mod tests {
    use super::{append_tail, clip, split_at_dropouts};

    #[test]
    fn the_last_second_comes_from_the_next_file_once() {
        // 自己的文件到 3599.0；下一小时文件从 3500 起，两者在 3500–3599 重叠
        let mut events: Vec<f64> = (0..3600).map(f64::from).collect();
        let next: Vec<f64> = (7000..7400).map(|k| f64::from(k) * 0.5).collect();
        append_tail(&mut events, next, 3599.0, 3600.0, |&t| t);
        assert_eq!(events.len(), 3601);
        assert_eq!(events[3599..], [3599.0, 3599.5]);
    }

    #[test]
    fn dense_stream_keeps_the_segment_whole() {
        let times: Vec<f64> = (0..10_000).map(|k| 10.0 + k as f64 * 1e-3).collect();
        let (live, gaps) = split_at_dropouts(&[(10.0, 19.9995)], &times, 0.02);
        assert_eq!(live, vec![(10.0, 19.9995)]);
        assert!(gaps.is_empty());
    }

    #[test]
    fn inner_dropout_is_cut_out() {
        let mut times: Vec<f64> = (0..1000).map(|k| k as f64 * 1e-3).collect();
        times.extend((0..1000).map(|k| 1.599 + k as f64 * 1e-3));
        let (live, gaps) = split_at_dropouts(&[(0.0, 2.6)], &times, 0.02);
        assert_eq!(gaps.len(), 1);
        assert!((gaps[0].0 - 0.999).abs() < 1e-12 && (gaps[0].1 - 1.599).abs() < 1e-12);
        assert_eq!(live.len(), 2);
        assert_eq!(live[0].0, 0.0);
        assert!((live[1].1 - 2.6).abs() < 1e-12);
    }

    #[test]
    fn late_start_and_early_stop_are_cut() {
        let times: Vec<f64> = (0..1000).map(|k| 5.0 + k as f64 * 1e-3).collect();
        let (live, gaps) = split_at_dropouts(&[(4.0, 7.0)], &times, 0.02);
        assert_eq!(gaps.len(), 2);
        assert_eq!(live, vec![(5.0, 5.999)]);
    }

    #[test]
    fn two_segments_are_handled_independently() {
        let mut times: Vec<f64> = (0..100).map(|k| k as f64 * 1e-3).collect();
        times.extend((0..100).map(|k| 10.0 + k as f64 * 1e-3));
        let (live, gaps) = split_at_dropouts(&[(0.0, 0.0995), (10.0, 10.0995)], &times, 0.02);
        assert!(gaps.is_empty());
        assert_eq!(live, vec![(0.0, 0.0995), (10.0, 10.0995)]);
    }

    #[test]
    fn the_lead_in_before_the_hour_is_not_counted_twice() {
        let segments = [(-100.0, 1000.0), (2500.0, 3600.0), (3600.0, 3650.0)];
        assert_eq!(
            clip(&segments, 0.0, 3600.0),
            vec![(0.0, 1000.0), (2500.0, 3600.0)]
        );
    }
}
