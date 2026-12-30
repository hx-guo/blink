//! GTI（好时间区间）。
//!
//! GECAM 的小时文件不覆盖整点到整点：抽查 GECAM-C 某小时的 GTI 只有 1763 s /
//! 3700 s，GECAM-A 某小时 1303 s / 3600 s，一小时常被切成一到四段。缺口是
//! SAA 穿越与过境安排造成的。曝光核算按 GTI 算，事例流也按同一份 GTI 过滤，
//! 分子分母口径必须一致——SVOM/GRM 上就是因为只在分母上用 GTI，紧挨缺口的
//! 本底窗伸进空区把均值压低，造出过整整两类假信号。

pub(super) struct GtiHdu {
    pub start: Vec<f64>,
    pub stop: Vec<f64>,
}

impl GtiHdu {
    pub fn from_fptr(
        fptr: &fitsio_pure::compat::fitsfile::FitsFile,
    ) -> Result<Self, fitsio_pure::compat::errors::Error> {
        let gti = fptr.hdu("GTI")?;
        Ok(Self {
            start: gti.read_col::<f64>(fptr, "START")?,
            stop: gti.read_col::<f64>(fptr, "STOP")?,
        })
    }

    /// 把没有任何事例的整秒从好时间里扣掉，返回扣掉的秒数。
    ///
    /// 截断的文件里 GTI 仍写整小时，照单全收会把没有数据的时间算成曝光。各路合起来
    /// 每秒至少有上千个事例，连着两个整秒一个事例都没有只能是没有数据。空的整秒不足
    /// 两个连着时什么也不改，正常文件的 GTI 因此逐位不变。
    pub fn remove_empty_seconds(&mut self, times: impl Iterator<Item = f64>) -> f64 {
        let Some(origin) = self.start.iter().copied().reduce(f64::min) else {
            return 0.0;
        };
        let origin = origin.floor();
        let end = self.stop.iter().copied().fold(origin, f64::max);
        let mut occupied = vec![false; (end - origin).ceil().max(0.0) as usize + 1];
        for time in times {
            let second = (time - origin).floor();
            if second >= 0.0
                && let Some(flag) = occupied.get_mut(second as usize)
            {
                *flag = true;
            }
        }
        let mut gaps: Vec<(f64, f64)> = Vec::new();
        let mut first = 0;
        while first < occupied.len() {
            let mut last = first;
            while last < occupied.len() && !occupied[last] {
                last += 1;
            }
            if last - first >= 2 {
                gaps.push((origin + first as f64, origin + last as f64));
            }
            first = last + 1;
        }
        self.cut(&gaps)
    }

    /// 把 `stamps` 各自所在的整秒 `[s, s+1)` 从好时间里去掉，返回去掉的秒数。
    /// `stamps` 须升序。空表时什么也不改。
    pub fn remove_seconds_of(&mut self, stamps: impl Iterator<Item = f64>) -> f64 {
        let mut gaps: Vec<(f64, f64)> = Vec::new();
        for second in stamps.map(f64::floor) {
            match gaps.last_mut() {
                Some(last) if second <= last.1 => last.1 = last.1.max(second + 1.0),
                _ => gaps.push((second, second + 1.0)),
            }
        }
        self.cut(&gaps)
    }

    /// 从好时间里挖掉 `gaps`（升序、互不相接），返回少掉的秒数。
    fn cut(&mut self, gaps: &[(f64, f64)]) -> f64 {
        if gaps.is_empty() {
            return 0.0;
        }
        let before = self.seconds_within(f64::NEG_INFINITY, f64::INFINITY);
        let (mut start, mut stop) = (Vec::new(), Vec::new());
        for (&from, &to) in self.start.iter().zip(&self.stop) {
            let mut cursor = from;
            for &(gap_from, gap_to) in gaps.iter().filter(|gap| gap.1 > from && gap.0 < to) {
                if gap_from > cursor {
                    start.push(cursor);
                    stop.push(gap_from);
                }
                cursor = gap_to;
            }
            if cursor < to {
                start.push(cursor);
                stop.push(to);
            }
        }
        (self.start, self.stop) = (start, stop);
        before - self.seconds_within(f64::NEG_INFINITY, f64::INFINITY)
    }

    /// `time` 是否落在某个 GTI 段内（闭区间，与 `seconds_within` 同一口径）。
    /// 段数只有个位数，线性扫描即可。
    pub fn contains(&self, time: f64) -> bool {
        self.start
            .iter()
            .zip(self.stop.iter())
            .any(|(start, stop)| time >= *start && time <= *stop)
    }

    /// GTI 与 `[from, to]` 的交集长度（秒）。
    pub fn seconds_within(&self, from: f64, to: f64) -> f64 {
        self.start
            .iter()
            .zip(self.stop.iter())
            .map(|(start, stop)| (stop.min(to) - start.max(from)).max(0.0))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gti(segments: &[(f64, f64)]) -> GtiHdu {
        GtiHdu {
            start: segments.iter().map(|(s, _)| *s).collect(),
            stop: segments.iter().map(|(_, e)| *e).collect(),
        }
    }

    #[test]
    fn a_segment_inside_the_window_counts_in_full() {
        assert_eq!(gti(&[(100.0, 400.0)]).seconds_within(0.0, 3600.0), 300.0);
    }

    #[test]
    fn segments_are_clipped_to_the_window() {
        // 位姿表一小时有 3700 个采样点，事例文件同样越过整点：越界那截不能
        // 计入本小时，否则重叠段会被相邻两小时各记一次，曝光分母偏大。
        assert_eq!(gti(&[(-100.0, 3600.0)]).seconds_within(0.0, 3600.0), 3600.0);
        assert_eq!(gti(&[(3000.0, 4000.0)]).seconds_within(0.0, 3600.0), 600.0);
    }

    #[test]
    fn several_segments_add_up() {
        // 抽查的 GECAM-C 小时就是四段
        let hour = gti(&[
            (0.0, 170.0),
            (1376.0, 2266.0),
            (2631.0, 3090.0),
            (3455.0, 3600.0),
        ]);
        assert_eq!(
            hour.seconds_within(0.0, 3600.0),
            170.0 + 890.0 + 459.0 + 145.0
        );
    }

    #[test]
    fn a_segment_outside_the_window_contributes_nothing() {
        // 负的交集必须夹到 0，不能把「离窗多远」当成曝光减掉
        assert_eq!(gti(&[(5000.0, 6000.0)]).seconds_within(0.0, 3600.0), 0.0);
        assert_eq!(
            gti(&[(5000.0, 6000.0), (0.0, 500.0)]).seconds_within(0.0, 3600.0),
            500.0
        );
    }

    #[test]
    fn an_empty_gti_is_zero_exposure_and_contains_nothing() {
        assert_eq!(gti(&[]).seconds_within(0.0, 3600.0), 0.0);
        assert!(!gti(&[]).contains(100.0));
    }

    #[test]
    fn the_gap_between_segments_is_outside() {
        let hour = gti(&[(0.0, 1000.0), (2500.0, 3600.0)]);
        assert!(hour.contains(500.0));
        assert!(!hour.contains(1000.4));
        assert!(!hour.contains(2499.5));
        assert!(hour.contains(3000.0));
    }

    #[test]
    fn seconds_without_any_event_are_taken_out() {
        // 0..100 s 的段里只有 10.x .. 19.x 与 50.x 有事例
        let mut hour = gti(&[(0.5, 100.0), (200.0, 203.0)]);
        let times = (10..20).chain([50, 200, 202]).map(|s| s as f64 + 0.3);
        let removed = hour.remove_empty_seconds(times);
        assert_eq!(hour.start, vec![10.0, 50.0, 200.0]);
        assert_eq!(hour.stop, vec![20.0, 51.0, 203.0]);
        assert_eq!(removed, 102.5 - 14.0);
    }

    #[test]
    fn a_single_empty_second_leaves_the_segments_untouched() {
        let mut hour = gti(&[(0.5, 4.5)]);
        assert_eq!(
            hour.remove_empty_seconds([0.6, 1.2, 3.3, 4.1].into_iter()),
            0.0
        );
        assert_eq!((hour.start, hour.stop), (vec![0.5], vec![4.5]));
    }

    #[test]
    fn listed_seconds_are_taken_out_and_neighbours_merge() {
        let mut hour = gti(&[(0.5, 10.0), (20.0, 30.0)]);
        // 0、25、26 三个整秒；15 与 40 本来就在好时间之外
        let removed = hour.remove_seconds_of([0.0, 15.0, 25.0, 26.0, 40.0].into_iter());
        assert_eq!(hour.start, vec![1.0, 20.0, 27.0]);
        assert_eq!(hour.stop, vec![10.0, 25.0, 30.0]);
        assert_eq!(removed, 0.5 + 2.0);
    }

    #[test]
    fn a_listed_second_at_the_end_shortens_the_segment() {
        let mut hour = gti(&[(0.0, 10.0)]);
        assert_eq!(hour.remove_seconds_of([9.0].into_iter()), 1.0);
        assert_eq!((hour.start, hour.stop), (vec![0.0], vec![9.0]));
    }

    #[test]
    fn no_listed_seconds_leave_the_segments_untouched() {
        let mut hour = gti(&[(0.5, 4.5)]);
        assert_eq!(hour.remove_seconds_of(std::iter::empty()), 0.0);
        assert_eq!((hour.start, hour.stop), (vec![0.5], vec![4.5]));
    }

    #[test]
    fn segment_bounds_are_inclusive() {
        let hour = gti(&[(0.0, 1000.0)]);
        assert!(hour.contains(0.0));
        assert!(hour.contains(1000.0));
        assert!(!hour.contains(-1e-9));
        assert!(!hour.contains(1000.0 + 1e-9));
    }
}
