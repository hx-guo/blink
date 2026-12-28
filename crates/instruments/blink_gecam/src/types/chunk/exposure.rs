//! 曝光采样（管线 S5）：搜索实际用到的活时间沿轨道的分布。
//!
//! 活时间与搜索同一口径：事例文件自带的 GTI，截到本小时内。搜索把事例按这份 GTI
//! 过滤、本底窗按它夹取，所以率的分子分母用的是同一段时间。

use blink_core::types::{ExposureSample, MissionElapsedTime, Position, Trajectory};

use super::Chunk;
use crate::types::instrument::{Gecam, Satellite};

/// 把 GTI 段截到 `[start, stop]` 并合并重叠的段：文件里的段若有重叠，直接相加
/// 会把同一段时间记两次。
pub(super) fn live_segments(mut rows: Vec<(f64, f64)>, start: f64, stop: f64) -> Vec<(f64, f64)> {
    for row in rows.iter_mut() {
        *row = (row.0.max(start), row.1.min(stop));
    }
    rows.retain(|row| row.1 > row.0);
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, f64)> = Vec::new();
    for row in rows {
        match out.last_mut() {
            Some(last) if row.0 <= last.1 => last.1 = last.1.max(row.1),
            _ => out.push(row),
        }
    }
    out
}

pub(super) fn samples<S: Satellite>(chunk: &Chunk<S>, step: f64) -> Vec<ExposureSample> {
    let positions = Trajectory::<MissionElapsedTime<Gecam<S>>, Position>::from(&chunk.posatt_file);
    let segments = live_segments(
        chunk.evt_file.gti_segments(),
        chunk.span[0].met(),
        chunk.span[1].met(),
    );
    let mut out = Vec::new();
    for (a, b) in segments {
        let n = ((b - a) / step).ceil() as usize;
        for i in 0..n {
            // 每个采样点代表 [t, t + step) 与段的交集
            let t = a + i as f64 * step;
            let seconds = (b - t).min(step);
            if seconds <= 0.0 {
                continue;
            }
            let met = t + seconds / 2.0;
            // 与搜索给候选定位的两道闸相同：插得出来，且离最近的好位姿行够近
            let position = positions
                .interpolate(MissionElapsedTime::new(met))
                .filter(|_| chunk.posatt_file.has_usable_position(met))
                .map(|p| p.state);
            out.push(ExposureSample {
                met,
                seconds,
                position,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::live_segments;

    #[test]
    fn segments_are_clipped_and_overlaps_are_counted_once() {
        let rows = vec![
            (-50.0, 100.0),
            (90.0, 200.0),
            (3500.0, 3700.0),
            (4000.0, 4100.0),
        ];
        assert_eq!(
            live_segments(rows, 0.0, 3600.0),
            vec![(0.0, 200.0), (3500.0, 3600.0)]
        );
    }

    #[test]
    fn separate_segments_stay_separate() {
        let rows = vec![(10.0, 20.0), (20.5, 30.0)];
        assert_eq!(live_segments(rows.clone(), 0.0, 100.0), rows);
    }
}
