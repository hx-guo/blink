use crate::types::Position;

/// 曝光沿轨道的一个采样：活时间 `[met − seconds/2, met + seconds/2)` 里卫星在
/// `position`。取不到星历时 `position` 为 `None`——这段活时间照样算进总数，但落不到
/// 地图上，调用方要单独计数，不能静默丢掉。
#[derive(Clone, Debug)]
pub struct ExposureSample {
    pub met: f64,
    pub seconds: f64,
    pub position: Option<Position>,
}

impl ExposureSample {
    /// 沿活时间段 `segments`（MET 秒，互不重叠）每 `step` 秒取一点，`position` 给星下点。
    /// 每点代表 `[t, t + step)` 与段的交集，段尾不足一步的按实际长度计。
    pub fn along(
        segments: impl IntoIterator<Item = [f64; 2]>,
        step: f64,
        position: impl Fn(f64) -> Option<Position>,
    ) -> Vec<Self> {
        let mut samples = Vec::new();
        for [a, b] in segments {
            let mut t = a;
            while t < b {
                let seconds = (b - t).min(step);
                let met = t + seconds / 2.0;
                samples.push(Self {
                    met,
                    seconds,
                    position: position(met),
                });
                t += step;
            }
        }
        samples
    }
}

#[cfg(test)]
mod tests {
    use super::ExposureSample;

    #[test]
    fn the_samples_add_up_to_the_live_time() {
        let samples = ExposureSample::along([[0.0, 2.5], [10.0, 10.25], [20.0, 20.0]], 1.0, |_| None);
        let mets: Vec<f64> = samples.iter().map(|s| s.met).collect();
        assert_eq!(mets, vec![0.5, 1.5, 2.25, 10.125]);
        assert_eq!(samples.iter().map(|s| s.seconds).sum::<f64>(), 2.75);
    }
}
