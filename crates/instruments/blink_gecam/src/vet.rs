//! 候选复核的仪器侧（`blink vet`）。事例流来自 `Chunk::search_events`，CPD 的事例走
//! `VetSource::particles`（独立的一路数据，不是 GRD 事例上的标志）。
//!
//! 逐候选判据是选择链的 S0–S4（OPEN-QUESTIONS 第 42 条），全部用来剔除。数据不足判不了
//! 的不剔（`flagged` 为空）。S5（±10 s 内至多 1 个邻居）要看整张候选表，不在这里，应由
//! `blink catalog` 算。

use crate::types::Event;
use crate::types::instrument::{Gecam, Satellite};
use blink_algorithms::selection::{SelectionConfig, TrainThreshold};
use blink_algorithms::vet::{Candidate, Check, ParticleHit, VetSource, VetStream};
use blink_algorithms::{binomial, poisson};
use blink_core::traits::{Event as _, Instrument};

/// S0：最佳窗长的下限。更窄的格里绝大多数是同一次穿越的同戳事例。
const MIN_BIN_S: f64 = 1e-5;
/// S1：簇零假设下名义误报率（每年）的上限，A 档。
const MAX_CLUSTER_FA: f64 = 1e-5;
/// S2：已发表 TGF 最佳格 CPD/GRD 计数比的 p99，8 路 CPD、25 路 GRD 时的值。
const TGF_CPD_RATIO: f64 = 0.10;
/// S3b：已发表 TGF 里最亮一路占比的最大值，25 路 GRD 时的值。
const TGF_MAX_SHARE: f64 = 0.136;
/// 上面两个比值定标时的路数。
const REFERENCE_GRD: f64 = 25.0;
const REFERENCE_CPD: f64 = 8.0;
/// S2、S3b 的显著性：比真 TGF 的响应多出这么多才算判中。
const RESPONSE_P: f64 = 1e-3;
/// S3：≥ 200 keV 占比比本底低的单边概率。
const SOFT_P: f64 = 0.05;
/// S4：CPD 本底率上限，每路每秒。
const MAX_CPD_RATE: f64 = 300.0;
/// CPD 本底取候选窗两侧各这么多秒。
const CPD_BASELINE_S: f64 = 1.0;

fn check(value: Option<f64>, flagged: impl Fn(f64) -> bool) -> Check {
    Check {
        value,
        flagged: value.map(flagged),
    }
}

/// S2：最佳格 CPD 计数不低于观测值的概率，期望按真 TGF 的响应上界。
fn cpd_excess_p(cpd: f64, n: f64, cpd_live: f64, grd_live: f64) -> f64 {
    let ratio = TGF_CPD_RATIO * (cpd_live / REFERENCE_CPD) * (REFERENCE_GRD / grd_live);
    poisson::sf(ratio * n, cpd as u32)
}

/// S3：真实硬度与本底相同时，≥ 200 keV 的计数不多于观测值的概率。
fn soft_p(hard: f64, n: f64, background_share: f64) -> f64 {
    let (n, hard) = (n as u32, hard as u32);
    // P(X ≤ hard) = P(n − X ≥ n − hard)，n − X 是 < 200 keV 的计数
    binomial::sf_at_least(n, n - hard, 1.0 - background_share)
}

/// S3b：最亮一路的计数不少于观测值的概率，单路占比按真 TGF 的最大值。
fn detector_share_p(counts: &[u32], grd_live: f64) -> f64 {
    let share = (TGF_MAX_SHARE * REFERENCE_GRD / grd_live).min(1.0);
    let brightest = counts.iter().copied().max().unwrap_or(0);
    binomial::sf_at_least(counts.iter().sum(), brightest, share)
}

impl<S: Satellite> VetSource for Gecam<S> {
    type Event = Event<S>;
    /// 组的取法见 `Satellite::GRB_GROUPS`：A/B 是读出板，C 星是同侧两路一对。GRB 会同时
    /// 照亮几组，单组的读出或时间标签错只在一组。
    const N_GROUPS: usize = S::GRB_GROUPS.len();
    fn group(event: &Event<S>) -> usize {
        S::grb_group(event.detector_id).expect("every detector has a GRB group")
    }
    fn unit(event: &Event<S>) -> u8 {
        event.detector_id
    }
    fn lc_channel(event: &Event<S>) -> u16 {
        // 准入之后道址 ≥ 能阈道
        event.channel as u16
    }
    fn particles(chunk: &<Self as Instrument>::Chunk) -> Vec<ParticleHit> {
        chunk
            .cpd_events()
            .map(|(met, unit, channel)| ParticleHit {
                met,
                unit,
                channel: channel.max(0) as u16,
            })
            .collect()
    }
    fn checks(stream: &VetStream<Event<S>>, c: &Candidate) -> Vec<(&'static str, Check)> {
        let get = |name: &str| c.features.get(name).copied();
        let n = get("n_core");
        let grd_live = get("n_grd_live");
        let cpd_live = get("n_cpd_live").filter(|live| *live > 0.0);

        let cpd_excess = (|| Some(cpd_excess_p(get("cpd_core")?, n?, cpd_live?, grd_live?)))();
        let soft = (|| {
            let background = get("bg_n").filter(|n| *n > 0.0)?;
            Some(soft_p(get("hard_core")?, n?, get("bg_hard")? / background))
        })();
        // 单路占比按整个候选窗算，与搜索报的 `detectors.n` 同口径
        let mut counts = [0u32; 256];
        let from = stream.events.partition_point(|e| e.time().met() < c.start);
        for event in stream.events[from..]
            .iter()
            .take_while(|e| e.time().met() <= c.stop)
        {
            counts[event.detector_id as usize] += 1;
        }
        let share = grd_live.map(|live| detector_share_p(&counts, live));
        let cpd_rate = cpd_live.map(|live| {
            let near = stream.particles.iter().filter(|p| {
                let before = p.met >= c.start - CPD_BASELINE_S && p.met < c.start;
                let after = p.met > c.stop && p.met <= c.stop + CPD_BASELINE_S;
                before || after
            });
            near.count() as f64 / (2.0 * CPD_BASELINE_S) / live
        });
        let mut checks = vec![
            ("short_bin", check(get("bin_s"), |s| s < MIN_BIN_S)),
            (
                "cluster_fa",
                check(get("fa_m150"), |fa| fa > MAX_CLUSTER_FA),
            ),
            ("cpd_excess", check(cpd_excess, |p| p < RESPONSE_P)),
            ("softer_than_background", check(soft, |p| p < SOFT_P)),
            ("one_detector", check(share, |p| p < RESPONSE_P)),
            (
                "cpd_background",
                check(cpd_rate, |rate| rate > MAX_CPD_RATE),
            ),
        ];
        if let Some(limit) = S::MAX_ABS_LATITUDE {
            let latitude = c.position.as_ref().map(|p| p.latitude.abs());
            checks.push(("high_latitude", check(latitude, |lat| lat > limit)));
        }
        checks
    }
    /// 选择链逐条剔除，次序就是链的次序。
    ///
    /// 不摘列车：`fa` 过阈的候选里绝大多数是同戳假候选（B 星一天二十万个），它们的邻居数
    /// 说明不了 TGF 所在时段；成串的剔除由 S5 在接近过 S1 的候选上做。
    fn selection() -> SelectionConfig {
        let mut vetoes = vec![
            "short_bin",
            "cluster_fa",
            "cpd_excess",
            "softer_than_background",
            "one_detector",
            "cpd_background",
        ];
        if S::MAX_ABS_LATITUDE.is_some() {
            vetoes.push("high_latitude");
        }
        SelectionConfig {
            train_threshold: TrainThreshold::Fixed(u32::MAX),
            vetoes: vetoes.into_iter().map(String::from).collect(),
            ..SelectionConfig::provisional()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::instrument::{SatB, SatC};

    #[test]
    fn a_tgf_like_response_is_not_flagged_and_a_particle_one_is() {
        // 60 个计数里 3 个 CPD 与真 TGF 相容，20 个不相容
        assert!(cpd_excess_p(3.0, 60.0, 8.0, 25.0) > RESPONSE_P);
        assert!(cpd_excess_p(20.0, 60.0, 8.0, 25.0) < RESPONSE_P);
        // 停了一块板（GRD 20 路）时，同样的光子配更多的 CPD
        assert!(cpd_excess_p(12.0, 60.0, 8.0, 20.0) > cpd_excess_p(12.0, 60.0, 8.0, 25.0));
    }

    #[test]
    fn every_veto_is_a_check_and_missing_data_is_undecided() {
        fn names<S: Satellite>() -> Vec<&'static str> {
            let candidate = Candidate {
                start: 0.0,
                stop: 1e-4,
                peak: 0.0,
                position: None,
                features: Default::default(),
            };
            let checks = Gecam::<S>::checks(&VetStream::new(Vec::new()), &candidate);
            assert!(checks.iter().all(|(_, check)| check.flagged.is_none()));
            checks.into_iter().map(|(name, _)| name).collect()
        }
        assert_eq!(names::<SatB>(), Gecam::<SatB>::selection().vetoes);
        assert_eq!(names::<SatC>(), Gecam::<SatC>::selection().vetoes);
        assert_eq!(names::<SatC>().last(), Some(&"high_latitude"));
    }

    #[test]
    fn softness_is_one_sided() {
        assert!(soft_p(5.0, 40.0, 0.5) < SOFT_P);
        assert!(soft_p(20.0, 40.0, 0.5) > SOFT_P);
        assert!((soft_p(40.0, 40.0, 0.5) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn one_bright_detector_is_flagged() {
        let mut counts = vec![2u32; 25];
        assert!(detector_share_p(&counts, 25.0) > RESPONSE_P);
        counts[3] = 40;
        assert!(detector_share_p(&counts, 25.0) < RESPONSE_P);
    }
}
