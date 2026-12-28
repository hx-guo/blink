//! GBM 搜索的纯泊松零假设：每组一条独立的泊松流（可加死时间、2 µs 时戳量化），
//! 用 GBM 的搜索配置跑，给出 `fa` 与真实虚警率的换算。
//!
//! 用法：`gbm_poisson_null <每组计数率，逗号分隔> <每组探头数，逗号分隔> <死时间 us> <小时数> <seed> [发射阈]`
//! 例：只有 BGO 是 `2500,2500 1,1 2.6 100 1`；NaI + BGO 是 `15600,2500,2500 12,1,1 2.6 100 1`。
//! 输出 CSV `hour,start,count,mean,duration_us,fa`。只含组间符合，不含同时性等后置判据。

use blink_algorithms::snapshot_stepping::{SearchConfig, search_new};
use blink_core::types::MissionElapsedTime;
use blink_fermi_gbm::types::{Detector, Event, FermiGbm};
use uom::si::f64::Time;
use uom::si::time::{microsecond, millisecond, second};

/// splitmix64：种子扩散；xoshiro256** 的标准播种方式。
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// xoshiro256**：工作区里没有 rand，这里自带一个，足够做泊松过程。
struct Rng([u64; 4]);

impl Rng {
    fn new(seed: u64) -> Self {
        let mut sm = seed;
        Rng([
            splitmix64(&mut sm),
            splitmix64(&mut sm),
            splitmix64(&mut sm),
            splitmix64(&mut sm),
        ])
    }

    fn next_u64(&mut self) -> u64 {
        let s = &mut self.0;
        let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// (0, 1] 上的均匀数，取 53 位；排除 0 以免 ln(0)。
    fn uniform_open0(&mut self) -> f64 {
        ((self.next_u64() >> 11) + 1) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

const CHUNK_SECONDS: f64 = 3600.0;
/// TTE 时戳的量化步
const TICK: f64 = 2e-6;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 5 {
        eprintln!("usage: gbm_poisson_null <rates> <detectors> <dead_us> <hours> <seed> [fa_max]");
        std::process::exit(2);
    }
    let list = |s: &str| -> Vec<f64> { s.split(',').map(|x| x.parse().expect("number")).collect() };
    let (rates, detectors) = (list(&args[0]), list(&args[1]));
    assert_eq!(rates.len(), detectors.len(), "one detector count per group");
    let dead = args[2].parse::<f64>().expect("dead_us") * 1e-6;
    let hours: u64 = args[3].parse().expect("hours");
    let seed: u64 = args[4].parse().expect("seed");
    let fa_max: f64 = args.get(5).map_or(20.0, |s| s.parse().expect("fa_max"));

    println!("hour,start,count,mean,duration_us,fa");
    for hour in 0..hours {
        let mut rng = Rng::new(seed.wrapping_mul(1_000_003).wrapping_add(hour));
        let mut events: Vec<Event> = Vec::new();
        for (group, (rate, n)) in rates.iter().zip(&detectors).enumerate() {
            // 逐探头生成：死时间是每个探头自己的。给的是记录率，折回入射率。
            let recorded = rate / n;
            let incident = recorded / (1.0 - recorded * dead);
            for _ in 0..*n as usize {
                let mut t = -rng.uniform_open0().ln() / incident;
                while t < CHUNK_SECONDS {
                    events.push(Event {
                        time: MissionElapsedTime::<FermiGbm>::new((t / TICK).floor() * TICK),
                        channel: 40,
                        detector: Detector::Bgo0,
                        unit: 0,
                        group: group as u8,
                    });
                    t += dead - rng.uniform_open0().ln() / incident;
                }
            }
        }
        events.sort();
        let start = MissionElapsedTime::<FermiGbm>::new(0.0);
        let stop = MissionElapsedTime::<FermiGbm>::new(CHUNK_SECONDS);
        // 与 `types/chunk/search.rs` 相同的配置
        let candidates = search_new(
            &events,
            rates.len(),
            start,
            stop,
            &[[start, stop]],
            SearchConfig {
                min_duration: Time::new::<microsecond>(0.0),
                max_duration: Time::new::<millisecond>(1.0),
                neighbor: Time::new::<second>(1.0),
                hollow: Time::new::<millisecond>(10.0),
                false_positive_per_year: fa_max,
                min_number: 8,
                coincidence: 2,
            },
        );
        for c in &candidates {
            println!(
                "{},{:.6},{},{:.4},{:.1},{:e}",
                hour,
                (c.start - start).get::<second>(),
                c.count,
                c.mean,
                c.bin_size_best.get::<microsecond>(),
                c.false_positive_per_year()
            );
        }
    }
}
