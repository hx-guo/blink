use blink_core::traits::Instrument;
use chrono::prelude::*;
use std::{marker::PhantomData, str::FromStr, sync::OnceLock};

/// 天格计划的一颗星。
///
/// 每颗星 4 个 GAGG+SiPM 探测器、同一套文件格式，归档按星分目录
/// （`GRID-03B/fits7/...`），文件名带星的代号（`G03_evt_...`）。
pub trait Satellite:
    Clone + Copy + PartialEq + Eq + PartialOrd + Ord + std::fmt::Debug + Send + Sync + 'static
{
    /// 归档里的目录名，也是输出目录名
    const DIR: &'static str;
    /// 文件名前缀
    const CODE: &'static str;
    /// 四路探测器是否共用一条读出链（共帧读出）。
    ///
    /// 实测判据是跨探头相邻间隔的分布形态：共帧星的跨探头间隔要么恰好 0、要么
    /// ≥ 帧长，中间是空的——GRID-02 落在开区间 (0, τ) 的只有 4.8e-6（四路独立模型
    /// 预期 1.9e-2，低 3900 倍），GRID-04 是 4.3e-4（预期 5.5e-2，低 130 倍）；
    /// GRID-03B 则连续铺满（34.4%，与独立模型符合）。共帧的机制是：任一路击中就开
    /// 一个帧，帧内每路最多贡献 1 个事例，**全帧共用触发那一击的时戳**，帧结束才能
    /// 开下一帧。
    ///
    /// 这个常量只有一个用途：**共帧星上同戳是读出结构的必然产物，不是物理**，所以
    /// 带电粒子的同戳判据（见 `chunk::search`）对它们无意义，要整个跳过。见
    /// `OPEN-QUESTIONS.md` 未决项 17。
    const SHARED_FRAME: bool;
    /// 归档布局，见 [`Layout`]
    const LAYOUT: Layout;
    /// 时钟修正：读入时加到每个 `TIME` 与 GTI 上的 2⁻²² s 栅格数。
    ///
    /// 用整数栅格是为了让"同一时戳"在修正之后仍然是严格相等的 f64。只有 GRID-03B 的 v3
    /// 归档不为零，数值与依据见 `Sat03B` 与 `OPEN-QUESTIONS.md` 未决项 26、28。
    const CLOCK_TICKS: i64;
    /// 独立读出的星上，一次穿越在各路时戳之间的散布（2⁻²² s 栅格数）。
    ///
    /// GRID-03B 的一次穿越落在同一个时戳上（0）。GRID-11B/14B 的四路各自打时戳，穿越散布在
    /// 0–3 个栅格里：安静段跨探头间隔为 0/1/2/3/4 栅格的对数是 141/39.5/1.45/0.13/0.07 对/秒
    /// （14B 2026-12-20，偶然 0.07 对/秒/栅格），第 4 栅格起回到偶然水平。共帧星不用这个数。
    const COINCIDENCE_TICKS: i64;
    /// 事例产品（`fits7`）的第一天。不是发射日：盲搜从有数据的那天起算。
    fn first_day() -> NaiveDate;
}

/// 归档的两种布局。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layout {
    /// v3：`{星}/fits7/YYYY/MM/DD/evt_vXX_YY/`、`{星}/fits8/…/posatt_…/`，根目录 `GRID_ARCHIVE`
    Versioned,
    /// v4：`{星}/pipeline/daily/YYYY/MM/DD/` 里事例、位姿、分箱产品放在一起，版本只在文件名里，
    /// 根目录 `GRID_DAILY_ARCHIVE`
    Daily,
}

macro_rules! satellite {
    ($ty:ident, $dir:literal, $code:literal, $frame:literal, $layout:ident,
     clock $clock:literal, coincidence $coincidence:literal,
     ($y:literal, $m:literal, $d:literal), $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
        pub struct $ty;
        impl Satellite for $ty {
            const DIR: &'static str = $dir;
            const CODE: &'static str = $code;
            const SHARED_FRAME: bool = $frame;
            const LAYOUT: Layout = Layout::$layout;
            const CLOCK_TICKS: i64 = $clock;
            const COINCIDENCE_TICKS: i64 = $coincidence;
            fn first_day() -> NaiveDate {
                NaiveDate::from_ymd_opt($y, $m, $d).unwrap()
            }
        }
    };
}

satellite!(
    Sat02,
    "GRID-02",
    "G02",
    true,
    Versioned,
    clock 0,
    coincidence 0,
    (2020, 11, 14),
    "GRID-02：事例产品 2020-11-14 .. 2021-03-08，75 天"
);
satellite!(
    Sat03B,
    "GRID-03B",
    "G03",
    false,
    Versioned,
    clock 1934,
    coincidence 0,
    (2022, 3, 11),
    "GRID-03B：事例产品 2022-03-11 .. 2024-08-01，789 天。\
     v3 归档的时戳整体早 461.1 µs（1934 栅格），读入时加回：同星 GRID-04 对 03B 粒子簇的\
     延迟在 2022-03 到 2024-07 的每个月都是 460–462 µs，WWLLN 独立给出 +0.40…+0.49 ms"
);
satellite!(
    Sat04,
    "GRID-04",
    "G04",
    true,
    Versioned,
    clock 0,
    coincidence 0,
    (2022, 3, 11),
    "GRID-04：事例产品 2022-03-11 .. 2024-08-22，527 天（2023-03..12 缺）"
);
satellite!(
    Sat07,
    "GRID-07",
    "G07",
    true,
    Versioned,
    clock 0,
    coincidence 0,
    (2024, 1, 1),
    "GRID-07：事例产品 2024-01-01 .. 2024-07-22，195 天。\
     共帧已实测确认：跨探头间隔落在 (0, τ) 只有 1.45e-2 倍于四路独立模型的预期（低 69 倍），\
     同戳簇长分布（长度 2 有 99333 段、3 有 1354 段、4 有 228 段）远超该速率下的偶然值 5.7e-4。\
     与 02/04 不同的是它的帧原点不锚定绝对时钟（时戳对 τ 取模是均匀的，变异系数 0.0027）——\
     帧周期本身在 120/121/122 tick 之间抖，几千帧下来相位就随机游走开了。"
);

satellite!(
    Sat11B,
    "GRID-11B",
    "G11B",
    false,
    Daily,
    clock 0,
    coincidence 3,
    (2024, 11, 15),
    "GRID-11B：v4 归档 2024-11-15 起，每半小时一个文件、近连续观测。四路各自读出、各自打时戳，\
     单路死时间约 4.3 µs（`EVT_DEAD` 3.4 µs），跨探头间隔连续铺满，与 GRID-03B 同类"
);
satellite!(
    Sat14B,
    "GRID-14B",
    "G14B",
    false,
    Daily,
    clock 0,
    coincidence 3,
    (2026, 11, 9),
    "GRID-14B：v4 归档 2026-11-09 起，读出与 GRID-11B 相同"
);

/// 某颗天格星作为一台仪器。
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Grid<S: Satellite>(PhantomData<S>);

impl<S: Satellite> Instrument for Grid<S> {
    type Chunk = crate::types::Chunk<S>;

    /// 事例表 `TIME` 的零点。文件头 `DATE_REF = '2018-01-01T00:00:00.000'`；
    /// 对账：`TIME = 132217726.086` ↔ `DATE_OBS = '2022-03-11T07:08:46.083'`，
    /// 按 UTC 直接数 1530 天 + 25726 s = 132217726 s，完全一致。2017 年以后
    /// 没有新闰秒，`MissionElapsedTime` 的闰秒表在这里恒为零修正。
    fn ref_time() -> &'static DateTime<Utc> {
        static REF_TIME: OnceLock<DateTime<Utc>> = OnceLock::new();
        REF_TIME
            .get_or_init(|| DateTime::<Utc>::from_str("2018-01-01T00:00:00.000000000 UTC").unwrap())
    }

    fn launch_day() -> NaiveDate {
        S::first_day()
    }

    fn name() -> &'static str {
        S::DIR
    }
}

pub type Grid02 = Grid<Sat02>;
pub type Grid03B = Grid<Sat03B>;
pub type Grid04 = Grid<Sat04>;
pub type Grid07 = Grid<Sat07>;
pub type Grid11B = Grid<Sat11B>;
pub type Grid14B = Grid<Sat14B>;
