/*
gb_posatt_220615_00_v00.fits
No.    Name             Type          Dimensions
  0  PrimaryHDU     PrimaryHDU        ()
  1  Orbit_Attitude BinTableHDU       3700R x 22C
     TIME, Q1..Q4, wx/wy/wz, Orb_Type,
     X/Y/Z_J2000, VX/VY/VZ_J2000, X/Y/Z_WGS84, VX/VY/VZ_WGS84, TIME_Quality
*/

//! 位姿表：位置与姿态在同一张表里，1 Hz 采样，一小时 3700 点（越过整点约
//! 100 s，与事例文件同样有重叠）。位置只给地固系直角坐标（米），要自己折成
//! 经纬高，见 [`crate::io::geodetic`]。

use blink_core::types::{Attitude, MissionElapsedTime, Position, TemporalState, Trajectory};
use uom::si::f64::Length;
use uom::si::length::meter;

use crate::io::geodetic::wgs84_to_geodetic;
use crate::types::instrument::{Gecam, Satellite};

/// 地球半长轴（米），与 [`crate::io::geodetic`] 同一个值。
const EARTH_SEMI_MAJOR_M: f64 = 6_378_137.0;

/// 好行的地心距范围：高度 100–900 km。
///
/// **下沿按"低于多少高度不可能在轨"取，不按标称轨道高度取。** 先前在分析脚本里
/// 按标称的 500 km 给了个 ±，下沿取 300 km，结果**把 2025-02 整月真数据判成了
/// 坏行**——GECAM-C 的轨道一路衰减，归档最后一天只剩 266 km。
///
/// **`|r| > 0` 这类判据挡不住。** GECAM-B 实测一天 75,971 行里 1,565 行坏，
/// **精确为零的一行都没有**；其中 36 行的 `|r|` 落在 1362 / 3150 / 5434 /
/// 9060 km，**全部通过了 `|r| > 1e6`**，把 `|磁纬|` 撑到 87.13° 而 B 星倾角
/// 只有 29°。GECAM-C 实测 915 万行里 4.35 万行坏（0.476%），全在 `r < 1000 km`。
const MIN_RADIUS_M: f64 = EARTH_SEMI_MAJOR_M + 100_000.0;
const MAX_RADIUS_M: f64 = EARTH_SEMI_MAJOR_M + 900_000.0;

/// 距最近一个好行超过这么久就不给位置。
///
/// **只滤坏行是不够的，必须同时有这道闸。** 坏行剔掉之后好行之间会留缝，而
/// [`Trajectory::interpolate`] 的外推闸看的是**相对段长**的 lerp 因子，
/// 而且 `EXTRAPOLATION_LIMIT = 1.0` ⇒ 放行区间是 **[−1.0, 2.0]**，
/// **两端各能外推整整一个段长**。后果有两层：
///
/// * 一段 300 s 的缝，正中间那个时刻因子是 0.5，**完美合格**；
/// * 最后一个采样点之后 300 s，因子是 2.0，**也合格**。
///
/// **缺口越大，那道闸越松——方向正好反了。** 于是返回一个看着正常的错位置
/// （LEO 每秒走 7.6 km，300 s 就是 2280 km）。**没有这道绝对距离的闸，
/// "整段无位置"会被修成"位置错得更隐蔽"。**
///
/// POSATT 正常采样间隔是 1 s（一小时 3700 点），取 10 s 留足余量。
const MAX_SAMPLE_GAP_SECONDS: f64 = 10.0;

pub struct PosAttFile {
    time: Vec<f64>,
    q1: Vec<f32>,
    q2: Vec<f32>,
    q3: Vec<f32>,
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    /// 因地心距落在物理高度带之外而剔掉的行数，进逐小时账本。
    dropped_rows: usize,
}

impl PosAttFile {
    pub fn from_fits_file(path: &str) -> Result<Self, fitsio_pure::compat::errors::Error> {
        let fptr = fitsio_pure::compat::fitsfile::FitsFile::open(path)?;
        let hdu = fptr.hdu("Orbit_Attitude")?;

        let time = hdu.read_col::<f64>(&fptr, "TIME")?;
        // 表里有 Q1..Q4，`Attitude` 只收三个分量；标量分量放在 Q1 还是 Q4
        // 尚未核实，见本 crate 的 OPEN-QUESTIONS。姿态目前只作元数据随候选
        // 记录，不参与任何判据，所以先按表里的顺序原样取前三个。
        let q1 = hdu.read_col::<f32>(&fptr, "Q1")?;
        let q2 = hdu.read_col::<f32>(&fptr, "Q2")?;
        let q3 = hdu.read_col::<f32>(&fptr, "Q3")?;
        let x = hdu.read_col::<f64>(&fptr, "X_WGS84")?;
        let y = hdu.read_col::<f64>(&fptr, "Y_WGS84")?;
        let z = hdu.read_col::<f64>(&fptr, "Z_WGS84")?;

        Ok(Self::from_columns(time, q1, q2, q3, x, y, z))
    }

    /// 剔掉地心距不在物理高度带内的行。
    ///
    /// **不这样做的代价实测过**：GECAM-C 2022-08-03 .. 08-11 的 POSATT
    /// `X/Y/Z_WGS84` 整列全零（99 个小时、69.5 小时活时间），而在零点上
    /// **插值是成功的** ⇒ 那些小时的候选全部带着
    /// `(经度 0, 纬度 180, 高度 −6,378,137 m)` 发出去，**不报错**。
    /// 滤掉之后它们会走 `dropped_no_ephemeris` 那条响亮的路。
    fn from_columns(
        time: Vec<f64>,
        q1: Vec<f32>,
        q2: Vec<f32>,
        q3: Vec<f32>,
        x: Vec<f64>,
        y: Vec<f64>,
        z: Vec<f64>,
    ) -> Self {
        let rows = time.len();
        let keep: Vec<bool> = (0..rows)
            .map(|i| {
                let radius = (x[i] * x[i] + y[i] * y[i] + z[i] * z[i]).sqrt();
                radius.is_finite() && (MIN_RADIUS_M..=MAX_RADIUS_M).contains(&radius)
            })
            .collect();
        let take = |values: Vec<f64>| -> Vec<f64> {
            values
                .into_iter()
                .zip(keep.iter())
                .filter_map(|(v, ok)| ok.then_some(v))
                .collect()
        };
        let take32 = |values: Vec<f32>| -> Vec<f32> {
            values
                .into_iter()
                .zip(keep.iter())
                .filter_map(|(v, ok)| ok.then_some(v))
                .collect()
        };
        let dropped_rows = keep.iter().filter(|ok| !**ok).count();
        Self {
            time: take(time),
            q1: take32(q1),
            q2: take32(q2),
            q3: take32(q3),
            x: take(x),
            y: take(y),
            z: take(z),
            dropped_rows,
        }
    }

    /// 因地心距不在物理高度带内而剔掉的行数。
    pub fn dropped_rows(&self) -> usize {
        self.dropped_rows
    }

    /// `met` 距最近一个好行有多远（秒）。没有好行时返回 `None`。
    ///
    /// 搜索拿它当**缺口闸**：`Trajectory::interpolate` 的外推闸看的是相对段长的
    /// lerp 因子，**一段几百秒的缝正中间照样合格**，所以必须另外查绝对距离。
    pub fn gap_to_nearest_sample(&self, met: f64) -> Option<f64> {
        if self.time.is_empty() {
            return None;
        }
        let index = self.time.partition_point(|t| *t < met);
        let before = index.checked_sub(1).map(|i| met - self.time[i]);
        let after = self.time.get(index).map(|t| t - met);
        match (before, after) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// `met` 处有没有可信的位置：既要有好行，又要离得够近。
    pub fn has_usable_position(&self, met: f64) -> bool {
        self.gap_to_nearest_sample(met)
            .is_some_and(|gap| gap <= MAX_SAMPLE_GAP_SECONDS)
    }

    pub fn len(&self) -> usize {
        self.time.len()
    }

    pub fn is_empty(&self) -> bool {
        self.time.is_empty()
    }
}

impl<S: Satellite> From<&PosAttFile> for Trajectory<MissionElapsedTime<Gecam<S>>, Position> {
    fn from(file: &PosAttFile) -> Self {
        let points = file
            .time
            .iter()
            .zip(file.x.iter())
            .zip(file.y.iter())
            .zip(file.z.iter())
            .map(|(((time, x), y), z)| {
                let geodetic = wgs84_to_geodetic(*x, *y, *z);
                TemporalState {
                    timestamp: MissionElapsedTime::new(*time),
                    state: Position {
                        longitude: geodetic.longitude_deg,
                        latitude: geodetic.latitude_deg,
                        altitude: Length::new::<meter>(geodetic.altitude_m),
                    },
                }
            })
            .collect();

        Trajectory { points }
    }
}

impl<S: Satellite> From<&PosAttFile> for Trajectory<MissionElapsedTime<Gecam<S>>, Attitude> {
    fn from(file: &PosAttFile) -> Self {
        let points = file
            .time
            .iter()
            .zip(file.q1.iter())
            .zip(file.q2.iter())
            .zip(file.q3.iter())
            .map(|(((time, q1), q2), q3)| TemporalState {
                timestamp: MissionElapsedTime::new(*time),
                state: Attitude {
                    q1: *q1 as f64,
                    q2: *q2 as f64,
                    q3: *q3 as f64,
                },
            })
            .collect();

        Trajectory { points }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::instrument::SatB;
    use uom::si::length::kilometer;

    /// 赤道面上正东 90°、|r| = 6.97e6 m 的一个采样点，与 GECAM-B 实测半径同量级。
    fn one_point() -> PosAttFile {
        PosAttFile::from_columns(
            vec![100.0],
            vec![0.0],
            vec![0.0],
            vec![0.0],
            vec![0.0],
            vec![6.97e6],
            vec![0.0],
        )
    }

    #[test]
    fn cartesian_metres_become_degrees_and_a_height_above_the_ellipsoid() {
        let trajectory: Trajectory<MissionElapsedTime<Gecam<SatB>>, Position> =
            (&one_point()).into();
        let position = &trajectory.points[0].state;
        assert!((position.longitude - 90.0).abs() < 1e-9);
        assert!(position.latitude.abs() < 1e-9);
        // 6.97e6 m 减去长半轴 6378137 m ≈ 592 km，不是 6970 km 的地心距
        let altitude_km = position.altitude.get::<kilometer>();
        assert!((altitude_km - 591.863).abs() < 0.01, "got {altitude_km} km");
    }

    /// 造一串等间隔的好行，半径 6.97e6 m（与 GECAM-B 实测同量级）。
    fn samples(times: &[f64]) -> PosAttFile {
        let n = times.len();
        PosAttFile::from_columns(
            times.to_vec(),
            vec![0.0; n],
            vec![0.0; n],
            vec![0.0; n],
            vec![0.0; n],
            vec![6.97e6; n],
            vec![0.0; n],
        )
    }

    /// 整列全零的 POSATT：GECAM-C 2022-08-03 .. 08-11 实测就是这个形态。
    /// **零点上插值是成功的**，所以不滤掉就会发出 (0, 180, −6378137) 这个
    /// 看着正常的位置。
    #[test]
    fn an_all_zero_posatt_keeps_no_rows_at_all() {
        let n = 8;
        let file = PosAttFile::from_columns(
            (0..n).map(|i| i as f64).collect(),
            vec![0.0; n],
            vec![0.0; n],
            vec![0.0; n],
            vec![0.0; n],
            vec![0.0; n],
            vec![0.0; n],
        );
        assert_eq!(file.len(), 0);
        assert_eq!(file.dropped_rows(), n);
        assert!(!file.has_usable_position(3.0));
    }

    /// `|r| > 0` 或 `|r| > 1e6` 都挡不住的那一批：B 星实测 36 行落在
    /// 1362 / 3150 / 5434 / 9060 km，把 |磁纬| 撑到 87° 而倾角只有 29°。
    #[test]
    fn bad_rows_that_clear_a_naive_nonzero_test_are_still_dropped() {
        let file = PosAttFile::from_columns(
            vec![0.0, 1.0, 2.0, 3.0],
            vec![0.0; 4],
            vec![0.0; 4],
            vec![0.0; 4],
            vec![0.0; 4],
            // 1362 km、9060 km 都远大于 1e6 m，却都不在高度带里
            vec![6.97e6, 1.362e6, 9.06e6, 6.97e6],
            vec![0.0; 4],
        );
        assert_eq!(file.len(), 2);
        assert_eq!(file.dropped_rows(), 2);
    }

    /// 轨道衰减到 266 km 的那一段是**真数据**，下沿按物理极限取才留得住。
    #[test]
    fn a_decayed_orbit_at_two_hundred_sixty_kilometres_is_still_real_data() {
        let file = PosAttFile::from_columns(
            vec![0.0],
            vec![0.0],
            vec![0.0],
            vec![0.0],
            vec![0.0],
            vec![EARTH_SEMI_MAJOR_M + 266_000.0],
            vec![0.0],
        );
        assert_eq!(file.len(), 1, "按标称轨道高度取下沿会把它切掉");
    }

    /// **只滤坏行不够**：剔掉之后留下的缝里，`interpolate` 的相对 lerp 因子
    /// 照样合格，会返回一个看着正常的错位置。缺口闸查的是绝对距离。
    #[test]
    fn a_hole_left_by_dropped_rows_is_refused_even_though_interpolation_would_succeed() {
        let file = samples(&[0.0, 1.0, 2.0, 302.0, 303.0]);
        assert!(file.has_usable_position(1.5), "缝外的正常采样照给");
        assert!(!file.has_usable_position(152.0), "300 s 缝的正中间不给");
        // 而 `Trajectory` 自己是会给的——这正是为什么闸不能只靠它
        let trajectory: Trajectory<MissionElapsedTime<Gecam<SatB>>, Position> = (&file).into();
        assert!(
            trajectory
                .interpolate(MissionElapsedTime::new(152.0))
                .is_some(),
            "相对段长的外推闸拦不住宽缝，所以必须另有绝对距离的闸"
        );
    }

    /// 闸不能太紧：正常的 1 s 采样一个都不该丢。
    #[test]
    fn normal_one_second_sampling_is_never_refused() {
        let file = samples(&[0.0, 1.0, 2.0, 3.0, 4.0]);
        for met in [0.0, 0.5, 2.5, 3.9, 4.0] {
            assert!(file.has_usable_position(met), "met = {met}");
        }
    }

    /// 两端之外：超出最后一个采样点 10 s 以上就不给，免得外推出一个位置。
    #[test]
    fn a_time_far_outside_the_sampled_span_has_no_usable_position() {
        let file = samples(&[100.0, 101.0, 102.0]);
        assert!(file.has_usable_position(103.0));
        assert!(!file.has_usable_position(200.0));
        assert!(!file.has_usable_position(0.0));
    }

    /// **段越长，`Trajectory` 的外推闸越松**（`EXTRAPOLATION_LIMIT = 1.0`
    /// ⇒ 两端各放一个整段长）。这里两点相距 100 s，于是末点之后 100 s
    /// 仍在放行区间里——绝对距离的闸必须自己挡。
    #[test]
    fn the_relative_extrapolation_limit_gets_looser_as_the_segment_grows() {
        let file = samples(&[0.0, 100.0]);
        let trajectory: Trajectory<MissionElapsedTime<Gecam<SatB>>, Position> = (&file).into();
        assert!(
            trajectory
                .interpolate(MissionElapsedTime::new(180.0))
                .is_some(),
            "lerp 因子 1.8 落在 [−1.0, 2.0] 里，外推闸放行"
        );
        assert!(
            !file.has_usable_position(180.0),
            "但离最近采样点 80 s，不给"
        );
    }
}
