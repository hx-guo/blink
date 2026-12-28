/*
G03_evt_2203110707_2203110721_v03_02.fits
No.    Name      Ver    Type      Cards   Dimensions   Format
  0  PRIMARY       1 PrimaryHDU       4   ()
  1  EBOUNDS       1 BinTableHDU     ..   97R x 3C    [I, D, D]        Channel, E_MIN, E_MAX (keV)
  2  GTI           1 BinTableHDU     ..   1R x 2C     [D, D]           START, STOP (s)
  3  EVENTS0       1 BinTableHDU     ..   NR x 4C     [D, I, B, B]     TIME, PI, DEAD_TIME, EVT_TYPE
  4  EVENTS1  ... 5 EVENTS2 ... 6 EVENTS3
*/

use blink_core::types::MissionElapsedTime;

use crate::types::{Event, Satellite};

/// 一次过境的事例文件。
pub struct PassFile {
    /// GTI，一行：这次过境的起止（s）
    pub start: f64,
    pub stop: f64,
    /// 各道的下限能量（keV），下标 = `PI - 1`
    ebounds_emin: Vec<f32>,
    detectors: [DetectorHdu; 4],
}

/// 时钟修正（s），见 [`Satellite::CLOCK_TICKS`]。2⁻²² 的整数倍，加在 f64 时刻上没有舍入。
pub fn clock_shift<S: Satellite>() -> f64 {
    S::CLOCK_TICKS as f64 / 4_194_304.0
}

/// `[start, stop]` 在相邻事例相隔超过 [`READOUT_GAP_S`] 的地方断开；`times` 已排序。
/// 首尾到窗边的空白同样断掉。
fn split_at_gaps(times: &[f64], start: f64, stop: f64) -> Vec<[f64; 2]> {
    let mut segments = Vec::new();
    let mut from = start;
    let mut last = start;
    for &t in times.iter().filter(|t| **t >= start && **t <= stop) {
        if t - last > READOUT_GAP_S {
            if last > from {
                segments.push([from, last]);
            }
            from = t;
        }
        last = t;
    }
    let end = if stop - last > READOUT_GAP_S {
        last
    } else {
        stop
    };
    if end > from {
        segments.push([from, end]);
    }
    segments
}

struct DetectorHdu {
    time: Vec<f64>,
    pi: Vec<i16>,
    evt_type: Vec<u8>,
}

/// 连续这么久四路都没有一个事例，就认为没有在记录数据（s）。
///
/// v4 的半小时文件只有一行 GTI，中间关机的几分钟也算在内（11B 抽查五个文件里三个含 36–766 s 的
/// 空白）。最低的安静计数率约 100 c/s，1 s 空白的泊松概率 e⁻¹⁰⁰，不可能是涨落。
const READOUT_GAP_S: f64 = 1.0;

impl PassFile {
    pub fn from_fits_file<S: Satellite>(
        path: &str,
    ) -> Result<Self, fitsio_pure::compat::errors::Error> {
        let fptr = fitsio_pure::compat::fitsfile::FitsFile::open(path)?;

        let ebounds = fptr.hdu("EBOUNDS")?;
        let emin = ebounds.read_col::<f64>(&fptr, "E_MIN")?;
        let ebounds_emin: Vec<f32> = emin.into_iter().map(|e| e as f32).collect();

        let shift = clock_shift::<S>();
        let (start, stop) = Self::gti_of(&fptr)?;
        let (start, stop) = (start + shift, stop + shift);

        let mut detectors = Vec::with_capacity(4);
        for id in 0..4 {
            let events = fptr.hdu(format!("EVENTS{id}").as_str())?;
            detectors.push(DetectorHdu {
                time: events
                    .read_col::<f64>(&fptr, "TIME")?
                    .into_iter()
                    .map(|t| t + shift)
                    .collect(),
                pi: events.read_col::<i16>(&fptr, "PI")?,
                evt_type: events.read_col::<u8>(&fptr, "EVT_TYPE")?,
            });
        }
        let detectors: [DetectorHdu; 4] = detectors.try_into().ok().expect("four detector HDUs");

        Ok(Self {
            start,
            stop,
            ebounds_emin,
            detectors,
        })
    }

    /// 只读 GTI，用来判断这次过境是否落在要搜的那个小时里，不必把事例读进来。
    pub fn gti_of_file<S: Satellite>(
        path: &str,
    ) -> Result<(f64, f64), fitsio_pure::compat::errors::Error> {
        let fptr = fitsio_pure::compat::fitsfile::FitsFile::open(path)?;
        let (start, stop) = Self::gti_of(&fptr)?;
        Ok((start + clock_shift::<S>(), stop + clock_shift::<S>()))
    }

    /// GTI 去掉读出空白（[`READOUT_GAP_S`]）后剩下的段。
    pub fn live_segments(&self) -> Vec<[f64; 2]> {
        let mut times: Vec<f64> = self
            .detectors
            .iter()
            .flat_map(|d| d.time.iter().copied())
            .collect();
        times.sort_by(f64::total_cmp);
        split_at_gaps(&times, self.start, self.stop)
    }

    fn gti_of(
        fptr: &fitsio_pure::compat::fitsfile::FitsFile,
    ) -> Result<(f64, f64), fitsio_pure::compat::errors::Error> {
        let gti = fptr.hdu("GTI")?;
        let start = gti.read_col::<f64>(fptr, "START")?;
        let stop = gti.read_col::<f64>(fptr, "STOP")?;
        // 实测每个文件恰好一行；多行就取包络，缺行当作空
        let s = start.iter().copied().fold(f64::INFINITY, f64::min);
        let e = stop.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if s.is_finite() && e.is_finite() {
            Ok((s, e))
        } else {
            Ok((0.0, 0.0))
        }
    }

    pub fn len(&self) -> usize {
        self.detectors.iter().map(|d| d.time.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 各探测器各自的时间回跳数之和（搜索假定输入有序，回跳要在体检里挡）。
    pub fn time_reversals(&self) -> usize {
        self.detectors
            .iter()
            .map(|d| d.time.windows(2).filter(|w| w[1] < w[0]).count())
            .sum()
    }

    /// 四个探测器的事例，未排序。
    pub fn events<S: Satellite>(&self) -> impl Iterator<Item = Event<S>> + '_ {
        let n_channels = self.ebounds_emin.len() as i16;
        self.detectors
            .iter()
            .enumerate()
            .flat_map(move |(id, det)| {
                det.time
                    .iter()
                    .zip(det.pi.iter())
                    .zip(det.evt_type.iter())
                    .map(move |((time, pi), evt_type)| {
                        let index = (*pi as isize) - 1;
                        let energy_kev = if index >= 0 && (index as usize) < self.ebounds_emin.len()
                        {
                            self.ebounds_emin[index as usize]
                        } else {
                            0.0
                        };
                        Event {
                            time: MissionElapsedTime::new(*time),
                            channel: *pi,
                            detector: id as u8,
                            evt_type: *evt_type,
                            energy_kev,
                            // 最高道是溢出道（EVT_TYPE=2 的事例全落在这里）；道号越界也按溢出处理
                            overflow: *pi >= n_channels || *pi < 1,
                        }
                    })
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Sat03B, Sat11B};

    #[test]
    fn a_switched_off_stretch_is_not_live_time() {
        // 0–100 s 每 10 ms 一个事例，中间 40–60 s 关机
        let times: Vec<f64> = (0..10_000)
            .map(|i| i as f64 * 0.01)
            .filter(|t| !(40.0..60.0).contains(t))
            .collect();
        let segments = split_at_gaps(&times, 0.0, 100.0);
        assert_eq!(segments.len(), 2);
        assert!((segments[0][1] - 39.99).abs() < 1e-9 && (segments[1][0] - 60.0).abs() < 1e-9);
        assert_eq!(segments[1][1], 100.0);
    }

    #[test]
    fn an_uninterrupted_pass_keeps_its_interval() {
        let times: Vec<f64> = (0..1000).map(|i| 5.0 + i as f64 * 0.01).collect();
        assert_eq!(split_at_gaps(&times, 4.5, 15.2), vec![[4.5, 15.2]]);
        assert!(split_at_gaps(&[], 0.0, 100.0).is_empty());
    }

    #[test]
    fn the_clock_shift_keeps_equal_stamps_equal() {
        let t = (1.3e8_f64 * 4_194_304.0).round() / 4_194_304.0;
        let ticks = |x: f64| (x * 4_194_304.0).round() as i64;
        assert_eq!(
            ticks(t + clock_shift::<Sat03B>()) - ticks(t),
            Sat03B::CLOCK_TICKS
        );
        assert_eq!((t + clock_shift::<Sat03B>()) * 4_194_304.0 % 1.0, 0.0);
        assert_eq!(clock_shift::<Sat11B>(), 0.0);
    }
}
