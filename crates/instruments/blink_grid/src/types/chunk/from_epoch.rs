use blink_core::{error::Error, types::MissionElapsedTime};
use chrono::{TimeDelta, prelude::*};
use std::marker::PhantomData;

use super::Chunk;
use super::search::{cut, pulser_seconds};
use crate::io::file::pass_files;
use crate::io::{PassFile, PosAttFile};
use crate::types::instrument::{Grid, Satellite};

/// 本小时要看的两个日期：当天，加上（0 时）前一天——过境文件归到起始那天，
/// 跨午夜的那一次会落在前一天。
fn days_of(epoch: &DateTime<Utc>) -> Vec<NaiveDate> {
    let mut days = vec![epoch.date_naive()];
    if epoch.hour() == 0 {
        days.push(epoch.date_naive() - TimeDelta::days(1));
    }
    days
}

pub(super) fn from_epoch<S: Satellite>(epoch: &DateTime<Utc>) -> Result<Chunk<S>, Error> {
    let span = [
        MissionElapsedTime::<Grid<S>>::from(*epoch),
        MissionElapsedTime::<Grid<S>>::from(*epoch + TimeDelta::hours(1)),
    ];
    let (start, stop) = (span[0].met(), span[1].met());

    let evt_files: Vec<_> = days_of(epoch)
        .into_iter()
        .flat_map(|day| pass_files::<S>("evt", day))
        .collect();
    if evt_files.is_empty() {
        return Err(Error::FileNotFound(format!(
            "{}: no event product for {}",
            S::DIR,
            epoch.date_naive()
        )));
    }

    // 先只读 GTI 挑出与本小时有交集的过境，再把它们的事例读进来
    let mut passes = Vec::new();
    let mut gti = Vec::new();
    let mut read_windows = Vec::new();
    let mut pulser_removed_s = 0.0;
    for path in &evt_files {
        let p = path.to_str().unwrap();
        let (s, e) = PassFile::gti_of_file::<S>(p)?;
        if e <= start || s >= stop {
            continue;
        }
        let pass = PassFile::from_fits_file::<S>(p)?;
        let pulser = pulser_seconds::<S>(&pass);
        pulser_removed_s += pulser
            .iter()
            .map(|[a, b]| (b.min(stop) - a.max(start)).max(0.0))
            .sum::<f64>();
        let within_hour = |segments: Vec<[f64; 2]>| {
            cut(segments, &pulser)
                .into_iter()
                .map(|[a, b]| [a.max(start), b.min(stop)])
                .filter(|[a, b]| b > a)
                .collect::<Vec<_>>()
        };
        gti.extend(within_hour(pass.live_segments()));
        read_windows.extend(within_hour(vec![[s, e]]));
        passes.push(pass);
    }
    if passes.is_empty() {
        return Err(Error::FileNotFound(format!(
            "{}: no pass overlaps {}",
            S::DIR,
            epoch.format("%Y-%m-%dT%H")
        )));
    }
    gti.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap());

    // 位姿：整天的文件都读（一天 1–21 个小文件），省得逐过境配对。读不出来的
    // 跳过并计数：位姿是辅助数据，归档里有 0 字节的 posatt 文件（GRID-03B
    // 2023-11-20 一个），不能让它把整天的事例都拖成 corrupt_data。
    let mut posatt = Vec::new();
    let mut posatt_unreadable = 0usize;
    let mut posatt_positions_ignored = 0usize;
    for day in days_of(epoch) {
        let blacklisted = crate::io::orbit_fit::posatt_blacklisted(S::DIR, day);
        for path in pass_files::<S>("posatt", day) {
            match PosAttFile::from_fits_file(path.to_str().unwrap()) {
                Ok(mut file) => {
                    if blacklisted {
                        file.drop_positions();
                        posatt_positions_ignored += 1;
                    }
                    posatt.push(file)
                }
                Err(_) => posatt_unreadable += 1,
            }
        }
    }

    // 拟合轨道表：只在位姿没有位置解时用到（`search` 里逐候选决定）
    let mut orbit_fit = Vec::new();
    for day in days_of(epoch) {
        if let Some(Ok(file)) = crate::io::orbit_fit::load_day(S::DIR, day) {
            orbit_fit.push(file);
        }
    }

    Ok(Chunk {
        span,
        passes,
        posatt,
        orbit_fit,
        gti,
        read_windows,
        pulser_removed_s,
        dropped_no_ephemeris: Default::default(),
        positions_from_orbit_fit: Default::default(),
        events_outside_gti: Default::default(),
        dropped_dead_gap: Default::default(),
        dropped_high_rate: Default::default(),
        dropped_simultaneous: Default::default(),
        without_attitude: Default::default(),
        dropped_single_detector: Default::default(),
        dropped_pulser: Default::default(),
        dropped_residual: Default::default(),
        posatt_unreadable,
        posatt_positions_ignored,
        _satellite: PhantomData,
    })
}

pub(super) fn last_modified<S: Satellite>(epoch: &DateTime<Utc>) -> Result<DateTime<Utc>, Error> {
    let mut latest: Option<DateTime<Utc>> = None;
    for product in ["evt", "posatt"] {
        for day in days_of(epoch) {
            for path in pass_files::<S>(product, day) {
                let modified: DateTime<Utc> = std::fs::metadata(&path)?.modified()?.into();
                latest = Some(latest.map_or(modified, |l| l.max(modified)));
            }
        }
    }
    latest.ok_or_else(|| {
        Error::FileNotFound(format!("{}: no files for {}", S::DIR, epoch.date_naive()))
    })
}
