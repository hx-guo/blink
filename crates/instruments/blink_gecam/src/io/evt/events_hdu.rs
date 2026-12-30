use blink_core::types::MissionElapsedTime;
use std::marker::PhantomData;

use crate::types::{Event, instrument::Satellite};

/// 同一路探头在同一个时间戳上最多能有几条事例：同一光子的高、低增益两条。
const MAX_EVENTS_PER_STAMP: usize = 2;

/// 逐行标出秒以下时间丢失的事例：同一路同一时间戳上有 3 条以上的，整组都是。
///
/// 死时间 4 µs，一路探头同一时刻只容得下一个光子（两条增益记录）。产品里有的事例丢了
/// 秒以下的时间，全部记在整秒上，一个时间戳几百到二十几万条，搜索会把它们当成零宽度的
/// 极亮暴发，耗时按堆积数平方增长。
///
/// 它们不是那一秒里的事例：同一路在该秒与前后各一秒的正常事例都没有缺口，是额外多出
/// 来的、原本属于别的时刻。所以只能丢掉，不能摊回附近的时间。
///
/// 不用 `FLAG` 判：这些事例的 `FLAG` 都是 2（低增益 12），但反过来不成立——B 星
/// 2021–2024 年有许多连续几十秒的段标着 2 / 12，时间戳却完全正常。
///
/// `time` 须按时间排好，同一时间戳的事例相邻。
pub(crate) fn time_is_lost(time: &[f64]) -> Vec<bool> {
    let mut lost = Vec::with_capacity(time.len());
    for stamp in time.chunk_by(|a, b| a == b) {
        lost.resize(lost.len() + stamp.len(), stamp.len() > MAX_EVENTS_PER_STAMP);
    }
    lost
}

/// 一路 GRD 的事例表（`EVENTS01` .. `EVENTS25`）。
pub(super) struct EventsHdu<S: Satellite> {
    id: u8,
    time: Vec<f64>,
    pi: Vec<i16>,
    gain_type: Vec<u8>,
    dead_time: Vec<f32>,
    evt_type: Vec<u8>,
    flag: Vec<u8>,
    /// 读入时丢掉的、秒以下时间丢失的事例的时间戳（整秒），去重升序。
    lost_stamps: Vec<f64>,
    /// 这种事例的条数。
    lost: usize,
    _satellite: PhantomData<S>,
}

impl<S: Satellite> EventsHdu<S> {
    /// `id` 从 1 数起，对应 HDU 名 `EVENTS01`、`EVENTS02` ……
    pub fn from_fptr(
        fptr: &fitsio_pure::compat::fitsfile::FitsFile,
        id: u8,
    ) -> Result<Self, fitsio_pure::compat::errors::Error> {
        let events = fptr.hdu(format!("EVENTS{id:02}").as_str())?;

        let mut table = Self {
            id,
            time: events.read_col::<f64>(fptr, "TIME")?,
            pi: events.read_col::<i16>(fptr, "PI")?,
            gain_type: events.read_col::<u8>(fptr, "GAIN_TYPE")?,
            dead_time: events.read_col::<f32>(fptr, "DEAD_TIME")?,
            evt_type: events.read_col::<u8>(fptr, "EVT_TYPE")?,
            flag: events.read_col::<u8>(fptr, "FLAG")?,
            lost_stamps: Vec::new(),
            lost: 0,
            _satellite: PhantomData,
        };
        table.drop_events_without_time();
        Ok(table)
    }

    /// 丢掉秒以下时间丢失的事例（见 [`time_is_lost`]），记下条数与时间戳。没有这种
    /// 事例的表原样不动。
    fn drop_events_without_time(&mut self) {
        let keep: Vec<bool> = time_is_lost(&self.time)
            .into_iter()
            .map(|lost| !lost)
            .collect();
        self.lost = keep.iter().filter(|&&keep| !keep).count();
        if self.lost == 0 {
            return;
        }
        self.lost_stamps = self
            .time
            .iter()
            .zip(&keep)
            .filter(|(_, keep)| !**keep)
            .map(|(&time, _)| time)
            .collect();
        self.lost_stamps.dedup();
        self.lost_stamps.sort_by(f64::total_cmp);

        fn retain<T>(column: &mut Vec<T>, keep: &[bool]) {
            let mut rows = keep.iter();
            column.retain(|_| *rows.next().expect("columns have equal lengths"));
        }
        retain(&mut self.time, &keep);
        retain(&mut self.pi, &keep);
        retain(&mut self.gain_type, &keep);
        retain(&mut self.dead_time, &keep);
        retain(&mut self.evt_type, &keep);
        retain(&mut self.flag, &keep);
    }

    /// 读入时丢掉的事例数，与它们的时间戳（去重升序）。
    pub(super) fn lost(&self) -> (usize, &[f64]) {
        (self.lost, &self.lost_stamps)
    }

    /// 由 `(TIME, FLAG)` 造一张表，其余列取常数，走与读文件相同的清理。
    #[cfg(test)]
    pub(super) fn from_rows(id: u8, rows: &[(f64, u8)]) -> Self {
        let mut table = Self {
            id,
            time: rows.iter().map(|row| row.0).collect(),
            pi: (0..rows.len() as i16).collect(),
            gain_type: vec![0; rows.len()],
            dead_time: vec![4.0; rows.len()],
            evt_type: vec![1; rows.len()],
            flag: rows.iter().map(|row| row.1).collect(),
            lost_stamps: Vec::new(),
            lost: 0,
            _satellite: PhantomData,
        };
        table.drop_events_without_time();
        table
    }

    pub(super) fn times(&self) -> impl Iterator<Item = f64> + '_ {
        self.time.iter().copied()
    }

    pub(super) fn len(&self) -> usize {
        self.time.len()
    }

    /// 本路事例表里的时间回跳。每路各自有序是 k 路归并的前提，也是搜索
    /// 窗长判据的前提。
    pub(super) fn time_reversals(&self) -> TimeReversals {
        self.time.windows(2).filter(|pair| pair[1] < pair[0]).fold(
            TimeReversals::default(),
            |acc, pair| TimeReversals {
                count: acc.count + 1,
                max_magnitude: acc.max_magnitude.max(pair[0] - pair[1]),
            },
        )
    }
}

/// 事例表内时间回跳的统计量，判据看最大幅度而不是处数：微米级的排序抖动
/// 排一下就没了，整段重复才是要整小时排除的。口径与 SVOM/GRM 一致。
#[derive(Default, Clone, Copy)]
pub struct TimeReversals {
    pub count: usize,
    pub max_magnitude: f64,
}

impl TimeReversals {
    pub fn merge(self, other: Self) -> Self {
        Self {
            count: self.count + other.count,
            max_magnitude: self.max_magnitude.max(other.max_magnitude),
        }
    }
}

impl<'a, S: Satellite> IntoIterator for &'a EventsHdu<S> {
    type Item = Event<S>;
    type IntoIter = EventsHduIterator<'a, S>;

    fn into_iter(self) -> Self::IntoIter {
        EventsHduIterator {
            hdu: self,
            index: 0,
        }
    }
}

pub struct EventsHduIterator<'a, S: Satellite> {
    hdu: &'a EventsHdu<S>,
    index: usize,
}

impl<S: Satellite> Iterator for EventsHduIterator<'_, S> {
    type Item = Event<S>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.hdu.time.len() {
            return None;
        }
        let event = Event {
            time: MissionElapsedTime::new(self.hdu.time[self.index]),
            channel: self.hdu.pi[self.index],
            detector_id: self.hdu.id,
            gain_type: self.hdu.gain_type[self.index],
            dead_time: self.hdu.dead_time[self.index],
            evt_type: self.hdu.evt_type[self.index],
            flag: self.hdu.flag[self.index],
        };
        self.index += 1;
        Some(event)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::instrument::SatB;

    #[test]
    fn events_without_time_are_dropped_from_every_column() {
        let rows = [
            (9.9, 0),
            (10.0, 2),
            (10.0, 12),
            (10.0, 2),
            (10.4, 10),
            (12.0, 2),
            (12.0, 2),
            (12.0, 2),
        ];
        let table = EventsHdu::<SatB>::from_rows(3, &rows);
        assert_eq!(table.lost(), (6, [10.0, 12.0].as_slice()));
        let kept: Vec<_> = table
            .into_iter()
            .map(|event| (event.time.met(), event.channel, event.flag))
            .collect();
        assert_eq!(kept, vec![(9.9, 0, 0), (10.4, 4, 10)]);
    }

    #[test]
    fn gain_pairs_and_flags_alone_leave_a_table_untouched() {
        // 同一光子的高、低增益两条同时间戳；标着 2 / 12 但时间正常的事例也留着
        let rows = [(10.0, 0), (10.0, 10), (10.25, 2), (10.5, 2), (10.5, 12)];
        let table = EventsHdu::<SatB>::from_rows(1, &rows);
        assert_eq!(table.lost(), (0, [].as_slice()));
        assert_eq!(
            table.times().collect::<Vec<_>>(),
            vec![10.0, 10.0, 10.25, 10.5, 10.5]
        );
    }
}
