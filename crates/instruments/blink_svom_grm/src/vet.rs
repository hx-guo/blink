//! 候选复核的仪器侧（`blink vet`）。事例流来自 `Chunk::search_events`。

use crate::types::{Event, SvomGrm};
use blink_algorithms::selection::SelectionConfig;
use blink_algorithms::vet::{StreamError, VetSource, VetStream};
use blink_core::traits::{Chunk as _, Instrument};
use chrono::{DateTime, TimeDelta, Utc};

/// GRM 不分组：三个 GRD 法向相隔 120° 方位，侧面来的 GRB 主要照亮一路（GRB 250919A
/// 一路占 0.74，GRB 250704B 占 0.63），占比上限会放过它们，见 OPEN-QUESTIONS 第 42 条。
/// 没有反符合（`ANTI_COIN` 标的是星上标定源）。
impl VetSource for SvomGrm {
    type Event = Event;
    const N_GROUPS: usize = 1;
    fn group(_event: &Event) -> usize {
        0
    }
    fn unit(event: &Event) -> u8 {
        event.detector_id
    }
    fn lc_channel(event: &Event) -> u16 {
        // keep() 之后道址在 25..=255
        event.channel as u16
    }
    /// 与默认实现相同，另从下一小时的文件补上整点前最后 1 s。下一小时缺失或被体检排除时不补，
    /// 本底有缺口的候选仍给不出 `Z`。
    fn hour_stream(hour: &DateTime<Utc>) -> Result<VetStream<Event>, StreamError> {
        type Hour = <SvomGrm as Instrument>::Chunk;
        let chunk = Hour::from_epoch(hour).map_err(|e| StreamError::Unavailable(e.to_string()))?;
        if let Some(reason) = chunk.exclusion() {
            return Err(StreamError::Unavailable(format!("excluded: {reason:?}")));
        }
        let next = Hour::from_epoch(&(*hour + TimeDelta::hours(1)))
            .ok()
            .filter(|c| c.exclusion().is_none());
        Ok(VetStream {
            events: chunk.live_events_to_hour_end(next.as_ref()),
            particles: Vec::new(),
        })
    }
    fn selection() -> SelectionConfig {
        SelectionConfig::provisional()
    }
}
