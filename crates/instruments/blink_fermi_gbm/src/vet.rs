//! 候选复核的仪器侧（`blink vet`）。

use crate::types::{Chunk, Event, FermiGbm};
use blink_algorithms::selection::SelectionConfig;
use blink_algorithms::vet::{StreamError, VetSource, VetStream};
use blink_core::traits::Chunk as _;
use chrono::{DateTime, Utc};

/// GBM 不分组：12 个 NaI 与 2 个 BGO 朝向各不相同，GRB 的超出本来就不均匀，
/// 分组占比判据挡的是 HXMT 单机箱的时间标签错，这里没有对应物。没有 ACD。
impl VetSource for FermiGbm {
    type Event = Event;
    const N_GROUPS: usize = 1;
    fn group(_event: &Event) -> usize {
        0
    }
    fn unit(event: &Event) -> u8 {
        event.unit
    }
    fn lc_channel(event: &Event) -> u16 {
        // keep() 之后道址在 1..=126
        event.channel as u16
    }
    fn hour_stream(hour: &DateTime<Utc>) -> Result<VetStream<Event>, StreamError> {
        let chunk = Chunk::from_epoch(hour).map_err(|e| StreamError::Unavailable(e.to_string()))?;
        if let Some(reason) = chunk.exclusion() {
            return Err(StreamError::Unavailable(format!("excluded: {reason:?}")));
        }
        Ok(VetStream::new(chunk.events_in_gti().0))
    }
    fn selection() -> SelectionConfig {
        SelectionConfig::provisional()
    }
}
