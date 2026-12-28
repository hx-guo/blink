//! 候选复核的仪器侧（`blink vet`）。事例流来自 `Chunk::search_events`。

use crate::types::instrument::{Grid, Satellite};
use crate::types::Event;
use blink_algorithms::extended_emission::ExtendedEmissionConfig;
use blink_algorithms::selection::SelectionConfig;
use blink_algorithms::vet::VetSource;

/// 四块 GAGG 并排同向，对宇宙暴的响应相同，各为一组。
impl<S: Satellite> VetSource for Grid<S> {
    type Event = Event<S>;
    const N_GROUPS: usize = 4;
    fn group(event: &Event<S>) -> usize {
        event.detector as usize
    }
    fn unit(event: &Event<S>) -> u8 {
        event.detector
    }
    fn lc_channel(event: &Event<S>) -> u16 {
        event.channel as u16
    }
    /// 计数率比 HXMT 低得多，本底缺口按期望计数判
    fn extended_emission_config() -> ExtendedEmissionConfig {
        ExtendedEmissionConfig {
            gap_expected_counts: Some(20.0),
            ..Default::default()
        }
    }
    fn selection() -> SelectionConfig {
        SelectionConfig::provisional()
    }
}
