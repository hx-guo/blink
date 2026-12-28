//! 候选复核的仪器侧（`blink vet`）。事例流来自 `Chunk::search_events`，CPD 的事例走
//! `VetSource::particles`（独立的一路数据，不是 GRD 事例上的标志）。

use crate::types::instrument::{Gecam, Satellite};
use crate::types::Event;
use blink_algorithms::selection::SelectionConfig;
use blink_algorithms::vet::VetSource;

/// 起步不分组：各路 GRD 朝向不同，宇宙暴的超出本来就不均匀，与 GBM 同样只看 `Z`。
impl<S: Satellite> VetSource for Gecam<S> {
    type Event = Event<S>;
    const N_GROUPS: usize = 1;
    fn group(_event: &Event<S>) -> usize {
        0
    }
    fn unit(event: &Event<S>) -> u8 {
        event.detector_id
    }
    fn lc_channel(event: &Event<S>) -> u16 {
        // 准入之后道址 ≥ 能阈道
        event.channel as u16
    }
    fn selection() -> SelectionConfig {
        SelectionConfig::provisional()
    }
}
