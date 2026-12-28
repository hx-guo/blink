//! 候选复核的仪器侧（`blink vet`）。事例流来自 `Chunk::search_events`。

use crate::types::{Event, SvomGrm};
use blink_algorithms::selection::SelectionConfig;
use blink_algorithms::vet::VetSource;

/// GRM 三个 GRD 各为一组。没有反符合（`ANTI_COIN` 标的是星上标定源）。
impl VetSource for SvomGrm {
    type Event = Event;
    const N_GROUPS: usize = 3;
    fn group(event: &Event) -> usize {
        // detector_id 是 HDU 号 1..=3
        event.detector_id as usize - 1
    }
    fn unit(event: &Event) -> u8 {
        event.detector_id
    }
    fn lc_channel(event: &Event) -> u16 {
        // keep() 之后道址在 25..=255
        event.channel as u16
    }
    fn selection() -> SelectionConfig {
        SelectionConfig::provisional()
    }
}
