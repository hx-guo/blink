//! 候选复核的仪器侧（`blink vet`）。事例流来自 `Chunk::search_events`。

use crate::types::{Event, SvomGrm};
use blink_algorithms::selection::SelectionConfig;
use blink_algorithms::vet::VetSource;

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
    fn selection() -> SelectionConfig {
        SelectionConfig::provisional()
    }
}
