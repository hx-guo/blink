use std::sync::OnceLock;

/// GBM 搜索语义的选项，从环境变量读一次。都不设时搜索与加入选项之前逐条相同。
///
/// 每一项都改变搜出来的候选，所以打开时写进逐小时诊断（`hours.json`），产物自己
/// 说明是用哪种口径跑的。`blink search` 与 `blink vet` 读的是同一批事例，两条命令
/// 的选项必须一致。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SearchOptions {
    /// `GBM_BGO_ONLY=1`：只载两路 BGO。2017 年以前的逐小时数据本来就只有 BGO，
    /// 已发表目录的完备性与纯度都是在这个编制上量的。
    pub bgo_only: bool,
    /// `GBM_OVERFLOW_PAIR_VETO=1`：否决溢出对之后的候选，见 `chunk::search`。
    /// 不设时只计数、不丢弃。
    pub overflow_pair_veto: bool,
}

impl SearchOptions {
    /// 本进程的选项。
    pub fn get() -> Self {
        static OPTIONS: OnceLock<SearchOptions> = OnceLock::new();
        *OPTIONS.get_or_init(|| Self {
            bgo_only: switch("GBM_BGO_ONLY"),
            overflow_pair_veto: switch("GBM_OVERFLOW_PAIR_VETO"),
        })
    }
}

fn switch(name: &str) -> bool {
    let value = std::env::var(name).ok();
    parse_switch(value.as_deref()).unwrap_or_else(|| panic!("{name} must be 0 or 1, not {value:?}"))
}

/// 只认 0、1 与不设。写错的值不能当成"关"：那样会悄悄跑成另一种口径。
fn parse_switch(value: Option<&str>) -> Option<bool> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Some(false),
        Some("1") => Some(true),
        Some(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_switch_is_off_unless_set_to_one() {
        assert_eq!(parse_switch(None), Some(false));
        assert_eq!(parse_switch(Some("")), Some(false));
        assert_eq!(parse_switch(Some("0")), Some(false));
        assert_eq!(parse_switch(Some(" 1 ")), Some(true));
    }

    #[test]
    fn a_mistyped_switch_is_an_error_not_off() {
        assert_eq!(parse_switch(Some("true")), None);
        assert_eq!(parse_switch(Some("yes")), None);
    }

    #[test]
    fn the_default_changes_nothing() {
        assert_eq!(
            SearchOptions::default(),
            SearchOptions {
                bgo_only: false,
                overflow_pair_veto: false
            }
        );
    }
}
