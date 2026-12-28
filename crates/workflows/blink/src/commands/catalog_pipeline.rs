//! 实时管线的目录生成（S3 列车 + S4 判选）：逐日 signals / hours / vet → 目录。
//!
//! 与 `catalog.rs`（读 `tgfs.json`、论文判选）的区别：
//!
//! * **不用闪电数据。** 闪电数据总比卫星数据晚到，实时管线不等它。
//! * **判选常数按仪器取**（`VetSource::selection`，可用 `--selection` 的 JSON 覆盖），
//!   原样写进 manifest。HXMT：`fa ≤ 1e-5`、列车阈 34、GRB 剔除。
//! * **列车在这里算。** 邻居数与阈值用 `blink_algorithms::train`，与 `blink wwlln`
//!   同一实现，池是磁盘上全部 `*_signals.json`。
//! * **GRB 剔除。** 读 `blink vet` 的逐候选判据，再把被判掉者 1 s 内的入选候选算作
//!   同一个暴一并剔除（HXMT 论文 4.6 节）。
//! * **仪器特有的否决。** `VetSource::checks` 的结果只有列进 `SelectionConfig::vetoes`
//!   才剔候选；没列进去的照样作为 `check_*` 列写出来。
//! * **事件状态。** 判据所需的数据都齐了才是 `final`，否则 `provisional` 并写明
//!   缺什么（`pending` 列）。编号只发给 final（见 docs/tgf-pipeline-design.md 第 3 节）。
//!   数据缺口过了宽限期就是定论：缺数小时算已有结论；本底有缺口、GRB 检验算不出 Z 的候选
//!   照样入选（`grb_z` 空着），同 HXMT 论文（算不出 Z 的那一个 TGF 留在目录里）。
//!
//! 产出到 `--out-dir`：
//!
//! * `catalog.csv`：入选事件（final 与 provisional），按 start 排序；
//! * `rejected.csv`：过了显著性但被列车、GRB 判据或仪器特有否决剔除的候选及原因；
//! * `manifest.json`：代码版本、判据常数、逐步计数、数据范围与活时间；
//! * `exposure.json`：逐日 `*_exposure.json`（S5）的合计——1° 经纬格、纬度 × 视太阳时、
//!   纬度 × 月份的活时间（秒），率估计的分母。活时间与搜索同一口径。
//!
//! 逐步计数同时打印到 stderr，无静默过滤。

use crate::commands::vet::Vet;
use blink_algorithms::selection::{SelectionConfig, SelectionStatus, TrainThreshold};
use blink_algorithms::train::{
    TRAIN_HALF_WINDOW_US, median_u32, neighbor_counts_us, train_threshold,
};
use blink_algorithms::vet::VetSource;
use blink_core::types::{ExclusionReason, UnifiedSignal};
use blink_hxmt_he::algorithms::acd::{BEAM_P_THRESHOLD, TOP_SHARE_REFERENCE};
use blink_search::DayReport;
use blink_search::exposure::DayExposure;
use chrono::{DateTime, Datelike, NaiveDate, TimeDelta, Timelike, Utc};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;

/// 一天的磁盘产物
struct Day {
    signals: Vec<UnifiedSignal>,
    hours: Option<DayReport>,
    vets: Vec<Vet>,
    exposure: Option<DayExposure>,
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Option<T> {
    let content = fs::read_to_string(path).ok()?;
    Some(
        serde_json::from_str(&content)
            .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display())),
    )
}

/// 扫 `<data>/<slug>/YYYY/MM/YYYYMMDD_signals.json`，按日期收齐三种文件。
fn load_days(root: &Path) -> BTreeMap<NaiveDate, Day> {
    let mut days = BTreeMap::new();
    let entries = |dir: &Path| -> Vec<std::path::PathBuf> {
        let mut paths: Vec<_> = fs::read_dir(dir)
            .map(|it| it.filter_map(|e| e.ok().map(|e| e.path())).collect())
            .unwrap_or_default();
        paths.sort();
        paths
    };
    for year in entries(root) {
        for month in entries(&year) {
            for file in entries(&month) {
                let Some(name) = file.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                let Some(stem) = name.strip_suffix("_signals.json") else {
                    continue;
                };
                let Ok(date) = NaiveDate::parse_from_str(stem, "%Y%m%d") else {
                    continue;
                };
                days.insert(
                    date,
                    Day {
                        signals: read_json(&file).unwrap_or_default(),
                        hours: read_json(&month.join(format!("{stem}_hours.json"))),
                        vets: read_json(&month.join(format!("{stem}_vet.json"))).unwrap_or_default(),
                        exposure: read_json(&month.join(format!("{stem}_exposure.json"))),
                    },
                );
            }
        }
    }
    days
}

/// 与 signals 内串一致的时间字符串（serde 同一格式，供下游按 start 精确 join）
fn time_string(t: &DateTime<Utc>) -> String {
    serde_json::to_string(t)
        .expect("serialize datetime")
        .trim_matches('"')
        .to_string()
}

fn floor_hour(t: DateTime<Utc>) -> DateTime<Utc> {
    t.date_naive()
        .and_hms_opt(t.hour(), 0, 0)
        .expect("valid hour")
        .and_utc()
}

/// 临时 ID：`<slug>-<YYYYMMDDTHHMMSS.ffffff>`（候选起点，UTC）
pub fn cand_id(slug: &str, start: &DateTime<Utc>) -> String {
    format!("{slug}-{}", start.format("%Y%m%dT%H%M%S%.6f"))
}

/// 经度折到 [−180, 180)
fn wrap_longitude(lon: f64) -> f64 {
    (lon + 180.0).rem_euclid(360.0) - 180.0
}

enum Rejection {
    Train,
    Grb,
    GrbSameBurst,
    /// `SelectionConfig::vetoes` 的下标
    Veto(usize),
}

impl Rejection {
    fn reason(&self, config: &SelectionConfig) -> String {
        match self {
            Rejection::Train => "train".into(),
            Rejection::Grb => "grb".into(),
            Rejection::GrbSameBurst => "grb_same_burst".into(),
            Rejection::Veto(k) => format!("veto_{}", config.vetoes[*k]),
        }
    }
}

/// 数据缺失要等多久才算定论：实时运行时文件可能只是还没到。缺数的小时、GRB 检验本底里的
/// 缺口都按它
pub const DEFAULT_SETTLE_DAYS: i64 = 7;

/// GRB 判据的最大组占比；不分组的仪器（GBM）没有这个量，留空
fn group_share(vet: &&Vet) -> Option<String> {
    (vet.grb.group_excess.len() > 1).then(|| format!("{:.3}", vet.grb.max_group_share))
}

/// manifest 里 GRB 判据的说明；HXMT 的分组是机箱
const GRB_RULE: &str = "Z > 5 in [-0.1, +0.3) s outside the candidate, largest box share < 0.6";

/// 判选常数：仪器自带的值，叠加 `--selection` 文件里给出的字段，再叠加两个列车阈开关。
/// 拼错的字段名与还没实现的预留字段都报错，不悄悄忽略。判选已冻结（已发表）的仪器不接受任何改动。
pub fn selection_config<I: VetSource>(
    overrides: Option<&Path>,
    train_threshold: Option<u32>,
    train_threshold_from_pool: bool,
) -> SelectionConfig {
    let mut config = I::selection();
    if let Some(path) = overrides {
        let fields: serde_json::Map<String, serde_json::Value> =
            read_json(path).unwrap_or_else(|| panic!("cannot read {}", path.display()));
        let mut value = serde_json::to_value(&config).expect("serialize selection");
        value.as_object_mut().expect("selection is an object").extend(fields);
        config = serde_json::from_value(value)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }
    if let Some(n) = train_threshold {
        config.train_threshold = TrainThreshold::Fixed(n);
    } else if train_threshold_from_pool {
        config.train_threshold = TrainThreshold::FromPool;
    }
    config.validate().unwrap_or_else(|e| panic!("selection: {e}"));
    let builtin = I::selection();
    assert!(
        builtin.status != SelectionStatus::Frozen || config == builtin,
        "selection: the selection of {} is published and frozen",
        I::name()
    );
    config
}

pub fn cmd_catalog_pipeline<I: VetSource>(
    data: &Path,
    out_dir: &Path,
    config: &SelectionConfig,
    settle_days: i64,
) {
    let select_fa = config.max_false_positive_per_year;
    // 比它新的缺数小时不算"已有结论"：数据晚到时，相邻事件的列车计数还会变
    let settled_before = Utc::now() - TimeDelta::days(settle_days);
    let slug = I::name().replace('/', "_");
    let root = data.join(&slug);
    let days = load_days(&root);
    assert!(!days.is_empty(), "catalog: no *_signals.json under {}", root.display());

    // 账本：哪些小时已经有了结论（搜过或显式排除），以及活时间
    let mut accounted: BTreeSet<DateTime<Utc>> = BTreeSet::new();
    let mut searched_seconds = 0.0;
    let mut days_without_hours = 0usize;
    for (date, day) in &days {
        match &day.hours {
            Some(report) => {
                searched_seconds += report.searched_seconds;
                for record in &report.hours {
                    let hour = date.and_hms_opt(record.hour, 0, 0).expect("valid hour").and_utc();
                    let awaiting = record.reason == Some(ExclusionReason::MissingData) && hour >= settled_before;
                    if !awaiting {
                        accounted.insert(hour);
                    }
                }
            }
            None => days_without_hours += 1,
        }
    }

    // S5 曝光合计。纬度 × 月份由逐日地图按日期折出
    let mut live_seconds = 0.0;
    let mut no_ephemeris_seconds = 0.0;
    let mut days_with_exposure = 0usize;
    let mut map: BTreeMap<(u16, u16), f64> = BTreeMap::new();
    let mut lst: BTreeMap<(u16, u16), f64> = BTreeMap::new();
    let mut month: BTreeMap<(u16, u16), f64> = BTreeMap::new();
    for (date, day) in &days {
        let Some(e) = &day.exposure else { continue };
        days_with_exposure += 1;
        live_seconds += e.live_seconds;
        no_ephemeris_seconds += e.no_ephemeris_seconds;
        for &(i, j, s) in &e.map {
            *map.entry((i, j)).or_default() += s;
            *month.entry((i, date.month() as u16)).or_default() += s;
        }
        for &(i, j, s) in &e.lst {
            *lst.entry((i, j)).or_default() += s;
        }
    }
    let cells = |m: &BTreeMap<(u16, u16), f64>| -> Vec<(u16, u16, f64)> {
        m.iter().map(|(&(i, j), &s)| (i, j, (s * 10.0).round() / 10.0)).collect()
    };

    let mut pool: Vec<&UnifiedSignal> = days.values().flat_map(|d| d.signals.iter()).collect();
    pool.sort_by_key(|s| s.start);
    let vets: HashMap<DateTime<Utc>, &Vet> = days
        .values()
        .flat_map(|d| d.vets.iter())
        .map(|v| (v.start, v))
        .collect();
    let n_pool = pool.len();

    // S3 列车：全池邻居数，阈值按池或固定
    let times_us: Vec<i64> = pool.iter().map(|s| s.start.timestamp_micros()).collect();
    let neighbors = neighbor_counts_us(&times_us);
    let (threshold, threshold_fixed) = match config.train_threshold {
        TrainThreshold::Fixed(n) => (n, true),
        TrainThreshold::FromPool => (train_threshold(&times_us, &neighbors), false),
    };

    // S4 判选：显著性 → 列车 → GRB（逐候选） → 同一个暴 → 仪器特有的否决
    let mut rejected: Vec<(usize, Rejection)> = Vec::new();
    let mut selected: Vec<usize> = Vec::new();
    let mut n_significant = 0usize;
    for (i, signal) in pool.iter().enumerate() {
        if signal.false_positive_per_year > select_fa {
            continue;
        }
        n_significant += 1;
        if neighbors[i] > threshold {
            rejected.push((i, Rejection::Train));
        } else {
            selected.push(i);
        }
    }
    let n_after_train = selected.len();
    let flagged: Vec<i64> = selected
        .iter()
        .filter(|_| config.grb_veto)
        .filter(|&&i| vets.get(&pool[i].start).is_some_and(|v| v.grb.flagged))
        .map(|&i| times_us[i])
        .collect();
    let same_burst_us = (config.grb_same_burst_s * 1e6) as i64;
    let mut kept: Vec<usize> = Vec::new();
    let (mut n_grb, mut n_same_burst) = (0usize, 0usize);
    let mut n_vetoed = vec![0usize; config.vetoes.len()];
    // 第一条判中的否决；判不了（没复核、没有这一项、数据不足）的不剔，进 `pending`
    let veto_of = |signal: &UnifiedSignal| -> Option<usize> {
        let vet = vets.get(&signal.start)?;
        config
            .vetoes
            .iter()
            .position(|name| vet.checks.get(name).is_some_and(|c| c.flagged == Some(true)))
    };
    for i in selected {
        let t = times_us[i];
        if flagged.binary_search(&t).is_ok() {
            n_grb += 1;
            rejected.push((i, Rejection::Grb));
        } else if flagged.iter().any(|&f| (f - t).abs() < same_burst_us) {
            n_same_burst += 1;
            rejected.push((i, Rejection::GrbSameBurst));
        } else if let Some(k) = veto_of(pool[i]) {
            n_vetoed[k] += 1;
            rejected.push((i, Rejection::Veto(k)));
        } else {
            kept.push(i);
        }
    }

    // 状态：判据所需的东西齐了才 final
    let half_window = TimeDelta::microseconds(TRAIN_HALF_WINDOW_US);
    let pending_of = |signal: &UnifiedSignal| -> Vec<&'static str> {
        let mut pending = Vec::new();
        match vets.get(&signal.start) {
            None => pending.push("not_vetted"),
            // 本底有缺口算不出 Z：宽限期内等数据，过了就是定论，按论文入选
            Some(v) => {
                let waiting = signal.start >= settled_before;
                if config.grb_veto && v.grb.z.is_none() && waiting {
                    pending.push("grb_background_gap");
                }
                for name in &config.vetoes {
                    match v.checks.get(name) {
                        // vet 文件是旧版写的，没有这一项：重跑 `blink vet --force`，不会自己好
                        None => pending.push("veto_not_computed"),
                        Some(c) if c.flagged.is_none() && waiting => pending.push("veto_undecided"),
                        Some(_) => {}
                    }
                }
                pending.dedup();
            }
        }
        let mut hour = floor_hour(signal.start - half_window);
        let last = floor_hour(signal.start + half_window);
        while hour <= last {
            if !accounted.contains(&hour) {
                pending.push("neighbors_unsearched");
                break;
            }
            hour += TimeDelta::hours(1);
        }
        pending
    };

    fs::create_dir_all(out_dir).expect("failed to create output directory");
    let mut rows = String::from(
        "cand_id,instrument,status,pending,start,stop,peak,duration_us,count,\
         false_positive_per_year,longitude,latitude,altitude_km,solar_time,neighbors_10min,\
         grb_z,grb_max_box_share,electron_beam,beam_p,det_share_max,\
         n,n_acd,n_acd_multi,n_bg,n_acd_bg",
    );
    // 仪器特有判据各占两列（值、是否判中）；没有这类判据的仪器（HXMT）列不变
    let check_names: BTreeSet<&str> =
        vets.values().flat_map(|v| v.checks.keys().map(String::as_str)).collect();
    for name in &check_names {
        rows.push_str(&format!(",check_{name},check_{name}_flag"));
    }
    rows.push('\n');
    let (mut n_final, mut n_beams) = (0usize, 0usize);
    let mut pending_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for &i in &kept {
        let s = pool[i];
        let vet = vets.get(&s.start);
        let pending = pending_of(s);
        if pending.is_empty() {
            n_final += 1;
        }
        for p in &pending {
            *pending_counts.entry(p).or_default() += 1;
        }
        let beam = vet.and_then(|v| v.electron_beam.as_ref());
        n_beams += beam.is_some_and(|b| b.flagged) as usize;
        let acd = vet.and_then(|v| v.acd.as_ref()).or(s.acd.as_ref());
        rows.push_str(&format!(
            "{},{},{},{},{},{},{},{:.3},{},{:e},{:.4},{:.4},{:.1},{},{},{},{},{},{},{},{}",
            cand_id(&slug, &s.start),
            I::name(),
            if pending.is_empty() { "final" } else { "provisional" },
            pending.join("|"),
            time_string(&s.start),
            time_string(&s.stop),
            time_string(&s.peak_time()),
            // 持续时间 = 最佳区间（最显著窗口首末事例之间），同 HXMT 目录论文；不是合并后整个候选窗的宽度
            s.bin_size_best.get::<uom::si::time::microsecond>(),
            s.count,
            s.false_positive_per_year,
            wrap_longitude(s.position.longitude),
            s.position.latitude,
            s.position.altitude.get::<uom::si::length::kilometer>(),
            // 峰值时刻星下点的视太阳时，与曝光（S5）同一公式
            blink_solar::apparent_solar_time(s.peak_time(), s.position.longitude.rem_euclid(360.0))
                .format("%H:%M:%S"),
            neighbors[i],
            vet.and_then(|v| v.grb.z).map(|z| format!("{z:.2}")).unwrap_or_default(),
            vet.and_then(group_share).unwrap_or_default(),
            beam.map(|b| (b.flagged as u8).to_string()).unwrap_or_default(),
            beam.map(|b| format!("{:.3e}", b.p)).unwrap_or_default(),
            vet.map(|v| format!("{:.3}", v.det_share_max)).unwrap_or_default(),
            match acd {
                Some(a) => format!("{},{},{},{},{}", a.n, a.n_acd, a.n_acd_multi, a.n_bg, a.n_acd_bg),
                None => ",,,,".to_string(),
            },
        ));
        for name in &check_names {
            let check = vet.and_then(|v| v.checks.get(*name));
            rows.push_str(&format!(
                ",{},{}",
                check.and_then(|c| c.value).map(|v| format!("{v:.6e}")).unwrap_or_default(),
                check
                    .and_then(|c| c.flagged)
                    .map(|f| (f as u8).to_string())
                    .unwrap_or_default(),
            ));
        }
        rows.push('\n');
    }
    fs::write(out_dir.join("catalog.csv"), rows).expect("failed to write catalog.csv");

    rejected.sort_by_key(|(i, _)| *i);
    let mut rejected_rows =
        String::from("cand_id,start,false_positive_per_year,reason,neighbors_10min,grb_z,grb_max_box_share\n");
    for (i, reason) in &rejected {
        let s = pool[*i];
        let vet = vets.get(&s.start);
        rejected_rows.push_str(&format!(
            "{},{},{:e},{},{},{},{}\n",
            cand_id(&slug, &s.start),
            time_string(&s.start),
            s.false_positive_per_year,
            reason.reason(config),
            neighbors[*i],
            vet.and_then(|v| v.grb.z).map(|z| format!("{z:.2}")).unwrap_or_default(),
            vet.and_then(group_share).unwrap_or_default(),
        ));
    }
    fs::write(out_dir.join("rejected.csv"), rejected_rows).expect("failed to write rejected.csv");

    let n_train = n_significant - n_after_train;
    // 电子束检验只在有 ACD 的仪器上做（vet 给出 electron_beam）
    let has_beam_test = vets.values().any(|v| v.electron_beam.is_some());
    let vetoed: BTreeMap<&str, usize> =
        config.vetoes.iter().map(String::as_str).zip(n_vetoed.iter().copied()).collect();
    // 复核过的入选候选里各判据判中多少，不管有没有当否决用：开关一条否决之前先看这里
    let mut check_flagged: BTreeMap<&str, usize> = check_names.iter().map(|&n| (n, 0)).collect();
    for i in rejected.iter().map(|(i, _)| *i).chain(kept.iter().copied()) {
        for (name, check) in vets.get(&pool[i].start).iter().flat_map(|v| &v.checks) {
            *check_flagged.entry(name).or_default() += (check.flagged == Some(true)) as usize;
        }
    }
    let mut manifest = serde_json::json!({
        "instrument": I::name(),
        "slug": slug,
        "generated_at": time_string(&Utc::now()),
        "blink_git": env!("BLINK_GIT"),
        "data": {
            "first_day": days.keys().next().map(|d| d.to_string()),
            "last_day": days.keys().next_back().map(|d| d.to_string()),
            "days": days.len(),
            "days_without_hours": days_without_hours,
            "searched_seconds": searched_seconds,
            // 曝光的活时间（GTI 交集减屏蔽，与搜索同口径）；没有曝光文件的天不计
            "live_seconds": live_seconds,
            "no_ephemeris_seconds": no_ephemeris_seconds,
            "days_with_exposure": days_with_exposure,
        },
        "selection": {
            "max_false_positive_per_year": select_fa,
            "train_half_window_s": TRAIN_HALF_WINDOW_US / 1_000_000,
            "train_threshold": threshold,
            "train_threshold_fixed": threshold_fixed,
            "missing_data_settle_days": settle_days,
            "grb_rule": GRB_RULE,
            "grb_same_burst_s": config.grb_same_burst_s,
        },
        "counts": {
            "pool": n_pool,
            "significant": n_significant,
            "train_removed": n_train,
            "grb_removed": n_grb,
            "grb_same_burst_removed": n_same_burst,
            "catalog": kept.len(),
            "final": n_final,
            "provisional": kept.len() - n_final,
            "pending": pending_counts,
            "electron_beams": n_beams,
        },
    });
    // 已发表的仪器：manifest 的字段也与发表时相同，不加不改
    if config.status != SelectionStatus::Frozen {
        let selection = &mut manifest["selection"];
        selection["status"] = serde_json::json!(config.status);
        selection["pool_median_neighbors"] =
            serde_json::json!(if n_pool > 0 { median_u32(&neighbors) } else { 0 });
        selection["grb_rule"] = serde_json::json!(if I::N_GROUPS > 1 {
            GRB_RULE.replace("box", "group")
        } else {
            GRB_RULE.split(", largest").next().unwrap_or(GRB_RULE).to_string()
        });
        selection["grb_veto"] = serde_json::json!(config.grb_veto);
        selection["vetoes"] = serde_json::json!(config.vetoes);
        selection["calibration"] = serde_json::json!(config.calibration);
        selection["max_far"] = serde_json::json!(config.max_far);
        selection["min_p_tgf"] = serde_json::json!(config.min_p_tgf);
        manifest["counts"]["vetoed"] = serde_json::json!(vetoed);
        manifest["counts"]["check_flagged"] = serde_json::json!(check_flagged);
    }
    if has_beam_test {
        manifest["selection"]["electron_beam_p"] = serde_json::json!(BEAM_P_THRESHOLD);
        manifest["selection"]["electron_beam_top_share_reference"] = serde_json::json!(TOP_SHARE_REFERENCE);
    }
    let exposure = serde_json::json!({
        "instrument": I::name(),
        "live_seconds": live_seconds,
        "no_ephemeris_seconds": no_ephemeris_seconds,
        "days_with_exposure": days_with_exposure,
        "days": days.len(),
        "map": { "i": "latitude cell, floor(lat + 90)", "j": "longitude cell, floor(lon mod 360)", "cells": cells(&map) },
        "lst": { "i": "latitude cell", "j": "apparent solar time, half hours", "cells": cells(&lst) },
        "month": { "i": "latitude cell", "j": "month (1-12)", "cells": cells(&month) },
    });
    fs::write(out_dir.join("exposure.json"), exposure.to_string()).expect("failed to write exposure.json");

    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).expect("serialize manifest"),
    )
    .expect("failed to write manifest.json");

    eprintln!(
        "catalog {}: pool {n_pool} -> fa<={select_fa:e} {n_significant} -> train removed {n_train} \
         (neighbors > {threshold}{}) -> GRB removed {n_grb} + same burst {n_same_burst} -> {}\
         catalog {} ({n_final} final, {} provisional {pending_counts:?}), {n_beams} electron beams; \
         {:.2} yr searched over {} days, exposure {:.2} yr live on {days_with_exposure} days -> {}",
        I::name(),
        if threshold_fixed { ", fixed" } else { "" },
        vetoed.iter().map(|(name, n)| format!("{name} removed {n} -> ")).collect::<String>(),
        kept.len(),
        kept.len() - n_final,
        searched_seconds / (365.25 * 86400.0),
        days.len(),
        live_seconds / (365.25 * 86400.0),
        out_dir.display(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use blink_hxmt_he::types::HxmtHe;

    fn signal(start: &str, fa: f64) -> String {
        format!(
            r#"{{"start": "{start}", "stop": "{start}",
                "bin_size_min": 0.0001, "bin_size_max": 0.001, "bin_size_best": 0.0005,
                "delay": 0.0, "count": 20, "mean": 0.5, "sf": 1e-12,
                "false_positive_per_year": {fa},
                "position": {{ "longitude": 270.0, "latitude": 10.0, "altitude": 540000.0 }},
                "instrument": "Insight-HXMT/HE"}}"#
        )
    }

    fn hours(date: &str, n: u32) -> String {
        let records: Vec<String> = (0..n)
            .map(|h| format!(r#"{{"hour": {h}, "status": "searched", "searched_seconds": 3600.0, "n_signals": 0}}"#))
            .collect();
        format!(
            r#"{{"date": "{date}", "instrument": "Insight-HXMT/HE", "searched_hours": {n},
                "excluded_hours": 0, "searched_seconds": {}, "excluded_by_reason": {{}},
                "n_signals": 0, "hours": [{}]}}"#,
            3600.0 * n as f64,
            records.join(",")
        )
    }

    fn vet(start: &str, z: Option<f64>, flagged: bool) -> String {
        format!(
            r#"{{"start": "{start}", "stop": "{start}", "instrument": "Insight-HXMT/HE",
                "false_positive_per_year": 1e-9,
                "grb": {{"observed": 10, "expected": 10.0, "z": {}, "group_excess": [0,0,0],
                         "max_group_share": 0.3, "flagged": {flagged}}},
                "det_share_max": 0.1,
                "electron_beam": {{"top_only": 1, "side_only": 1, "p": 0.8, "flagged": false}}}}"#,
            z.map(|z| z.to_string()).unwrap_or("null".into())
        )
    }

    #[test]
    fn train_grb_and_status() {
        let dir = std::env::temp_dir().join(format!("blink_catalog_pipeline_{}", std::process::id()));
        let month = dir.join("data/Insight-HXMT_HE/2024/10");
        fs::create_dir_all(&month).unwrap();
        let mut signals = vec![
            // 弱候选：不入选
            signal("2024-10-09T01:00:00.000000000Z", 0.5),
            // final
            signal("2024-10-09T02:00:00.000000000Z", 1e-9),
            // GRB 判掉，以及 0.5 s 后的同一个暴
            signal("2024-10-09T03:00:00.000000000Z", 1e-9),
            signal("2024-10-09T03:00:00.500000000Z", 1e-9),
            // 本底缺口：provisional
            signal("2024-10-09T04:00:00.000000000Z", 1e-9),
            // 没复核：provisional
            signal("2024-10-09T05:00:00.000000000Z", 1e-9),
            // 23:55 的候选：+10 min 落进次日 00 时，次日没搜：provisional
            signal("2024-10-09T23:55:00.000000000Z", 1e-9),
        ];
        // 06 时一串 40 个候选：列车
        signals.extend((0..40).map(|k| signal(&format!("2024-10-09T06:00:{:02}.000000000Z", k), 1e-9)));
        fs::write(month.join("20241009_signals.json"), format!("[{}]", signals.join(","))).unwrap();
        fs::write(month.join("20241009_hours.json"), hours("2024-10-09", 24)).unwrap();
        let vets = [
            vet("2024-10-09T02:00:00.000000000Z", Some(0.3), false),
            vet("2024-10-09T03:00:00.000000000Z", Some(30.0), true),
            vet("2024-10-09T03:00:00.500000000Z", Some(0.1), false),
            vet("2024-10-09T04:00:00.000000000Z", None, false),
            vet("2024-10-09T23:55:00.000000000Z", Some(0.1), false),
        ];
        fs::write(month.join("20241009_vet.json"), format!("[{}]", vets.join(","))).unwrap();
        fs::write(
            month.join("20241009_exposure.json"),
            r#"{"date": "2024-10-09", "instrument": "Insight-HXMT/HE", "step_seconds": 1.0,
                "live_seconds": 30.0, "no_ephemeris_seconds": 5.0,
                "map": [[90, 0, 10.0], [91, 1, 15.0]], "lst": [[90, 24, 25.0]]}"#,
        )
        .unwrap();

        let out = dir.join("out");
        // 宽限期按 10 万天算：数据都还"刚到"，缺口都还在等
        cmd_catalog_pipeline::<HxmtHe>(&dir.join("data"), &out, &HxmtHe::selection(), 100_000);

        let csv = fs::read_to_string(out.join("catalog.csv")).unwrap();
        let row = |t: &str| csv.lines().find(|l| l.contains(t)).map(str::to_string);
        assert!(row("T02:00:00Z").unwrap().contains(",final,,"));
        // duration_us 是最佳区间 0.5 ms，不是 stop − start（这里为 0）
        assert!(row("T02:00:00Z").unwrap().contains(",500.000,20,"), "{csv}");
        assert!(row("T04:00:00Z").unwrap().contains(",provisional,grb_background_gap,"));
        assert!(row("T05:00:00Z").unwrap().contains(",provisional,not_vetted,"));
        assert!(row("T23:55:00Z").unwrap().contains(",provisional,neighbors_unsearched,"));
        assert!(row("T01:00:00Z").is_none() && row("T03:00:00").is_none() && row("T06:00").is_none());
        // 经度折到 [−180, 180)，ID 用 slug
        assert!(row("T02:00:00Z").unwrap().starts_with("Insight-HXMT_HE-20241009T020000.000000,"));
        assert!(row("T02:00:00Z").unwrap().contains(",-90.0000,"));
        // 02:00 UTC 在 90°W：地方平时 20:00，10 月上旬时差约 +12 min
        assert!(row("T02:00:00Z").unwrap().contains(",20:1"), "{csv}");

        let rejected = fs::read_to_string(out.join("rejected.csv")).unwrap();
        assert_eq!(rejected.matches(",train,").count(), 40);
        assert_eq!(rejected.matches(",grb,").count(), 1);
        assert_eq!(rejected.matches(",grb_same_burst,").count(), 1);

        let manifest: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(out.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(manifest["counts"]["catalog"], 4);
        assert_eq!(manifest["counts"]["final"], 1);
        assert_eq!(manifest["selection"]["train_threshold"], 34);
        assert_eq!(manifest["data"]["live_seconds"], 30.0);
        let exposure: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(out.join("exposure.json")).unwrap()).unwrap();
        // 10 月：两个纬度格各进 month = 10
        assert_eq!(exposure["month"]["cells"], serde_json::json!([[90, 10, 10.0], [91, 10, 15.0]]));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_check_removes_candidates_only_when_it_is_listed_as_a_veto() {
        let dir = std::env::temp_dir().join(format!("blink_catalog_veto_{}", std::process::id()));
        let month = dir.join("data/Insight-HXMT_HE/2024/10");
        fs::create_dir_all(&month).unwrap();
        let starts = ["2024-10-09T02:00:00.000000000Z", "2024-10-09T04:00:00.000000000Z", "2024-10-09T06:00:00.000000000Z"];
        let signals: Vec<String> = starts.iter().map(|s| signal(s, 1e-9)).collect();
        fs::write(month.join("20241009_signals.json"), format!("[{}]", signals.join(","))).unwrap();
        fs::write(month.join("20241009_hours.json"), hours("2024-10-09", 24)).unwrap();
        // 判中、没判中、数据不足
        let vets: Vec<String> = starts
            .iter()
            .zip([("0.9", "true"), ("0.1", "false"), ("null", "null")])
            .map(|(s, (value, flagged))| {
                let v = vet(s, Some(0.1), false);
                format!(r#"{},"checks": {{"pair": {{"value": {value}, "flagged": {flagged}}}}}}}"#, &v[..v.len() - 1])
            })
            .collect();
        fs::write(month.join("20241009_vet.json"), format!("[{}]", vets.join(","))).unwrap();
        let run = |config: &SelectionConfig, settle: i64, tag: &str| {
            let out = dir.join(tag);
            cmd_catalog_pipeline::<HxmtHe>(&dir.join("data"), &out, config, settle);
            let read = |f: &str| fs::read_to_string(out.join(f)).unwrap();
            let manifest: serde_json::Value = serde_json::from_str(&read("manifest.json")).unwrap();
            (read("catalog.csv"), read("rejected.csv"), manifest)
        };
        // 只记不剔（HXMT 自己没有这类判据，这里只借它的数据格式）
        let open = || SelectionConfig { status: SelectionStatus::Provisional, ..HxmtHe::selection() };
        let (csv, _, manifest) = run(&open(), 7, "off");
        assert_eq!(csv.lines().count(), 4);
        assert!(csv.lines().next().unwrap().ends_with(",n_acd_bg,check_pair,check_pair_flag"));
        assert_eq!(manifest["counts"]["check_flagged"]["pair"], 1);
        assert_eq!(manifest["counts"]["vetoed"], serde_json::json!({}));
        // 列为否决：剔一个；数据不足的在宽限期内等，过了就入选
        let config = SelectionConfig { vetoes: vec!["pair".into()], ..open() };
        let (csv, rejected, manifest) = run(&config, 7, "on");
        assert_eq!(csv.lines().count(), 3);
        assert!(!csv.contains("provisional"));
        assert!(rejected.contains(",veto_pair,"));
        assert_eq!(manifest["counts"]["vetoed"]["pair"], 1);
        assert!(run(&config, 100_000, "wait").0.contains(",provisional,veto_undecided,"));
        // vet 里根本没有这一项：不当作没判中
        let config = SelectionConfig { vetoes: vec!["other".into()], ..open() };
        assert_eq!(run(&config, 7, "absent").0.matches(",provisional,veto_not_computed,").count(), 3);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_published_selection_of_hxmt_is_locked() {
        use blink_algorithms::extended_emission::ExtendedEmissionConfig;
        // 论文与已公开目录的值。改这里等于改已发表的判选。
        let published = SelectionConfig {
            status: SelectionStatus::Frozen,
            max_false_positive_per_year: 1e-5,
            train_threshold: TrainThreshold::Fixed(34),
            grb_veto: true,
            grb_same_burst_s: 1.0,
            vetoes: vec![],
            calibration: None,
            max_far: None,
            min_p_tgf: None,
        };
        assert_eq!(selection_config::<HxmtHe>(None, None, false), published);
        let grb: ExtendedEmissionConfig = HxmtHe::extended_emission_config();
        assert_eq!((grb.z_threshold, grb.max_group_share), (5.0, 0.6));
        assert_eq!((grb.test, grb.background), ((-0.1, 0.3), [(-2.0, -0.5), (0.5, 2.0)]));
        assert_eq!((grb.exclude_pad, grb.max_background_gap), (0.001, 0.01));
        assert_eq!(grb.gap_expected_counts, None);
        assert_eq!(HxmtHe::N_GROUPS, 3);
        // 写出原值可以，任何改动都拒绝
        assert_eq!(selection_config::<HxmtHe>(None, Some(34), false), published);
        assert!(std::panic::catch_unwind(|| selection_config::<HxmtHe>(None, Some(35), false)).is_err());
        assert!(std::panic::catch_unwind(|| selection_config::<HxmtHe>(None, None, true)).is_err());
        let path = std::env::temp_dir().join(format!("blink_selection_hxmt_{}.json", std::process::id()));
        for change in [
            r#"{"max_false_positive_per_year": 1e-3}"#,
            r#"{"grb_veto": false}"#,
            r#"{"vetoes": ["pair"]}"#,
            r#"{"status": "provisional"}"#,
            r#"{"min_p_tgf": 0.9}"#,
        ] {
            fs::write(&path, change).unwrap();
            assert!(
                std::panic::catch_unwind(|| selection_config::<HxmtHe>(Some(&path), None, false)).is_err(),
                "{change} accepted"
            );
        }
        fs::remove_file(&path).unwrap();
    }

    /// 已公开目录的列与 manifest 字段：不加、不减、不改名
    #[test]
    fn the_published_format_of_hxmt_is_locked() {
        let dir = std::env::temp_dir().join(format!("blink_catalog_format_{}", std::process::id()));
        let month = dir.join("data/Insight-HXMT_HE/2024/10");
        fs::create_dir_all(&month).unwrap();
        let start = "2024-10-09T02:00:00.000000000Z";
        fs::write(month.join("20241009_signals.json"), format!("[{}]", signal(start, 1e-9))).unwrap();
        fs::write(month.join("20241009_hours.json"), hours("2024-10-09", 24)).unwrap();
        fs::write(month.join("20241009_vet.json"), format!("[{}]", vet(start, Some(0.1), false))).unwrap();
        let out = dir.join("cat");
        cmd_catalog_pipeline::<HxmtHe>(&dir.join("data"), &out, &HxmtHe::selection(), 7);
        let csv = fs::read_to_string(out.join("catalog.csv")).unwrap();
        assert_eq!(csv.lines().next().unwrap(), "cand_id,instrument,status,pending,start,stop,peak,duration_us,count,false_positive_per_year,longitude,latitude,altitude_km,solar_time,neighbors_10min,grb_z,grb_max_box_share,electron_beam,beam_p,det_share_max,n,n_acd,n_acd_multi,n_bg,n_acd_bg");
        let manifest: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(out.join("manifest.json")).unwrap()).unwrap();
        let keys = |v: &serde_json::Value| v.as_object().unwrap().keys().cloned().collect::<Vec<_>>().join(" ");
        assert_eq!(keys(&manifest["selection"]), "electron_beam_p electron_beam_top_share_reference grb_rule grb_same_burst_s max_false_positive_per_year missing_data_settle_days train_half_window_s train_threshold train_threshold_fixed");
        assert_eq!(keys(&manifest["counts"]), "catalog electron_beams final grb_removed grb_same_burst_removed pending pool provisional significant train_removed");
        assert_eq!(
            manifest["selection"]["grb_rule"],
            "Z > 5 in [-0.1, +0.3) s outside the candidate, largest box share < 0.6"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_selection_file_changes_only_the_fields_it_names() {
        use blink_svom_grm::types::SvomGrm;
        let path = std::env::temp_dir().join(format!("blink_selection_{}.json", std::process::id()));
        fs::write(&path, r#"{"max_false_positive_per_year": 1e-3, "train_threshold": {"fixed": 128}}"#).unwrap();
        let c = selection_config::<SvomGrm>(Some(&path), None, false);
        assert_eq!(c.max_false_positive_per_year, 1e-3);
        assert_eq!(c.train_threshold, TrainThreshold::Fixed(128));
        assert!(c.grb_veto);
        // 拼错的字段名要报错
        fs::write(&path, r#"{"max_fa": 1e-3}"#).unwrap();
        assert!(std::panic::catch_unwind(|| selection_config::<SvomGrm>(Some(&path), None, false)).is_err());
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_recently_missing_hour_keeps_its_neighbours_provisional() {
        let dir = std::env::temp_dir().join(format!("blink_catalog_settle_{}", std::process::id()));
        let month = dir.join("data/Insight-HXMT_HE/2024/10");
        fs::create_dir_all(&month).unwrap();
        fs::write(
            month.join("20241009_signals.json"),
            format!("[{}]", signal("2024-10-09T21:55:00.000000000Z", 1e-9)),
        )
        .unwrap();
        // 22 时缺数据，其余小时都搜过
        let mut hours: Vec<String> = (0..24)
            .map(|h| format!(r#"{{"hour": {h}, "status": "searched", "searched_seconds": 3600.0, "n_signals": 0}}"#))
            .collect();
        hours[22] = r#"{"hour": 22, "status": "excluded", "reason": "missing_data", "searched_seconds": 0.0, "n_signals": 0}"#.into();
        fs::write(
            month.join("20241009_hours.json"),
            format!(
                r#"{{"date": "2024-10-09", "instrument": "Insight-HXMT/HE", "searched_hours": 23, "excluded_hours": 1,
                    "searched_seconds": 82800.0, "excluded_by_reason": {{}}, "n_signals": 0, "hours": [{}]}}"#,
                hours.join(",")
            ),
        )
        .unwrap();
        fs::write(month.join("20241009_vet.json"), format!("[{}]", vet("2024-10-09T21:55:00.000000000Z", Some(0.1), false))).unwrap();
        let row = |settle: i64| {
            let out = dir.join(format!("out{settle}"));
            cmd_catalog_pipeline::<HxmtHe>(&dir.join("data"), &out, &HxmtHe::selection(), settle);
            fs::read_to_string(out.join("catalog.csv")).unwrap().lines().nth(1).unwrap().to_string()
        };
        // 宽限期还没过（按 10 万天算）：等数据
        assert!(row(100_000).contains(",provisional,neighbors_unsearched,"));
        // 宽限期已过：缺数据是定论
        assert!(row(7).contains(",final,,"));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_background_gap_settles_into_the_catalog() {
        let dir = std::env::temp_dir().join(format!("blink_catalog_gap_{}", std::process::id()));
        let month = dir.join("data/Insight-HXMT_HE/2024/10");
        fs::create_dir_all(&month).unwrap();
        fs::write(month.join("20241009_signals.json"), format!("[{}]", signal("2024-10-09T04:00:00.000000000Z", 1e-9))).unwrap();
        fs::write(month.join("20241009_hours.json"), hours("2024-10-09", 24)).unwrap();
        fs::write(month.join("20241009_vet.json"), format!("[{}]", vet("2024-10-09T04:00:00.000000000Z", None, false))).unwrap();
        let row = |settle: i64| {
            let out = dir.join(format!("out{settle}"));
            cmd_catalog_pipeline::<HxmtHe>(&dir.join("data"), &out, &HxmtHe::selection(), settle);
            fs::read_to_string(out.join("catalog.csv")).unwrap().lines().nth(1).unwrap().to_string()
        };
        // 宽限期内：缺口可能等来数据
        assert!(row(100_000).contains(",provisional,grb_background_gap,"));
        // 宽限期已过：入选，Z 空着
        let settled = row(7);
        assert!(settled.contains(",final,,"), "{settled}");
        assert!(settled.contains(",0,,0.300,"), "{settled}");
        fs::remove_dir_all(&dir).unwrap();
    }
}
