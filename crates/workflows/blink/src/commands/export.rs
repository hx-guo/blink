//! 网页数据导出（管线 S6）：目录 + 登记表 + vet 光变曲线 → 静态站读的 JSON。
//!
//! 网页不另算任何数，只读这里写出的文件（docs/tgf-pipeline-design.md 第 7 节）：
//!
//! ```text
//! <out>/index.json                各仪器的版本、条数、数据范围、活时间、是否公开
//! <out>/latest.json               最近的事件（首页）
//! <out>/names.json                编号 → 状态与各仪器的探测（含已撤销/合并）
//! <out>/names/<yymmddAA>.json     同上，单个编号（编号页只取这一个小文件）
//! <out>/<slug>/catalog.json       列式：每列一个数组
//! <out>/<slug>/catalog.csv        下载用，比 blink catalog 的多一列 name
//! <out>/<slug>/manifest.json      原样拷贝
//! <out>/<slug>/exposure.json      曝光（S5）：5° 经纬格、1° 纬度、半小时视太阳时的活时间（秒）
//! <out>/<slug>/events/<cand_id>.json  单事件：全部字段 + 光变曲线
//! ```
//!
//! `--public-only` 只导出登记表 `public_instruments.txt` 里的仪器（公开站）；不加则
//! 全部导出、未公开的仪器在 index 里标 `public: false`（内部站）。
//!
//! 光变曲线来自 `<data>/<slug>/YYYY/MM/YYYYMMDD_vet.json`；没复核过的事件只有元数据。

use crate::commands::vet::Vet;
use chrono::{DateTime, Utc};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

/// catalog.json 里转成数值的列，其余按字符串
const NUMERIC: &[&str] = &[
    "duration_us",
    "count",
    "false_positive_per_year",
    "longitude",
    "latitude",
    "altitude_km",
    "neighbors_10min",
    "grb_z",
    "grb_max_box_share",
    "electron_beam",
    "beam_p",
    "det_share_max",
    "n",
    "n_acd",
    "n_acd_multi",
    "n_bg",
    "n_acd_bg",
];

/// 仪器特有判据的列（`check_*`，见 `blink catalog`）都是数值
fn is_numeric(column: &str) -> bool {
    NUMERIC.contains(&column) || column.starts_with("check_")
}

fn read_csv(path: &Path) -> (Vec<String>, Vec<Vec<String>>) {
    let content =
        fs::read_to_string(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let mut lines = content.lines();
    let header = lines
        .next()
        .map(|h| h.split(',').map(str::to_string).collect())
        .unwrap_or_default();
    let rows = lines
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').map(str::to_string).collect())
        .collect();
    (header, rows)
}

fn cell(value: &str, numeric: bool) -> Value {
    if !numeric {
        return if value.is_empty() { Value::Null } else { Value::from(value) };
    }
    value
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .map(Value::from)
        .unwrap_or(Value::Null)
}

fn write_json(path: &Path, value: &Value) {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).expect("failed to create output directory");
    }
    fs::write(path, serde_json::to_string(value).expect("serialize json"))
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", path.display()));
}

/// 登记表：(仪器, start) → 编号，以及 names.csv 全表
struct Names {
    by_detection: HashMap<(String, String), String>,
    rows: Vec<BTreeMap<String, String>>,
    detections: Vec<BTreeMap<String, String>>,
    public: BTreeSet<String>,
}

fn read_names(registry: &Path) -> Names {
    let table = |file: &str| -> Vec<BTreeMap<String, String>> {
        let path = registry.join(file);
        if !path.exists() {
            return Vec::new();
        }
        let (header, rows) = read_csv(&path);
        rows.into_iter()
            .map(|r| header.iter().cloned().zip(r).collect())
            .collect()
    };
    let rows = table("names.csv");
    let detections = table("detections.csv");
    let by_detection = detections
        .iter()
        .map(|d| ((d["instrument"].clone(), d["start"].clone()), d["name"].clone()))
        .collect();
    let public = fs::read_to_string(registry.join("public_instruments.txt"))
        .unwrap_or_default()
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    Names {
        by_detection,
        rows,
        detections,
        public,
    }
}

/// 一天的 vet 记录，按 start 索引
fn read_vets(data: &Path, slug: &str, day: &str) -> HashMap<DateTime<Utc>, Vet> {
    let path = data
        .join(slug)
        .join(&day[..4])
        .join(&day[4..6])
        .join(format!("{day}_vet.json"));
    let Ok(content) = fs::read_to_string(&path) else {
        return HashMap::new();
    };
    let vets: Vec<Vet> = serde_json::from_str(&content)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
    vets.into_iter().map(|v| (v.start, v)).collect()
}

fn light_curve_json(vet: &Vet) -> Value {
    match &vet.light_curve {
        Some(lc) => {
            let mut value = json!({
            "peak": lc.peak,
            // [t_us, 探测器, 道址, ACD 位]：逐事例对象太占地方
            "columns": ["t_us", "det", "channel", "acd"],
            "events": lc.events.iter()
                .map(|e| json!([(e.t_us * 100.0).round() / 100.0, e.det, e.channel, e.acd]))
                .collect::<Vec<_>>(),
            "context_bin_s": lc.context_bin_s,
            "context_start_s": lc.context_start_s,
            "context": lc.context,
            });
            if !lc.particles.is_empty() {
                value["particle_columns"] = json!(["t_us", "unit", "channel"]);
                value["particles"] = lc
                    .particles
                    .iter()
                    .map(|p| json!([(p.t_us * 100.0).round() / 100.0, p.unit, p.channel]))
                    .collect();
            }
            value
        }
        None => Value::Null,
    }
}

/// 网页用的曝光：目录的 1° 地图并成 5° 格，另给纬度与视太阳时的边缘分布
const WEB_CELL_DEG: u16 = 5;

fn coarse_exposure(path: &Path) -> Option<Value> {
    let full: Value = serde_json::from_str(&fs::read_to_string(path).ok()?).expect("bad exposure.json");
    let cells = |kind: &str| -> Vec<(u16, u16, f64)> {
        full[kind]["cells"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|c| (c[0].as_u64().unwrap() as u16, c[1].as_u64().unwrap() as u16, c[2].as_f64().unwrap()))
                    .collect()
            })
            .unwrap_or_default()
    };
    let mut map: BTreeMap<(u16, u16), f64> = BTreeMap::new();
    let mut latitude = vec![0.0f64; 180];
    for (i, j, s) in cells("map") {
        *map.entry((i / WEB_CELL_DEG, j / WEB_CELL_DEG)).or_default() += s;
        latitude[i as usize] += s;
    }
    let mut lst = vec![0.0f64; 48];
    for (_, j, s) in cells("lst") {
        lst[j as usize] += s;
    }
    let round = |s: f64| (s * 10.0).round() / 10.0;
    Some(json!({
        "live_seconds": full["live_seconds"],
        "no_ephemeris_seconds": full["no_ephemeris_seconds"],
        "days_with_exposure": full["days_with_exposure"],
        "days": full["days"],
        "demo": full.get("demo").cloned().unwrap_or(Value::Bool(false)),
        "cell_deg": WEB_CELL_DEG,
        // [纬度下沿, 经度下沿（0..360）, 秒]
        "map": map.into_iter()
            .map(|((i, j), s)| json!([i as i32 * WEB_CELL_DEG as i32 - 90, j * WEB_CELL_DEG, round(s)]))
            .collect::<Vec<_>>(),
        // 下标 = ⌊lat + 90⌋
        "latitude": latitude.into_iter().map(round).collect::<Vec<_>>(),
        // 下标 = 半小时
        "lst": lst.into_iter().map(round).collect::<Vec<_>>(),
    }))
}

pub struct ExportArgs<'a> {
    pub catalogs: &'a [PathBuf],
    pub registry: &'a Path,
    pub data: &'a Path,
    pub out: &'a Path,
    pub public_only: bool,
    pub latest: usize,
}

pub fn cmd_export(args: &ExportArgs) {
    let names = read_names(args.registry);
    let mut instruments = Vec::new();
    let mut latest: Vec<Value> = Vec::new();
    // 编号 → 各仪器探测对应的 cand_id，供编号页找事件文件
    let mut cand_of: HashMap<(String, String), String> = HashMap::new();
    let mut exported: BTreeSet<String> = BTreeSet::new();

    for dir in args.catalogs {
        let manifest: Value = serde_json::from_str(
            &fs::read_to_string(dir.join("manifest.json"))
                .unwrap_or_else(|e| panic!("{}: no manifest.json: {e}", dir.display())),
        )
        .expect("bad manifest.json");
        let instrument = manifest["instrument"].as_str().expect("manifest.instrument").to_string();
        let slug = manifest["slug"].as_str().expect("manifest.slug").to_string();
        let public = names.public.contains(&instrument);
        if args.public_only && !public {
            eprintln!("export: skip {instrument} (not public)");
            continue;
        }
        exported.insert(instrument.clone());
        let out = args.out.join(&slug);
        let (header, rows) = read_csv(&dir.join("catalog.csv"));
        let col = |name: &str| {
            header
                .iter()
                .position(|h| h == name)
                .unwrap_or_else(|| panic!("catalog.csv has no `{name}` column"))
        };
        let (i_id, i_start, i_status) = (col("cand_id"), col("start"), col("status"));
        let name_of = |row: &[String]| {
            names
                .by_detection
                .get(&(instrument.clone(), row[i_start].clone()))
                .cloned()
        };

        // 列式 catalog.json，多一列 name
        let mut columns: Map<String, Value> = Map::new();
        columns.insert(
            "name".into(),
            rows.iter().map(|r| name_of(r).map(Value::from).unwrap_or(Value::Null)).collect(),
        );
        for (j, h) in header.iter().enumerate() {
            if h == "instrument" {
                continue;
            }
            let numeric = is_numeric(h);
            columns.insert(h.clone(), rows.iter().map(|r| cell(&r[j], numeric)).collect());
        }
        write_json(
            &out.join("catalog.json"),
            &json!({ "instrument": instrument, "slug": slug, "n": rows.len(), "columns": columns }),
        );

        let mut csv = format!("name,{}\n", header.join(","));
        for r in &rows {
            csv.push_str(&format!("{},{}\n", name_of(r).unwrap_or_default(), r.join(",")));
        }
        fs::write(out.join("catalog.csv"), csv).expect("failed to write catalog.csv");
        write_json(&out.join("manifest.json"), &manifest);
        if let Some(exposure) = coarse_exposure(&dir.join("exposure.json")) {
            write_json(&out.join("exposure.json"), &exposure);
        }

        // 单事件文件：按天读 vet
        let mut by_day: BTreeMap<String, Vec<&Vec<String>>> = BTreeMap::new();
        for r in &rows {
            let day: String = r[i_start].chars().filter(char::is_ascii_digit).take(8).collect();
            by_day.entry(day).or_default().push(r);
        }
        let mut n_lc = 0usize;
        for (day, day_rows) in by_day {
            let vets = read_vets(args.data, &slug, &day);
            for r in day_rows {
                let mut fields: Map<String, Value> = Map::new();
                fields.insert("instrument".into(), Value::from(instrument.clone()));
                fields.insert("slug".into(), Value::from(slug.clone()));
                fields.insert("name".into(), name_of(r).map(Value::from).unwrap_or(Value::Null));
                for (j, h) in header.iter().enumerate() {
                    if h != "instrument" {
                        fields.insert(h.clone(), cell(&r[j], is_numeric(h)));
                    }
                }
                let start: Option<DateTime<Utc>> = r[i_start].parse().ok();
                let lc = start
                    .and_then(|s| vets.get(&s))
                    .map(light_curve_json)
                    .unwrap_or(Value::Null);
                n_lc += !lc.is_null() as usize;
                fields.insert("light_curve".into(), lc);
                write_json(&out.join("events").join(format!("{}.json", r[i_id])), &Value::Object(fields));
                if let Some(name) = name_of(r) {
                    cand_of.insert((name, instrument.clone()), r[i_id].clone());
                }
            }
        }

        // 最近事件候选
        let pick = |name: &str| header.iter().position(|h| h == name);
        for r in &rows {
            let get = |c: &str| pick(c).map(|j| r[j].clone()).unwrap_or_default();
            latest.push(json!({
                "name": name_of(r),
                "cand_id": r[i_id],
                "instrument": instrument,
                "slug": slug,
                "status": r[i_status],
                "peak": get("peak"),
                "longitude": cell(&get("longitude"), true),
                "latitude": cell(&get("latitude"), true),
                "false_positive_per_year": cell(&get("false_positive_per_year"), true),
                "count": cell(&get("count"), true),
                "duration_us": cell(&get("duration_us"), true),
            }));
        }

        let counts = &manifest["counts"];
        let n_final = rows.iter().filter(|r| r[i_status] == "final").count();
        instruments.push(json!({
            "instrument": instrument,
            "slug": slug,
            "public": public,
            "n_events": rows.len(),
            "n_final": n_final,
            "n_named": rows.iter().filter(|r| name_of(r).is_some()).count(),
            "electron_beams": counts["electron_beams"],
            "first_day": manifest["data"]["first_day"],
            "last_day": manifest["data"]["last_day"],
            "searched_seconds": manifest["data"]["searched_seconds"],
            "generated_at": manifest["generated_at"],
            "blink_git": manifest["blink_git"],
            // 演示数据（web/scripts/make_demo_data.py）带这个标记，网页据此挂横幅
            "demo": manifest.get("demo").cloned().unwrap_or(Value::Bool(false)),
        }));
        eprintln!(
            "export {instrument}: {} events ({n_final} final), {n_lc} with light curves -> {}",
            rows.len(),
            out.display()
        );
    }

    // 编号表：只含已导出仪器的探测；编号本身（含撤销/合并）全部保留
    let mut names_json: Vec<Value> = Vec::new();
    for n in &names.rows {
        let detections: Vec<Value> = names
            .detections
            .iter()
            .filter(|d| d["name"] == n["name"] && exported.contains(&d["instrument"]))
            .map(|d| {
                json!({
                    "instrument": d["instrument"],
                    "slug": d["instrument"].replace('/', "_"),
                    "cand_id": cand_of.get(&(n["name"].clone(), d["instrument"].clone())),
                    "start": d["start"],
                    "peak": d["peak"],
                    "longitude": cell(&d["longitude"], true),
                    "latitude": cell(&d["latitude"], true),
                })
            })
            .collect();
        if detections.is_empty() && n["status"] == "active" {
            continue;
        }
        // 公开导出：只有未导出的仪器看到过的编号，撤销或合并了也不能露出名字和时刻
        let elsewhere = names.detections.iter().any(|d| d["name"] == n["name"]);
        if args.public_only && detections.is_empty() && elsewhere {
            continue;
        }
        names_json.push(json!({
            "name": n["name"],
            "peak_utc": n["peak_utc"],
            "assigned_at": n["assigned_at"],
            "status": n["status"],
            "status_reason": n["status_reason"],
            "merged_into": n["merged_into"],
            "detections": detections,
        }));
    }
    for entry in &names_json {
        let name = entry["name"].as_str().expect("name");
        write_json(&args.out.join("names").join(format!("{name}.json")), entry);
    }
    write_json(&args.out.join("names.json"), &Value::from(names_json.clone()));

    latest.sort_by(|a, b| b["peak"].as_str().cmp(&a["peak"].as_str()));
    latest.truncate(args.latest);
    write_json(&args.out.join("latest.json"), &Value::from(latest));

    write_json(
        &args.out.join("index.json"),
        &json!({
            "generated_at": Utc::now(),
            "public_only": args.public_only,
            "n_names": names_json.len(),
            "instruments": instruments,
        }),
    );
    eprintln!(
        "export: {} instruments, {} names -> {}",
        instruments.len(),
        names_json.len(),
        args.out.display()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const HXMT: &str = "Insight-HXMT/HE";
    const PRIVATE: [&str; 3] = ["Fermi/GBM", "SVOM/GRM", "GECAM-B"];

    fn catalog(root: &Path, instrument: &str, start: &str) -> PathBuf {
        let slug = instrument.replace('/', "_");
        let dir = root.join("catalogs").join(&slug);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("manifest.json"),
            json!({"instrument": instrument, "slug": slug, "counts": {"electron_beams": 0},
                   "data": {"first_day": "2026-10-21", "last_day": "2026-10-21", "searched_seconds": 1.0},
                   "generated_at": "t", "blink_git": "g"})
            .to_string(),
        )
        .unwrap();
        fs::write(
            dir.join("catalog.csv"),
            format!(
                "cand_id,instrument,status,start,stop,peak,count,longitude,latitude\n\
                 {slug}-x,{instrument},final,{start},{start},{start},20,1.0,2.0\n"
            ),
        )
        .unwrap();
        dir
    }

    fn all_text(dir: &Path) -> String {
        let mut text = String::new();
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            text.push_str(&format!("{}\n", path.display()));
            if path.is_dir() {
                text.push_str(&all_text(&path));
            } else {
                text.push_str(&fs::read_to_string(&path).unwrap());
            }
        }
        text
    }

    /// 公开站只有登记表名单里的仪器：别的仪器的名字、目录名、事件时刻，在公开导出的任何
    /// 文件名和内容里都不能出现；同一批目录不加 `--public-only` 时全部导出。
    #[test]
    fn the_public_export_never_mentions_a_private_instrument() {
        let root = std::env::temp_dir().join(format!("blink_export_public_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let registry = root.join("registry");
        fs::create_dir_all(&registry).unwrap();
        fs::write(registry.join("public_instruments.txt"), format!("{HXMT}\n")).unwrap();
        let time = |k: usize| format!("2026-10-21T0{k}:00:00Z");
        let mut catalogs = vec![catalog(&root, HXMT, &time(0))];
        catalogs.extend(PRIVATE.iter().enumerate().map(|(k, i)| catalog(&root, i, &time(k + 1))));
        // AA 是 HXMT 与 GBM 共同探测；AB..AD 只有内部仪器看到过，状态各不相同
        let mut names = String::from("name,peak_utc,assigned_at,assigned_by,status,status_reason,merged_into,status_changed_at\n");
        let mut detections = String::from("name,instrument,start,stop,peak,longitude,latitude\n");
        for (name, k, status) in [("261021AA", 0, "active"), ("261021AB", 1, "active"), ("261021AC", 2, "retracted"), ("261021AD", 3, "merged")] {
            names.push_str(&format!("{name},{},a,b,{status},,,\n", time(k)));
        }
        for (name, instrument, k) in [
            ("261021AA", HXMT, 0),
            ("261021AA", PRIVATE[0], 5),
            ("261021AB", PRIVATE[0], 1),
            ("261021AC", PRIVATE[1], 2),
            ("261021AD", PRIVATE[2], 3),
        ] {
            detections.push_str(&format!("{name},{instrument},{0},{0},{0},1.0,2.0\n", time(k)));
        }
        fs::write(registry.join("names.csv"), names).unwrap();
        fs::write(registry.join("detections.csv"), detections).unwrap();

        let run = |public_only: bool| {
            let out = root.join(if public_only { "public" } else { "internal" });
            cmd_export(&ExportArgs {
                catalogs: &catalogs,
                registry: &registry,
                data: &root.join("data"),
                out: &out,
                public_only,
                latest: 20,
            });
            all_text(&out)
        };
        let public = run(true);
        assert!(public.contains(HXMT) && public.contains("261021AA"));
        for secret in ["Fermi", "GBM", "SVOM", "GRM", "GECAM", "GRID", "261021AB", "261021AC", "261021AD"] {
            assert!(!public.contains(secret), "{secret} leaked into the public export");
        }
        for k in [1, 2, 3, 5] {
            assert!(!public.contains(&time(k)), "the time of a private event leaked");
        }
        let internal = run(false);
        for instrument in PRIVATE {
            assert!(internal.contains(instrument));
        }
        let index: Value =
            serde_json::from_str(&fs::read_to_string(root.join("internal/index.json")).unwrap()).unwrap();
        let public_flags: Vec<bool> =
            index["instruments"].as_array().unwrap().iter().map(|i| i["public"].as_bool().unwrap()).collect();
        assert_eq!(public_flags, vec![true, false, false, false]);
        fs::remove_dir_all(&root).unwrap();
    }
}
