mod cli;
mod commands;
mod util;

use clap::Parser;

use cli::{Cli, DumpCommands, Instrument, SatCommands, TopCommands};
use commands::compare::cmd_compare;
use commands::detect::cmd_detect;
use commands::dump::{
    cmd_dump_check_offset, cmd_dump_diag, cmd_dump_events, cmd_dump_hist, cmd_dump_packets,
    cmd_dump_ptime, cmd_dump_times,
};
use commands::extract::{cmd_extract_1b, cmd_extract_1k};
use commands::inject::cmd_inject;
use commands::reconstruct::cmd_reconstruct;
use commands::report::cmd_report;
use util::{filter_boxes, load_boxes, parse_epoch, warn_if_window_crosses_hour};

/// 按 `--instrument` 选类型：`dispatch!(instrument, T => expr)`。新仪器只在这里登记一次。
macro_rules! dispatch {
    ($instrument:expr, $t:ident => $body:expr) => {
        match $instrument {
            Instrument::HxmtHe => { type $t = blink_hxmt_he::types::HxmtHe; $body }
            Instrument::SvomGrm => { type $t = blink_svom_grm::types::SvomGrm; $body }
            Instrument::FermiGbm => { type $t = blink_fermi_gbm::types::FermiGbm; $body }
            Instrument::Grid02 => { type $t = blink_grid::types::Grid02; $body }
            Instrument::Grid03b => { type $t = blink_grid::types::Grid03B; $body }
            Instrument::Grid04 => { type $t = blink_grid::types::Grid04; $body }
            Instrument::Grid07 => { type $t = blink_grid::types::Grid07; $body }
            Instrument::GecamA => { type $t = blink_gecam::types::GecamA; $body }
            Instrument::GecamB => { type $t = blink_gecam::types::GecamB; $body }
            Instrument::GecamC => { type $t = blink_gecam::types::GecamC; $body }
        }
    };
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        TopCommands::Sat { command } => match command {
            SatCommands::Report(args) => {
                cmd_report(&args).expect("report failed");
            }
            SatCommands::Detect(args) => {
                let epoch = args.window.epoch();
                let met = args.window.trigger_met();
                warn_if_window_crosses_hour(met, args.window.before, args.window.after, epoch);
                eprintln!("Loading 1B files for {}...", epoch.format("%Y-%m-%dT%H"));
                let boxes = load_boxes(epoch);
                let filtered = filter_boxes(&boxes, &args.window.box_filter);
                cmd_detect(&filtered, Some(args.window.met_min()), Some(args.window.met_max()));
            }
            SatCommands::Reconstruct(args) => {
                let epoch = args.window.epoch();
                let met = args.window.trigger_met();
                warn_if_window_crosses_hour(met, args.window.before, args.window.after, epoch);
                eprintln!("Loading 1B files for {}...", epoch.format("%Y-%m-%dT%H"));
                let boxes = load_boxes(epoch);
                let filter_box = args.window.box_filter.clone();
                cmd_reconstruct(&args, &boxes, &filter_box);
            }
            SatCommands::Inject(args) => {
                let epoch = args.window.epoch();
                let met = args.window.trigger_met();
                warn_if_window_crosses_hour(met, args.window.before, args.window.after, epoch);
                eprintln!("Loading 1B files for {}...", epoch.format("%Y-%m-%dT%H"));
                let boxes = load_boxes(epoch);
                cmd_inject(&args, &boxes);
            }
            SatCommands::Extract(args) => {
                let epoch = args.window.epoch();
                let met = args.window.trigger_met();
                warn_if_window_crosses_hour(met, args.window.before, args.window.after, epoch);
                match args.source.as_str() {
                    "1b" => {
                        eprintln!("Loading 1B files for {}...", epoch.format("%Y-%m-%dT%H"));
                        let boxes = load_boxes(epoch);
                        let filtered = filter_boxes(&boxes, &args.window.box_filter);
                        cmd_extract_1b(&filtered, args.window.met_min(), args.window.met_max());
                    }
                    "1k" => {
                        cmd_extract_1k(epoch, &args.window.box_filter,
                                       args.window.met_min(), args.window.met_max());
                    }
                    other => {
                        eprintln!("error: --source must be '1b' or '1k', got '{}'", other);
                        std::process::exit(2);
                    }
                }
            }
            SatCommands::Compare(args) => {
                let epoch = args.window.epoch();
                let met = args.window.trigger_met();
                warn_if_window_crosses_hour(met, args.window.before, args.window.after, epoch);
                eprintln!("Loading 1B files for {}...", epoch.format("%Y-%m-%dT%H"));
                let boxes = load_boxes(epoch);
                let filter_box = args.window.box_filter.clone();
                cmd_compare(&args, &boxes, epoch, &filter_box);
            }
            SatCommands::Scan(args) => {
                let epoch = parse_epoch(&args.epoch);
                eprintln!("Loading 1B files for {}...", epoch.format("%Y-%m-%dT%H"));
                let boxes = load_boxes(epoch);
                let filtered = filter_boxes(&boxes, &args.box_filter);
                cmd_detect(&filtered, None, None);
            }
            SatCommands::Dump { sub } => match sub {
                DumpCommands::Times(a) => {
                    let epoch = parse_epoch(&a.epoch);
                    let boxes = load_boxes(epoch);
                    let filtered = filter_boxes(&boxes, &a.box_filter);
                    cmd_dump_times(&a, &filtered);
                }
                DumpCommands::Packets(a) => {
                    let epoch = parse_epoch(&a.epoch);
                    let boxes = load_boxes(epoch);
                    let filtered = filter_boxes(&boxes, &a.box_filter);
                    cmd_dump_packets(&a, &filtered, &boxes);
                }
                DumpCommands::Events(a) => {
                    let epoch = parse_epoch(&a.epoch);
                    let boxes = load_boxes(epoch);
                    let filtered = filter_boxes(&boxes, &a.box_filter);
                    cmd_dump_events(&a, &filtered);
                }
                DumpCommands::Hist(a) => {
                    let epoch = parse_epoch(&a.window.epoch);
                    let boxes = load_boxes(epoch);
                    let filtered = filter_boxes(&boxes, &a.window.box_filter);
                    cmd_dump_hist(&a, &filtered);
                }
                DumpCommands::Diag(a) => {
                    let epoch = parse_epoch(&a.epoch);
                    let boxes = load_boxes(epoch);
                    let filtered = filter_boxes(&boxes, &a.box_filter);
                    cmd_dump_diag(&a, &filtered);
                }
                DumpCommands::Ptime(a) => {
                    let epoch = parse_epoch(&a.epoch);
                    let boxes = load_boxes(epoch);
                    let filtered = filter_boxes(&boxes, &a.box_filter);
                    cmd_dump_ptime(&a.epoch, a.pkt_min, a.pkt_max, &filtered);
                }
                DumpCommands::CheckOffset(a) => {
                    let epoch = parse_epoch(&a.epoch);
                    let boxes = load_boxes(epoch);
                    let filtered = filter_boxes(&boxes, &a.box_filter);
                    cmd_dump_check_offset(&a.epoch, a.pkt_min, a.pkt_max, &filtered);
                }
            },
        },
        TopCommands::Search {
            from,
            to,
            workers,
            worker,
            instrument,
        } => {
            let start = chrono::NaiveDate::parse_from_str(&from, "%Y-%m-%d")
                .unwrap_or_else(|e| panic!("invalid --from date '{from}': {e}"));
            let end = chrono::NaiveDate::parse_from_str(&to, "%Y-%m-%d")
                .unwrap_or_else(|e| panic!("invalid --to date '{to}': {e}"));
            assert!(workers >= 1, "--workers must be >= 1");
            assert!(
                worker < workers,
                "--worker {worker} out of range [0, {workers})"
            );
            eprintln!(
                "TGF search {start} .. {end}  (worker {worker}/{workers}, {instrument:?})",
            );
            dispatch!(instrument, I => blink_search::search_range::<I>(start, end, workers, worker))
        }
        TopCommands::Wwlln {
            instrument,
            window_ms,
        } => dispatch!(instrument, I => blink_wwlln::run::<I>(window_ms)),
        TopCommands::AcdAudit { list, out, scint } => {
            commands::acd_audit::cmd_acd_audit(&list, &out, &scint);
        }
        TopCommands::Exposure {
            from,
            to,
            force,
            workers,
            worker,
            instrument,
        } => {
            let parse = |s: &str| {
                chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d")
                    .unwrap_or_else(|e| panic!("invalid date '{s}': {e}"))
            };
            let (from, to) = (parse(&from), parse(&to));
            assert!(workers >= 1 && worker < workers, "--worker out of range");
            use blink_search::exposure::exposure_range;
            dispatch!(instrument, I => exposure_range::<I>(from, to, workers, worker, force))
        }
        TopCommands::Vet {
            from,
            to,
            list,
            out,
            max_fa,
            force,
            workers,
            worker,
            instrument,
        } => {
            if let Some(list) = list {
                assert!(
                    instrument == Instrument::HxmtHe,
                    "vet --list: only hxmt-he, got {instrument:?}"
                );
                let out = out.expect("--list requires -o");
                commands::vet::cmd_vet_list(&list, &out);
            } else {
                let parse = |s: &str| {
                    chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d")
                        .unwrap_or_else(|e| panic!("invalid date '{s}': {e}"))
                };
                let (from, to) = (parse(&from.unwrap()), parse(&to.unwrap()));
                assert!(workers >= 1 && worker < workers, "--worker out of range");
                use commands::vet::cmd_vet_days;
                dispatch!(instrument, I => {
                    use blink_algorithms::vet::VetSource as _;
                    let max_fa = max_fa.unwrap_or(I::selection().max_false_positive_per_year);
                    cmd_vet_days::<I>(from, to, workers, worker, max_fa, force)
                })
            }
        }
        TopCommands::Export {
            catalogs,
            registry,
            data,
            out,
            public_only,
            latest,
        } => commands::export::cmd_export(&commands::export::ExportArgs {
            catalogs: &catalogs,
            registry: &registry,
            data: &data,
            out: &out,
            public_only,
            latest,
        }),
        TopCommands::Name {
            catalog,
            registry,
            version,
            apply,
            apply_new_only,
            allow_dirty,
        } => {
            let writes = apply || apply_new_only;
            // 编号永久记下分配它的代码版本；带未提交改动的构建无法复现
            let build = env!("BLINK_GIT");
            assert!(
                !writes || allow_dirty || !(build.ends_with("-dirty") || build == "unknown"),
                "name --apply from build {build}: commit first, or pass --allow-dirty"
            );
            use commands::name::Apply;
            let mode = match (apply, apply_new_only) {
                (true, _) => Apply::All,
                (_, true) => Apply::NewOnly,
                _ => Apply::DryRun,
            };
            if commands::name::cmd_name(&catalog, &registry, &version, mode) {
                // 有撤销/合并/恢复待人工确认：调度脚本据此报警
                std::process::exit(3);
            }
        }
        TopCommands::Catalog {
            input,
            out,
            out_dir,
            data,
            train_threshold,
            train_threshold_from_pool,
            selection,
            settle_days,
            instrument,
        } => match (out, out_dir) {
            (Some(out), _) => commands::catalog::cmd_catalog(&input, &out),
            (None, Some(dir)) => {
                use commands::catalog_pipeline::{cmd_catalog_pipeline, selection_config};
                dispatch!(instrument, I => {
                    let config = selection_config::<I>(
                        selection.as_deref(),
                        train_threshold,
                        train_threshold_from_pool,
                    );
                    cmd_catalog_pipeline::<I>(&data, &dir, &config, settle_days)
                })
            }
            (None, None) => unreachable!("clap requires -o or --out-dir"),
        },
    }
}
