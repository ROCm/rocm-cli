// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `cargo xtask vllm-route-check`: check that vLLM has an install route for the
//! SDKs an unpinned install picks.
//!
//! It runs `rocm install sdk --channel C --family F --dry-run` for the release and
//! the nightly channel on each Instinct arch (the targets whose default engine is
//! vLLM) and reports a finding when the ROCm SDK version the plan selects has
//! neither a discovery row nor a static pin in the vLLM engine's tables. Without a
//! route, `rocm engines install vllm` refuses the runtime, and every vLLM-default
//! GPU lane runs no scenarios on it (the nightly queue lanes did exactly that on
//! the 10.3.0a nightly SDKs).
//!
//! The tables are read from the engine's own source, above each file's test module so a
//! test fixture cannot count as a route, so this cannot drift from them, and the row
//! matching is the engine's: a version is read by `rocm_release_triple`, as the engine
//! reads it, a discovery row matches on `major.minor`, a static pin on
//! `major.minor.patch`, both ignoring any `aYYYYMMDD` suffix. It is stricter than the
//! engine in one place on purpose: a
//! version with no row whose major has no discovery row makes the engine fall
//! back to the default static pin (a ROCm 7.2.3 vLLM wheel) rather than refuse,
//! and this reports that too, because that wheel is not built for the SDK.
//! Nothing is installed and no GPU is needed.
//!
//! It resolves the live indexes, so it can report a gap with no change in the pull
//! request: an index that moved on to an SDK the vLLM engine has no install route
//! for. A finding exits 1 and the workflow that runs it
//! (`.github/workflows/vllm-route-check.yml`) turns that into a warning, for that
//! reason. Add the missing row, or wait for wheels to add it for. A check that
//! could not run (a dry run that times out, fails or prints no usable version, an
//! unreadable table, a missing `rocm`) exits 2, which fails the job. Findings are
//! printed as GitHub annotations on standard output.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use anyhow::{Context, Result};
use regex::Regex;
use rocm_core::rocm_install::rocm_release_triple;

use crate::paths;
use crate::sdk_dry_run::{self, DRY_RUN_TIMEOUT, DryRun, ExitWith};

/// The engine's discovery table, relative to the workspace root.
const DISCOVER_FILE: &str = "engines/vllm/src/discover_builds.rs";

/// The engine's static pin table, relative to the workspace root.
const STATIC_FILE: &str = "engines/vllm/src/wheel_builds.rs";

/// The channels probed by default.
const CHANNELS: [&str; 2] = ["release", "nightly"];

/// The next-layout Instinct arches. Not every vLLM-default arch is here (see
/// `crates/rocm-core/src/host_gpu/engine_default.rs`): add one by hand, or it is
/// never probed. Exact arches, because the next layout selects its device payload
/// by arch and refuses a grouped family. gfx942 is MI300X/MI325X, gfx950 is
/// MI350/MI355.
const FAMILIES: [&str; 2] = ["gfx942", "gfx950"];

/// The ROCm SDK lines the vLLM engine installs for.
#[derive(Debug, PartialEq, Eq)]
struct Routes {
    /// `(major, minor)` lines with a discovery row.
    discover: BTreeSet<(u64, u64)>,
    /// `(major, minor, patch)` releases with a static pin.
    static_pins: BTreeSet<(u64, u64, u64)>,
}

/// The `major.minor.patch` triples of every `rocm_sdk_version: "..."` literal in
/// `text` above its test module, so a test fixture cannot count as a route.
fn sdk_versions(text: &str) -> Vec<(u64, u64, u64)> {
    #[expect(
        clippy::expect_used,
        reason = "a literal pattern; `the_tables_are_read_above_the_test_module_only` compiles it on every test run"
    )]
    static LITERAL: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r#"rocm_sdk_version:\s*"(\d+)\.(\d+)\.(\d+)""#).expect("static pattern")
    });
    let production = text.split("#[cfg(test)]").next().unwrap_or(text);
    LITERAL
        .captures_iter(production)
        .filter_map(|caps| {
            Some((
                caps[1].parse().ok()?,
                caps[2].parse().ok()?,
                caps[3].parse().ok()?,
            ))
        })
        .collect()
}

/// The ROCm SDK lines the vLLM engine installs for, from its two tables:
/// `discover` holds `(major, minor)` lines and `static` holds
/// `(major, minor, patch)` releases.
fn read_routes(discover_text: &str, static_text: &str) -> Result<Routes, String> {
    let discover: BTreeSet<(u64, u64)> = sdk_versions(discover_text)
        .into_iter()
        .map(|(major, minor, _)| (major, minor))
        .collect();
    let static_pins: BTreeSet<(u64, u64, u64)> = sdk_versions(static_text).into_iter().collect();
    if discover.is_empty() || static_pins.is_empty() {
        return Err(
            "could not read the vLLM build tables; VLLM_ROCM_DISCOVER_BUILD_TABLE or \
                    VLLM_ROCM_BUILD_TABLE was renamed or moved"
                .to_string(),
        );
    }
    Ok(Routes {
        discover,
        static_pins,
    })
}

/// Why vLLM has no install route for `version`; `None` when it has one. The
/// version is read by `rocm_core::rocm_install::rocm_release_triple`, the same
/// function the engine's `rocm_sdk_version_matches` in
/// `engines/vllm/src/wheel_builds.rs` matches a recorded SDK version to its
/// static row with.
fn route_problem(version: &str, routes: &Routes) -> Option<String> {
    let Some((major, minor, patch)) = rocm_release_triple(version) else {
        return Some(format!(
            "selected version '{version}' is not a ROCm release version"
        ));
    };
    if routes.discover.contains(&(major, minor))
        || routes.static_pins.contains(&(major, minor, patch))
    {
        return None;
    }
    let outcome = if routes
        .discover
        .iter()
        .any(|(line_major, _)| *line_major == major)
    {
        "`rocm engines install vllm` refuses that runtime"
    } else {
        "`rocm engines install vllm` would fall back to the default static pin, a wheel built \
         for another ROCm"
    };
    Some(format!(
        "vLLM has no install route for ROCm SDK {version}: no discovery row for {major}.{minor} \
         and no static pin for {major}.{minor}.{patch}, so {outcome}"
    ))
}

/// The `selected_rocm_version` line of a dry-run plan: the first whose value is
/// one word.
fn selected_version(plan: &str) -> Option<String> {
    sdk_dry_run::plan_lines(plan)
        .into_iter()
        .find(|(key, value)| key == "selected_rocm_version" && !value.contains(char::is_whitespace))
        .map(|(_, value)| value)
}

/// What probing one channel and family found.
#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    /// The selected SDK has a vLLM build: the line saying so.
    HasBuild(String),
    /// The selected SDK has no route: the finding.
    NoRoute(String),
}

/// Judge one channel and family's dry run. Only a real "no vLLM route" is a
/// [`Verdict`]; a dry run that timed out, failed, could not start or printed no
/// usable version means the check itself broke, which is no verdict on routing,
/// so it is an error (exit 2 at the top).
fn judge(channel: &str, family: &str, dry_run: DryRun, routes: &Routes) -> Result<Verdict, String> {
    let label = format!("{channel}/{family}");
    let plan = dry_run.into_plan(&label)?;
    let Some(version) = selected_version(&plan) else {
        return Err(format!(
            "{label}: the plan has no selected_rocm_version line"
        ));
    };
    if rocm_release_triple(&version).is_none() {
        return Err(format!(
            "{label}: unparseable selected_rocm_version '{version}'"
        ));
    }
    Ok(match route_problem(&version, routes) {
        Some(problem) => Verdict::NoRoute(format!("{label}: {problem}")),
        None => Verdict::HasBuild(format!("{label}: ROCm SDK {version} has a vLLM build")),
    })
}

/// Everything a run takes from outside this module, so a test supplies each.
struct Env<'a> {
    dry_run: &'a dyn Fn(&Path, &str, &str) -> DryRun,
    print: &'a mut dyn FnMut(&str),
}

/// The dry run of one channel and family.
fn dry_run_for(rocm: &Path, channel: &str, family: &str) -> DryRun {
    sdk_dry_run::run(rocm, channel, family, DRY_RUN_TIMEOUT)
}

/// Probe each channel and family and print what was found; the error is the exit
/// status: 1 when any selected SDK has no route, 2 when the check could not run.
fn run_with(
    rocm: &Path,
    tables: (&Path, &Path),
    channels: &[String],
    families: &[String],
    env: &mut Env<'_>,
) -> Result<()> {
    let routes = match read_tables(tables.0, tables.1) {
        Ok(routes) => routes,
        Err(message) => {
            (env.print)(&format!("::error::{message}"));
            return Err(ExitWith(2).into());
        }
    };
    let mut any_finding = false;
    for channel in channels {
        for family in families {
            match judge(
                channel,
                family,
                (env.dry_run)(rocm, channel, family),
                &routes,
            ) {
                Ok(Verdict::HasBuild(line)) => (env.print)(&line),
                Ok(Verdict::NoRoute(finding)) => {
                    (env.print)(&format!("::warning::{finding}"));
                    any_finding = true;
                }
                Err(message) => {
                    (env.print)(&format!("::error::{message}"));
                    return Err(ExitWith(2).into());
                }
            }
        }
    }
    if any_finding {
        return Err(ExitWith(1).into());
    }
    Ok(())
}

/// The routes in the two table files.
fn read_tables(discover_file: &Path, static_file: &Path) -> Result<Routes, String> {
    let read = |path: &Path| fs::read_to_string(path).with_context(|| path.display().to_string());
    let (discover, static_text) = match (read(discover_file), read(static_file)) {
        (Ok(discover), Ok(static_text)) => (discover, static_text),
        (Err(error), _) | (_, Err(error)) => {
            return Err(format!("cannot read the engine's build tables: {error:#}"));
        }
    };
    read_routes(&discover, &static_text)
}

pub(crate) fn run(
    rocm: &Path,
    discover_file: Option<&Path>,
    static_file: Option<&Path>,
    channels: &[String],
    families: &[String],
) -> Result<()> {
    let workspace = paths::workspace_root()?;
    let discover_file =
        discover_file.map_or_else(|| workspace.join(DISCOVER_FILE), Path::to_path_buf);
    let static_file = static_file.map_or_else(|| workspace.join(STATIC_FILE), Path::to_path_buf);
    let or_default = |given: &[String], default: &[&str]| {
        if given.is_empty() {
            default.iter().map(ToString::to_string).collect()
        } else {
            given.to_vec()
        }
    };
    run_with(
        rocm,
        (&discover_file, &static_file),
        &or_default(channels, &CHANNELS),
        &or_default(families, &FAMILIES),
        &mut Env {
            dry_run: &dry_run_for,
            print: &mut |line| println!("{line}"),
        },
    )
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::path::PathBuf;
    use std::time::Duration;

    use super::*;
    use crate::sdk_dry_run::test_support::{Fake, fake_rocm};

    const SAMPLE_DISCOVER: &str = r#"
    VllmRocmDiscoverBuild {
        rocm_sdk_version: "10.0.0",
    },
    VllmRocmDiscoverBuild {
        rocm_sdk_version: "10.1.0",
    },
#[cfg(test)]
        rocm_sdk_version: "10.9.0",
"#;
    const SAMPLE_STATIC: &str = r#"
const VLLM_ROCM_BUILD_TABLE: &[VllmRocmBuild] = &[VllmRocmBuild {
    rocm_sdk_version: "7.2.3",
}];
"#;

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("xtask crate has a parent directory")
            .to_path_buf()
    }

    fn routes() -> Routes {
        read_routes(SAMPLE_DISCOVER, SAMPLE_STATIC).expect("the sample tables parse")
    }

    /// The text of the engine's discovery table and static pin table, as the
    /// check reads them in a real run.
    fn real_tables() -> (String, String) {
        let real = |file: &str| {
            fs::read_to_string(repo_root().join(file)).expect("read the engine's table")
        };
        (real(DISCOVER_FILE), real(STATIC_FILE))
    }

    fn problem(version: &str) -> Option<String> {
        route_problem(version, &routes())
    }

    #[test]
    fn the_tables_are_read_above_the_test_module_only() {
        assert_eq!(
            routes(),
            Routes {
                discover: BTreeSet::from([(10, 0), (10, 1)]),
                static_pins: BTreeSet::from([(7, 2, 3)]),
            }
        );
        // The real tables still hold literals this reads, or every run would
        // end with exit 2.
        let (discover, static_text) = real_tables();
        let real = read_routes(&discover, &static_text)
            .expect("the engine's tables hold the rows the check reads");
        assert!(!real.discover.is_empty() && !real.static_pins.is_empty());
    }

    #[test]
    fn a_renamed_table_fails_loudly_not_passes() {
        for (discover, static_text) in [("", SAMPLE_STATIC), (SAMPLE_DISCOVER, "")] {
            let error = read_routes(discover, static_text).expect_err("an empty table is an error");
            assert!(error.contains("renamed or moved"), "{error}");
        }
    }

    #[test]
    fn a_version_is_judged_by_its_release_triple_whatever_follows_it() {
        assert_eq!(problem("10.1.0"), None);
        assert_eq!(problem("10.1.0a20261101"), None, "suffix is ignored");
        assert_eq!(problem("10.1.7"), None, "a discovery row spans patches");
        assert_eq!(problem("7.2.3a20260423"), None);
        assert!(problem("7.2.4").is_some(), "a static pin is exact");
        assert!(problem("10.9.0").is_some(), "test fixtures are no route");
        assert!(problem("nightly").is_some());
        assert_eq!(
            problem("nightly").as_deref(),
            Some("selected version 'nightly' is not a ROCm release version")
        );
    }

    /// A runtime records its SDK as e.g. `7.2.3a20260423`; the engine finds that
    /// version's row through `rocm_release_triple`, so every row of its real
    /// tables (not the sample, which holds fixed rows) must be routed here under
    /// any suffix a probe carries.
    #[test]
    fn every_row_in_the_engines_real_tables_is_routed_under_the_suffixes_a_probe_carries() {
        let (discover_text, static_text) = real_tables();
        let real = read_routes(&discover_text, &static_text)
            .expect("the engine's tables hold the rows the check reads");

        // The rows read must be every row the files hold: count the literals
        // by text, not through the pattern `sdk_versions` reads them with, so a
        // row the reader skips makes this fail instead of going unrouted.
        for (name, text) in [("discovery", &discover_text), ("static", &static_text)] {
            let production = text.split("#[cfg(test)]").next().unwrap_or(text);
            assert_eq!(
                sdk_versions(text).len(),
                production.matches("rocm_sdk_version: \"").count(),
                "the {name} table holds a rocm_sdk_version literal the check does not read"
            );
        }
        assert!(!real.static_pins.is_empty() && !real.discover.is_empty());

        let discovery_rows = real
            .discover
            .iter()
            .map(|&(major, minor)| (major, minor, 0));
        let static_rows = real.static_pins.iter().copied();
        for (major, minor, patch) in discovery_rows.chain(static_rows) {
            for suffix in ["", "a20260423", ".dev0+abc"] {
                let version = format!("{major}.{minor}.{patch}{suffix}");
                assert_eq!(route_problem(&version, &real), None, "{version}");
            }
        }
    }

    #[test]
    fn a_missing_route_says_whether_the_engine_refuses_or_falls_back() {
        let refused = problem("10.3.0").expect("10.3 has no row");
        assert!(refused.contains("refuses"), "{refused}");
        let fallback = problem("11.0.0").expect("11 has no row");
        assert!(fallback.contains("fall back"), "{fallback}");
        let new_line = problem("10.3.0a20261115").expect("10.3 has no row");
        assert!(
            new_line.contains("10.3") && new_line.contains("refuses"),
            "{new_line}"
        );
        assert_eq!(
            refused,
            "vLLM has no install route for ROCm SDK 10.3.0: no discovery row for 10.3 and no \
             static pin for 10.3.0, so `rocm engines install vllm` refuses that runtime"
        );
    }

    #[test]
    fn the_selected_version_is_the_first_one_word_value() {
        let plan = "sdk install\n  channel: nightly\n  selected_rocm_version: 10.3.0a20261101\n";
        assert_eq!(selected_version(plan).as_deref(), Some("10.3.0a20261101"));
        assert_eq!(selected_version("sdk install\n"), None);
        assert_eq!(
            selected_version("  selected_rocm_version: 10.3.0 and more\n"),
            None,
            "a value of several words is not a version"
        );
        assert_eq!(
            selected_version("  selected_rocm_version: 1 2\n  selected_rocm_version: 10.1.0\n")
                .as_deref(),
            Some("10.1.0")
        );
    }

    fn plan_for(version: &str) -> DryRun {
        DryRun::Plan(format!("sdk install\n  selected_rocm_version: {version}\n"))
    }

    #[test]
    fn a_missing_route_is_a_verdict_and_a_covered_version_has_a_build() {
        assert_eq!(
            judge("nightly", "gfx942", plan_for("10.1.0"), &routes()),
            Ok(Verdict::HasBuild(
                "nightly/gfx942: ROCm SDK 10.1.0 has a vLLM build".to_string()
            ))
        );
        let Ok(Verdict::NoRoute(finding)) =
            judge("nightly", "gfx942", plan_for("10.3.0a20261101"), &routes())
        else {
            panic!("10.3 has no route");
        };
        assert!(
            finding.starts_with("nightly/gfx942: vLLM has no install route")
                && finding.contains("refuses"),
            "{finding}"
        );
    }

    #[test]
    fn a_dry_run_that_broke_is_no_verdict_on_routing() {
        let broken = [
            DryRun::Failed {
                code: "3".to_string(),
                tail: String::new(),
            },
            DryRun::TimedOut(Duration::from_secs(1)),
            DryRun::CannotRun("cannot run rocm: gone".to_string()),
            DryRun::Plan("no version here\n".to_string()),
            plan_for("nightly"),
            // A plan printed and then a failing exit is still a failed dry run.
            DryRun::Failed {
                code: "3".to_string(),
                tail: "selected_rocm_version: 10.1.0".to_string(),
            },
        ];
        for dry_run in broken {
            let described = format!("{dry_run:?}");
            let outcome = judge("nightly", "gfx942", dry_run, &routes());
            let message =
                outcome.expect_err(&format!("a broken dry run must be an error: {described}"));
            assert!(message.starts_with("nightly/gfx942: "), "{message}");
        }
        assert_eq!(
            judge("release", "gfx950", plan_for("nightly"), &routes()),
            Err("release/gfx950: unparseable selected_rocm_version 'nightly'".to_string())
        );
        assert_eq!(
            judge("release", "gfx950", DryRun::Plan(String::new()), &routes()),
            Err("release/gfx950: the plan has no selected_rocm_version line".to_string())
        );
    }

    /// Run against the sample tables with `answer` as each dry run's outcome.
    fn ran(
        tables: Option<(&str, &str)>,
        answer: impl Fn(&str, &str) -> DryRun,
    ) -> (Result<()>, Vec<String>) {
        let dir = tempfile::tempdir().expect("scratch directory");
        let (discover, static_file) =
            (dir.path().join("discover.rs"), dir.path().join("static.rs"));
        if let Some((discover_text, static_text)) = tables {
            fs::write(&discover, discover_text).expect("write the table");
            fs::write(&static_file, static_text).expect("write the table");
        }
        let printed = RefCell::new(Vec::new());
        let outcome = run_with(
            Path::new("rocm"),
            (&discover, &static_file),
            &["release".to_string(), "nightly".to_string()],
            &["gfx942".to_string(), "gfx950".to_string()],
            &mut Env {
                dry_run: &|_, channel, family| answer(channel, family),
                print: &mut |line| printed.borrow_mut().push(line.to_string()),
            },
        );
        (outcome, printed.into_inner())
    }

    fn exit_status(outcome: &Result<()>) -> Option<u8> {
        outcome
            .as_ref()
            .err()
            .and_then(|error| error.downcast_ref::<ExitWith>())
            .map(|exit| exit.0)
    }

    #[test]
    fn every_probe_covered_exits_zero_and_names_each() {
        let (outcome, printed) = ran(Some((SAMPLE_DISCOVER, SAMPLE_STATIC)), |_, _| {
            plan_for("10.1.0")
        });
        assert!(outcome.is_ok(), "{outcome:?}");
        assert_eq!(printed.len(), 4, "{printed:?}");
        assert!(printed.contains(&"nightly/gfx950: ROCm SDK 10.1.0 has a vLLM build".to_string()));
    }

    #[test]
    fn a_missing_route_exits_one_as_a_warning_and_the_run_goes_on() {
        let (outcome, printed) = ran(Some((SAMPLE_DISCOVER, SAMPLE_STATIC)), |channel, _| {
            plan_for(if channel == "nightly" {
                "10.3.0a20261101"
            } else {
                "10.1.0"
            })
        });
        assert_eq!(exit_status(&outcome), Some(1), "{outcome:?}");
        let warnings = printed
            .iter()
            .filter(|line| line.starts_with("::warning::"))
            .count();
        assert_eq!(warnings, 2, "{printed:?}");
        assert!(
            printed
                .iter()
                .any(|line| line == "release/gfx950: ROCm SDK 10.1.0 has a vLLM build"),
            "every probe is made, not only up to the first finding: {printed:?}"
        );
        assert!(
            printed.iter().all(|line| !line.starts_with("::error::")),
            "{printed:?}"
        );
    }

    #[test]
    fn a_check_that_could_not_run_exits_two_and_stops_at_once() {
        // A finding first and then a broken dry run: the broken one decides the
        // status, and nothing after it is probed.
        let calls = RefCell::new(0_u32);
        let (outcome, printed) = ran(Some((SAMPLE_DISCOVER, SAMPLE_STATIC)), |_, _| {
            *calls.borrow_mut() += 1;
            if *calls.borrow() == 1 {
                plan_for("10.3.0")
            } else {
                DryRun::TimedOut(Duration::from_mins(5))
            }
        });
        assert_eq!(exit_status(&outcome), Some(2), "{outcome:?}");
        assert_eq!(*calls.borrow(), 2, "no probe after the broken one");
        assert_eq!(
            printed.last().map(String::as_str),
            Some("::error::release/gfx950: dry run did not finish in 300s")
        );
        // Unreadable tables are the same, before any probe.
        let (outcome, printed) = ran(None, |_, _| plan_for("10.1.0"));
        assert_eq!(exit_status(&outcome), Some(2), "{outcome:?}");
        assert_eq!(printed.len(), 1, "{printed:?}");
        assert!(
            printed[0].starts_with("::error::cannot read the engine's build tables: "),
            "{printed:?}"
        );
        let (outcome, printed) = ran(Some(("", "")), |_, _| plan_for("10.1.0"));
        assert_eq!(exit_status(&outcome), Some(2), "{outcome:?}");
        assert!(printed[0].contains("renamed or moved"), "{printed:?}");
    }

    #[test]
    fn the_real_dry_run_is_asked_for_the_channel_and_family_and_judged() {
        let dir = tempfile::tempdir().expect("scratch directory");
        let rocm = |stdout: &[&str], exit| {
            fake_rocm(
                dir.path(),
                &Fake {
                    stdout,
                    exit,
                    ..Fake::default()
                },
            )
        };
        let echoing = fake_rocm(
            dir.path(),
            &Fake {
                echo_args: true,
                ..Fake::default()
            },
        );
        let DryRun::Plan(plan) = dry_run_for(&echoing, "nightly", "gfx950") else {
            panic!("the stand-in rocm exits 0");
        };
        assert!(
            plan.contains("args: install sdk --channel nightly --family gfx950 --dry-run"),
            "the channel and the family reach rocm in that order: {plan}"
        );
        let covered = rocm(&["  selected_rocm_version: 10.1.0"], 0);
        let verdict = judge(
            "release",
            "gfx942",
            dry_run_for(&covered, "release", "gfx942"),
            &routes(),
        );
        assert_eq!(
            verdict,
            Ok(Verdict::HasBuild(
                "release/gfx942: ROCm SDK 10.1.0 has a vLLM build".to_string()
            ))
        );
        let gap = rocm(&["  selected_rocm_version: 10.3.0a20261101"], 0);
        let Ok(Verdict::NoRoute(finding)) = judge(
            "nightly",
            "gfx942",
            dry_run_for(&gap, "nightly", "gfx942"),
            &routes(),
        ) else {
            panic!("10.3 has no route");
        };
        assert!(finding.contains("refuses"), "{finding}");
        // The plan printed and then a failing exit is a failed dry run.
        let failing = rocm(&["  selected_rocm_version: 10.1.0"], 3);
        assert!(
            judge(
                "nightly",
                "gfx942",
                dry_run_for(&failing, "nightly", "gfx942"),
                &routes()
            )
            .is_err(),
            "a non-zero exit is not a plan"
        );
        let missing = dir.path().join("no-such-rocm");
        let message = judge(
            "nightly",
            "gfx942",
            dry_run_for(&missing, "nightly", "gfx942"),
            &routes(),
        )
        .expect_err("a missing rocm is an error, not a crash");
        assert!(message.contains("cannot run"), "{message}");
    }
}
