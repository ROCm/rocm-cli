// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `cargo xtask nightly-canary`: a metadata-only canary for the current TheRock
//! nightly stream.
//!
//! It runs `rocm install sdk --channel nightly --family F --dry-run` for each
//! family and checks that the plan it prints still comes from the current
//! (next-layout) nightly stream, which an unpinned nightly install resolves to.
//! The source constants are read from the resolver's own source file, so the
//! canary cannot drift from them, and no build version is hard-coded. Nothing is
//! installed and no GPU is needed.
//!
//! What it fails on:
//!
//! * the dry run itself failing or timing out (unknown layout, redirect, no
//!   complete build), or `rocm` not starting;
//! * a channel or source layout generation other than the current nightly ones, or
//!   a `canonical_source` or `index_url` that is not under the current nightly
//!   base ([`check_plan`] tests the base as a whole path prefix: the base itself
//!   or anything below it, not a sibling that shares its characters), which covers the earlier
//!   multi-arch endpoint or the stable stream taking part in nightly resolution,
//!   or a plan with no `canonical_source` or `index_url` line;
//! * a selected version that is not a dated nightly (`X.Y.ZaYYYYMMDD`), or whose
//!   date is not a date;
//! * a selected build older than `--max-age-days`, which is how a resolver that
//!   quietly keeps choosing a stale train shows up;
//! * a `package_specs` entry that pins `rocm` or a `+rocm<build>` framework
//!   package to a build other than the selected one, which would mix builds in
//!   one install. This rule is judged only when the dry run resolves the package
//!   specs. A next-layout dry run does that only with a `uv` already present:
//!   `plan_version_resolution` in `apps/rocm/src/therock/resolve/uv_access.rs`
//!   answers `Skip` for a preview that finds none, and `find_uv_binary` in
//!   `crates/rocm-core/src/uv.rs` looks only at `ROCM_CLI_UV_BINARY` and at the
//!   managed copy an earlier install left in the CLI's data folder. The hosted
//!   runners of `.github/workflows/nightly-canary.yml`, scheduled or dispatched,
//!   have neither, so there the dry run prints `package_specs:` followed by
//!   `NOT_RESOLVED` (`apps/rocm/src/therock/wheel_plan.rs`, the text
//!   `not resolved by this preview`) and the rule is not judged.
//!   `a_dry_run_without_resolved_package_specs_is_not_judged` holds that.
//!
//! It also lists the `rocm` wheel versions the index publishes and reports, as a
//! warning rather than a failure, when a newer one exists than the one selected:
//! the resolver skips a build that is not yet complete, so a newer listing alone
//! is not a fault. What it does not cover: whether a newer listed build is
//! complete.
//!
//! The dry run, the index listing fetch, the clock and the output are parameters of
//! `run_with`, so its tests drive the code a run executes.
//!
//! Exit status: 0 when every family resolves to the current stream, 1 when any
//! does not, 2 when the check could not run to a verdict (the resolver's constants
//! cannot be read). Findings are printed as GitHub annotations on standard
//! output.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read as _;
use std::path::Path;
use std::sync::LazyLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use chrono::{DateTime, NaiveDate};
use regex::Regex;

use crate::paths;
use crate::sdk_dry_run::{self, DRY_RUN_TIMEOUT, DryRun, ExitWith};

/// The resolver source holding the current nightly stream's constants.
const DEFAULT_SOURCE_FILE: &str = "apps/rocm/src/therock/source.rs";

/// The default for `--max-age-days`.
pub(crate) const DEFAULT_MAX_AGE_DAYS: i64 = 3;

/// How long a connect, a read or a write of the index listing may stall.
const FETCH_TIMEOUT: Duration = Duration::from_secs(30);

/// How much of an index listing is read.
const MAX_LISTING_BYTES: u64 = 32 * 1024 * 1024;

/// The families probed by default. The next layout selects its device payload by
/// exact arch and refuses a grouped family such as `gfx120X-all`, so the probes
/// name exact arches. Instinct arches are Linux-only, so a Windows run probing one
/// would fail for a reason that is not drift.
fn default_families(windows: bool) -> Vec<String> {
    let mut families = vec!["gfx1100".to_string(), "gfx1200".to_string()];
    if !windows {
        families.push("gfx950".to_string());
    }
    families
}

/// The current nightly stream, as the resolver's source declares it.
#[derive(Debug, PartialEq, Eq)]
struct Constants {
    base: String,
    generation: String,
}

/// The current nightly base and layout generation, from the resolver source.
fn read_constants(source_text: &str) -> Result<Constants> {
    #[expect(
        clippy::expect_used,
        reason = "a literal pattern; `constants_are_read_from_the_resolver_source` compiles it on every test run"
    )]
    static BASE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r#"const THEROCK_NEXT_NIGHTLY_PIP_INDEX_BASE: &str = "([^"]+)";"#)
            .expect("static pattern")
    });
    #[expect(
        clippy::expect_used,
        reason = "a literal pattern; `constants_are_read_from_the_resolver_source` compiles it on every test run"
    )]
    static GENERATION: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r#"const THEROCK_NEXT_LAYOUT_GENERATION: &str = "([^"]+)";"#)
            .expect("static pattern")
    });
    let (Some(base), Some(generation)) =
        (BASE.captures(source_text), GENERATION.captures(source_text))
    else {
        bail!(
            "could not read the nightly index base and layout generation from the resolver \
             source; the constants were renamed or moved"
        );
    };
    Ok(Constants {
        base: base[1].trim_end_matches('/').to_string(),
        generation: generation[1].to_string(),
    })
}

/// A value as the messages show it: quoted, or `None` when the plan has none.
fn shown(value: Option<&str>) -> String {
    value.map_or_else(|| "None".to_string(), |value| format!("'{value}'"))
}

/// The part of a version after its last `a`: the build date of a nightly.
fn date_part(version: &str) -> &str {
    version.rsplit('a').next().unwrap_or(version)
}

/// Whether `value`, ignoring trailing slashes, is `base` or a path below it.
/// `base` carries no trailing slash (`read_constants` trims it).
fn is_under_base(value: &str, base: &str) -> bool {
    let value = value.trim_end_matches('/');
    value == base
        || value
            .strip_prefix(base)
            .is_some_and(|rest| rest.starts_with('/'))
}

/// Why this plan is not the current nightly one; empty when it is.
fn check_plan(
    plan: &BTreeMap<String, String>,
    constants: &Constants,
    today: NaiveDate,
    max_age_days: i64,
) -> Vec<String> {
    #[expect(
        clippy::expect_used,
        reason = "a literal pattern; `each_rule_rejects_the_plan_it_exists_for_and_accepts_a_good_one` compiles it on every test run"
    )]
    static NIGHTLY_VERSION: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^\d+\.\d+\.\d+a(?P<date>\d{8})$").expect("static pattern"));
    let mut failures = Vec::new();
    let channel = plan.get("channel").map(String::as_str);
    if channel != Some("nightly") {
        failures.push(format!("channel is {}, expected 'nightly'", shown(channel)));
    }
    let generation = plan.get("source_layout_generation").map(String::as_str);
    if generation != Some(constants.generation.as_str()) {
        failures.push(format!(
            "source layout generation is {}, expected '{}'",
            shown(generation),
            constants.generation
        ));
    }
    for key in ["canonical_source", "index_url"] {
        match plan.get(key) {
            None => failures.push(format!("the plan has no {key} line")),
            Some(value) if !is_under_base(value, &constants.base) => {
                failures.push(format!(
                    "{key} is '{value}', which is not under the current nightly stream '{}'",
                    constants.base
                ));
            }
            Some(_) => {}
        }
    }
    let version = plan.get("selected_rocm_version").map_or("", String::as_str);
    match NIGHTLY_VERSION.captures(version) {
        None => failures.push(format!(
            "selected version '{version}' is not a dated nightly (X.Y.ZaYYYYMMDD)"
        )),
        Some(caps) => match NaiveDate::parse_from_str(&caps["date"], "%Y%m%d") {
            Err(_) => failures.push(format!(
                "selected version '{version}' is not a dated nightly: {} is not a date",
                &caps["date"]
            )),
            Ok(built) => {
                let age = (today - built).num_days();
                if age > max_age_days {
                    failures.push(format!(
                        "selected build {version} is {age} days old (limit {max_age_days}); \
                         the stream may have moved on"
                    ));
                }
            }
        },
    }
    failures.extend(mixed_build_ids(plan));
    failures
}

/// Package specs that name a ROCm build other than the selected one.
///
/// The plan's `package_specs` line pins `rocm` and each framework package's
/// `+rocm<build>` label; all of them must be the one selected build, or the
/// install would mix builds. A dry run that did not resolve the specs prints
/// `not resolved by this preview` there, which names no build, so nothing in it
/// is judged; the module documentation says where the CLI decides that.
fn mixed_build_ids(plan: &BTreeMap<String, String>) -> Vec<String> {
    let selected = plan.get("selected_rocm_version").map(String::as_str);
    let specs = plan.get("package_specs").map_or("", String::as_str);
    let mut problems = Vec::new();
    for spec in specs.split_whitespace() {
        let build = if spec.starts_with("rocm[") || spec.starts_with("rocm==") {
            spec.rsplit_once("==").map_or(spec, |(_, build)| build)
        } else if let Some((_, build)) = spec.rsplit_once("+rocm") {
            build
        } else {
            continue;
        };
        if Some(build) != selected {
            problems.push(format!(
                "package spec '{spec}' names ROCm build '{build}', not the selected {}",
                shown(selected)
            ));
        }
    }
    problems
}

/// Order two digit strings by the number they spell, however many digits each has:
/// a longer string (without leading zeros) is the greater, equal lengths compare
/// digit by digit. Comparing the text instead puts `9` above `10`.
fn digits_cmp(a: &str, b: &str) -> Ordering {
    let (a, b) = (a.trim_start_matches('0'), b.trim_start_matches('0'));
    a.len().cmp(&b.len()).then_with(|| a.cmp(b))
}

/// The release numbers of a version: `major.minor.patch`, the part before the `a`
/// of the build date.
fn release_part(version: &str) -> &str {
    version.split('a').next().unwrap_or(version)
}

/// Order two versions by their release numbers, each compared as a number; a
/// version that is a prefix of another is the lesser.
fn release_cmp(a: &str, b: &str) -> Ordering {
    let (mut a, mut b) = (release_part(a).split('.'), release_part(b).split('.'));
    loop {
        match (a.next(), b.next()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(x), Some(y)) => {
                let order = digits_cmp(x, y);
                if order != Ordering::Equal {
                    return order;
                }
            }
        }
    }
}

/// The newest dated nightly `rocm` wheel version in an index listing. Of two
/// versions built on one day the numerically greater is named (`10.10.0` over
/// `10.9.0`), so the answer does not depend on the order the listing happens to
/// hold them in.
fn newest_listed_version(listing_html: &str) -> Option<String> {
    #[expect(
        clippy::expect_used,
        reason = "a literal pattern; `the_newest_listed_version_is_the_latest_dated_wheel` compiles it on every test run"
    )]
    static WHEEL_VERSION: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"rocm-(?P<version>\d+\.\d+\.\d+a\d{8})[-.]").expect("static pattern")
    });
    let versions: BTreeSet<&str> = WHEEL_VERSION
        .captures_iter(listing_html)
        .filter_map(|caps| caps.name("version"))
        .map(|found| found.as_str())
        .collect();
    versions
        .into_iter()
        .max_by(|a, b| {
            date_part(a)
                .cmp(date_part(b))
                .then_with(|| release_cmp(a, b))
        })
        .map(str::to_string)
}

/// The text at `url`, read with the CLI's own proxy-aware HTTP agent.
///
/// Not `rocm_releases.rs`'s `curl_listing`, which reads the same kind of index
/// listing, because the two differ in transport and in what a failure means. A
/// listing that cannot be read here is a warning (`probe` pushes it onto
/// `warnings` and the run goes on), so one attempt is made and a stall costs 30
/// seconds per phase. In `resolve_pins_with` a failed read fails the matrix leg,
/// so `curl_listing` retries three times, bounds each attempt to 60 seconds,
/// follows `curl`'s own proxy handling and refuses non-UTF-8 text, where this
/// reads through `rocm_core::http_proxy` (the CLI's proxy rules), caps the body
/// at `MAX_LISTING_BYTES` and decodes lossily. Sharing one helper would mean a
/// transport switch with nothing in common behind it.
fn fetch(url: &str) -> Result<String> {
    let agent = rocm_core::http_proxy::agent_builder(url)
        .timeout_connect(FETCH_TIMEOUT)
        .timeout_read(FETCH_TIMEOUT)
        .timeout_write(FETCH_TIMEOUT)
        .build();
    let response = agent
        .get(url)
        .call()
        .with_context(|| format!("GET {url}"))?;
    let mut body = Vec::new();
    response
        .into_reader()
        .take(MAX_LISTING_BYTES)
        .read_to_end(&mut body)
        .with_context(|| format!("read {url}"))?;
    Ok(String::from_utf8_lossy(&body).into_owned())
}

/// What probing one family found.
#[derive(Debug, Default, PartialEq, Eq)]
struct Probe {
    failures: Vec<String>,
    warnings: Vec<String>,
    /// Progress lines, printed before the findings.
    notes: Vec<String>,
}

/// Judge one family's dry run; `fetch` reads the index listing.
fn probe(
    family: &str,
    dry_run: DryRun,
    constants: &Constants,
    today: NaiveDate,
    max_age_days: i64,
    fetch: &dyn Fn(&str) -> Result<String>,
) -> Probe {
    let mut found = Probe::default();
    let plan_text = match dry_run.into_plan(family) {
        Ok(plan_text) => plan_text,
        Err(problem) => {
            found.failures.push(problem);
            return found;
        }
    };
    let plan = sdk_dry_run::plan_map(&plan_text);
    found.failures = check_plan(&plan, constants, today, max_age_days)
        .into_iter()
        .map(|problem| format!("{family}: {problem}"))
        .collect();
    let Some(index_url) = plan.get("index_url") else {
        return found;
    };
    match fetch(&format!("{}/rocm/", index_url.trim_end_matches('/'))) {
        Err(error) => found.warnings.push(format!(
            "{family}: could not read the index listing: {error:#}"
        )),
        Ok(listing) => {
            let newest = newest_listed_version(&listing);
            let selected = plan.get("selected_rocm_version").map_or("", String::as_str);
            found.notes.push(format!(
                "{family}: selected {selected}, newest listed {}",
                newest.as_deref().unwrap_or("None")
            ));
            if let Some(newest) = newest
                && date_part(&newest) > date_part(selected)
            {
                found.warnings.push(format!(
                    "{family}: index lists {newest}, newer than the selected {selected}; \
                     fine if that build is still incomplete"
                ));
            }
        }
    }
    found
}

/// The dry run of one family on the nightly channel.
fn dry_run_for(rocm: &Path, family: &str) -> DryRun {
    sdk_dry_run::run(rocm, "nightly", family, DRY_RUN_TIMEOUT)
}

/// Everything a run takes from outside this module, so a test supplies each.
struct Env<'a> {
    today: NaiveDate,
    dry_run: &'a dyn Fn(&Path, &str) -> DryRun,
    fetch: &'a dyn Fn(&str) -> Result<String>,
    print: &'a mut dyn FnMut(&str),
}

/// Probe each family and print what was found; the error is the exit status.
fn run_with(
    rocm: &Path,
    source_file: &Path,
    families: &[String],
    max_age_days: i64,
    env: &mut Env<'_>,
) -> Result<()> {
    let constants = match fs::read_to_string(source_file)
        .with_context(|| format!("cannot read {}", source_file.display()))
        .and_then(|text| read_constants(&text))
    {
        Ok(constants) => constants,
        Err(error) => {
            (env.print)(&format!("::error::{error:#}"));
            return Err(ExitWith(2).into());
        }
    };
    let mut any_failure = false;
    for family in families {
        let found = probe(
            family,
            (env.dry_run)(rocm, family),
            &constants,
            env.today,
            max_age_days,
            env.fetch,
        );
        for note in &found.notes {
            (env.print)(note);
        }
        for warning in &found.warnings {
            (env.print)(&format!("::warning::{warning}"));
        }
        for failure in &found.failures {
            (env.print)(&format!("::error::{failure}"));
        }
        if found.failures.is_empty() {
            (env.print)(&format!("{family}: current nightly resolution ok"));
        }
        any_failure |= !found.failures.is_empty();
    }
    if any_failure {
        return Err(ExitWith(1).into());
    }
    Ok(())
}

/// The UTC date `seconds` after the Unix epoch.
fn date_of(seconds: i64) -> Option<NaiveDate> {
    Some(DateTime::from_timestamp(seconds, 0)?.date_naive())
}

/// Today's date in UTC, the day the age of a build is measured to.
fn utc_today() -> Result<NaiveDate> {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("the system clock is set before 1970")?;
    i64::try_from(elapsed.as_secs())
        .ok()
        .and_then(date_of)
        .context("the system clock is out of range")
}

pub(crate) fn run(
    rocm: &Path,
    source_file: Option<&Path>,
    families: &[String],
    max_age_days: i64,
) -> Result<()> {
    let source_file = match source_file {
        Some(path) => path.to_path_buf(),
        None => paths::workspace_root()?.join(DEFAULT_SOURCE_FILE),
    };
    let families = if families.is_empty() {
        default_families(cfg!(windows))
    } else {
        families.to_vec()
    };
    run_with(
        rocm,
        &source_file,
        &families,
        max_age_days,
        &mut Env {
            today: utc_today()?,
            dry_run: &dry_run_for,
            fetch: &fetch,
            print: &mut |line| println!("{line}"),
        },
    )
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::path::PathBuf;

    use super::*;
    use crate::sdk_dry_run::test_support::{Fake, fake_rocm};

    const SAMPLE_PLAN: &str = "sdk install
  channel: nightly
  canonical_source: https://nightly.repo.amd.com/rocm/whl-next
  selected_rocm_version: 10.3.0a20261101
  build_date: 2026-11-01
  source_layout_generation: next-v1
  format: wheel
  device_target: <undetermined>
  index_url: https://nightly.repo.amd.com/rocm/whl-next
  package_specs: rocm[libraries,device-gfx1200]==10.3.0a20261101 torch[device-gfx1200]==2.11.0+rocm10.3.0a20261101 torchaudio==2.11.1+rocm10.3.0a20261101
  mode: dry-run
";
    const SAMPLE_SOURCE: &str = r#"
const THEROCK_NEXT_NIGHTLY_PIP_INDEX_BASE: &str = "https://nightly.repo.amd.com/rocm/whl-next";
const THEROCK_NEXT_LAYOUT_GENERATION: &str = "next-v1";
"#;
    const LEGACY: &str = "https://rocm.nightlies.amd.com/whl-multi-arch";

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("xtask crate has a parent directory")
            .to_path_buf()
    }

    fn constants() -> Constants {
        read_constants(SAMPLE_SOURCE).expect("the sample source parses")
    }

    fn today() -> NaiveDate {
        NaiveDate::from_ymd_opt(2026, 11, 2).expect("a date")
    }

    /// The failures of the sample plan with `overrides` applied: a value
    /// replaces the line, `None` removes it.
    fn failures(overrides: &[(&str, Option<&str>)]) -> Vec<String> {
        let mut plan = sdk_dry_run::plan_map(SAMPLE_PLAN);
        for (key, value) in overrides {
            match value {
                Some(value) => plan.insert((*key).to_string(), (*value).to_string()),
                None => plan.remove(*key),
            };
        }
        check_plan(&plan, &constants(), today(), DEFAULT_MAX_AGE_DAYS)
    }

    fn any_contains(found: &[String], needle: &str) -> bool {
        found.iter().any(|failure| failure.contains(needle))
    }

    #[test]
    fn constants_are_read_from_the_resolver_source() {
        assert_eq!(
            constants(),
            Constants {
                base: "https://nightly.repo.amd.com/rocm/whl-next".to_string(),
                generation: "next-v1".to_string(),
            }
        );
        let with_slash = SAMPLE_SOURCE.replace("whl-next\"", "whl-next/\"");
        assert_eq!(
            read_constants(&with_slash).expect("parses").base,
            "https://nightly.repo.amd.com/rocm/whl-next",
            "a trailing slash is not part of the base"
        );
        // The real resolver source still declares both, or the canary would
        // stop with exit 2 on every scheduled run.
        let real = fs::read_to_string(repo_root().join("apps/rocm/src/therock/source.rs"))
            .expect("read the resolver source");
        let real = read_constants(&real).expect("the resolver source declares both constants");
        assert!(real.base.starts_with("https://"), "{real:?}");
        assert!(!real.generation.is_empty(), "{real:?}");
    }

    #[test]
    fn a_renamed_constant_fails_loudly_not_passes() {
        for source in [
            r#"const OTHER: &str = "x";"#,
            r#"const THEROCK_NEXT_LAYOUT_GENERATION: &str = "next-v1";"#,
            r#"const THEROCK_NEXT_NIGHTLY_PIP_INDEX_BASE: &str = "https://x";"#,
        ] {
            let error = read_constants(source).expect_err("a missing constant is an error");
            assert!(
                format!("{error:#}").contains("renamed or moved"),
                "{error:#}"
            );
        }
    }

    #[test]
    fn each_rule_rejects_the_plan_it_exists_for_and_accepts_a_good_one() {
        assert_eq!(failures(&[]), Vec::<String>::new());
        assert!(any_contains(
            &failures(&[("channel", Some("release"))]),
            "channel"
        ));
        assert!(any_contains(
            &failures(&[("source_layout_generation", Some("multi-arch-v2"))]),
            "layout generation"
        ));
        assert!(any_contains(
            &failures(&[("canonical_source", Some(LEGACY))]),
            "canonical_source"
        ));
        assert!(any_contains(
            &failures(&[("index_url", Some(LEGACY))]),
            "index_url"
        ));
        assert!(any_contains(&failures(&[("index_url", None)]), "index_url"));
        assert!(any_contains(
            &failures(&[("selected_rocm_version", Some("10.3.1"))]),
            "dated nightly"
        ));
        assert!(any_contains(
            &failures(&[("selected_rocm_version", Some("10.3.0a20261020"))]),
            "days old"
        ));
        assert!(
            !failures(&[("selected_rocm_version", Some("10.3.0a20261030"))]).is_empty(),
            "the specs still name the 1101 build, so a different selection is a mix"
        );
    }

    #[test]
    fn the_stream_prefix_and_the_age_limit_are_checked_at_their_edges() {
        // The base as a whole path prefix is the check: the base itself and a
        // longer path under it pass, a trailing slash on the plan's value does
        // not matter, and a sibling that merely shares the base's characters
        // fails.
        for key in ["canonical_source", "index_url"] {
            for under_the_base in [
                "https://nightly.repo.amd.com/rocm/whl-next",
                "https://nightly.repo.amd.com/rocm/whl-next/",
                "https://nightly.repo.amd.com/rocm/whl-next/gfx1200",
            ] {
                assert_eq!(
                    failures(&[(key, Some(under_the_base))]),
                    Vec::<String>::new(),
                    "{key}: {under_the_base}"
                );
            }
            for sibling in [
                "https://nightly.repo.amd.com/rocm/whl-next-rc",
                "https://nightly.repo.amd.com/rocm/whl-next-rc/gfx1200",
                "https://nightly.repo.amd.com/rocm/whl-nextnext",
                "https://nightly.repo.amd.com/rocm/whl-next.evil.example",
            ] {
                assert!(
                    any_contains(&failures(&[(key, Some(sibling))]), key),
                    "{key}: {sibling}"
                );
            }
        }
        // Exactly the limit passes, one day over fails: 2026-10-30 is 3 days
        // before the 2nd, 2026-10-29 is 4.
        let at_limit = [
            ("selected_rocm_version", Some("10.3.0a20261030")),
            ("package_specs", None),
        ];
        assert_eq!(failures(&at_limit), Vec::<String>::new());
        let over = [
            ("selected_rocm_version", Some("10.3.0a20261029")),
            ("package_specs", None),
        ];
        assert!(any_contains(&failures(&over), "4 days old (limit 3)"));
        // A date that does not exist is a finding, not a crash.
        let impossible = [
            ("selected_rocm_version", Some("10.3.0a20261399")),
            ("package_specs", None),
        ];
        assert!(any_contains(&failures(&impossible), "is not a date"));
    }

    #[test]
    fn a_plan_that_mixes_builds_is_rejected_whichever_package_carries_the_other_build() {
        let mixed = SAMPLE_PLAN.replace(
            "torch[device-gfx1200]==2.11.0+rocm10.3.0a20261101",
            "torch[device-<undetermined>]==2.11.0+rocm10.3.0a20261015",
        );
        let plan = sdk_dry_run::plan_map(&mixed);
        let found = check_plan(&plan, &constants(), today(), DEFAULT_MAX_AGE_DAYS);
        assert!(any_contains(&found, "names ROCm build"), "{found:?}");
        // The `rocm` pin itself, with and without extras.
        let rocm_pin = SAMPLE_PLAN.replace(
            "rocm[libraries,device-gfx1200]==10.3.0a20261101",
            "rocm==10.3.0a20261015",
        );
        let plan = sdk_dry_run::plan_map(&rocm_pin);
        let found = check_plan(&plan, &constants(), today(), DEFAULT_MAX_AGE_DAYS);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].contains("'10.3.0a20261015'"), "{found:?}");
    }

    #[test]
    fn a_dry_run_without_resolved_package_specs_is_not_judged() {
        assert_eq!(
            failures(&[("package_specs", None)]),
            Vec::<String>::new(),
            "no package_specs line: not judged"
        );
        assert_eq!(
            failures(&[("package_specs", Some("not resolved by this preview"))]),
            Vec::<String>::new(),
            "the line a dry run without uv prints names no build: not judged"
        );
    }

    #[test]
    fn the_newest_listed_version_is_the_latest_dated_wheel() {
        let listing = r#"<a href="rocm-10.3.0a20261101-py3-none-linux_x86_64.whl">x</a><a href="rocm-10.3.0a20261103.tar.gz">y</a>"#;
        assert_eq!(
            newest_listed_version(listing).as_deref(),
            Some("10.3.0a20261103")
        );
        assert_eq!(newest_listed_version("<html></html>"), None);
        // Two builds of one day: the numerically greater version, whatever the
        // listing order and however many digits each number has. Compared as text,
        // `10.9.0` would beat `10.10.0`, and `9` would beat `10`.
        let same_day = |first: &str, second: &str| {
            let listing = format!("rocm-{first}.tar.gz rocm-{second}.tar.gz");
            let reversed = format!("rocm-{second}.tar.gz rocm-{first}.tar.gz");
            (
                newest_listed_version(&listing),
                newest_listed_version(&reversed),
            )
        };
        for (lesser, greater) in [
            ("10.3.0a20261105", "10.4.0a20261105"),
            ("10.9.0a20261105", "10.10.0a20261105"),
            ("10.3.9a20261105", "10.3.10a20261105"),
            ("9.99.99a20261105", "10.0.0a20261105"),
            ("10.2.0a20261105", "10.10.0a20261105"),
            // More digits than any integer type holds, and leading zeros.
            (
                "1.99999999999999999999.0a20261105",
                "1.100000000000000000000.0a20261105",
            ),
            ("10.09.0a20261105", "10.10.0a20261105"),
        ] {
            let expected = Some(greater.to_string());
            assert_eq!(
                same_day(lesser, greater),
                (expected.clone(), expected),
                "{lesser} {greater}"
            );
        }
        // A newer date wins whatever the version says.
        let (newer_date, _) = same_day("10.3.0a20261106", "10.10.0a20261105");
        assert_eq!(newer_date.as_deref(), Some("10.3.0a20261106"));
        // Not a rocm wheel, or not dated.
        assert_eq!(
            newest_listed_version("torch-2.11.0a20261105.whl rocm-10.3.0.tar.gz"),
            None
        );
    }

    #[test]
    fn the_default_families_leave_the_instinct_arch_off_windows() {
        assert_eq!(default_families(false), ["gfx1100", "gfx1200", "gfx950"]);
        assert_eq!(default_families(true), ["gfx1100", "gfx1200"]);
    }

    #[test]
    fn the_build_age_is_measured_to_the_utc_date_of_the_clock() {
        let day = |year, month, date| NaiveDate::from_ymd_opt(year, month, date);
        assert_eq!(date_of(0), day(1970, 1, 1));
        assert_eq!(date_of(86_399), day(1970, 1, 1), "the last second of a day");
        assert_eq!(
            date_of(86_400),
            day(1970, 1, 2),
            "the first second of the next"
        );
        assert_eq!(date_of(1_000_000_000), day(2001, 9, 9));
        assert_eq!(date_of(i64::MAX), None, "a clock out of range is no date");
        // The real clock reads, and is after the date this was written.
        assert!(utc_today().expect("the clock reads") > day(2026, 1, 1).expect("a date"));
    }

    fn good_listing(newest: &str) -> String {
        format!("<a href=\"rocm-{newest}-py3-none-linux_x86_64.whl\">x</a>")
    }

    /// Probe the sample plan with `listing` as the index's answer, returning
    /// the findings and the URL the listing was asked for.
    fn probed(
        dry_run: DryRun,
        listing: Result<String, &str>,
        max_age_days: i64,
    ) -> (Probe, Vec<String>) {
        let asked = RefCell::new(Vec::new());
        let found = probe(
            "gfx1200",
            dry_run,
            &constants(),
            today(),
            max_age_days,
            &|url| {
                asked.borrow_mut().push(url.to_string());
                listing.clone().map_err(|error| anyhow::anyhow!("{error}"))
            },
        );
        (found, asked.into_inner())
    }

    #[test]
    fn a_dry_run_that_did_not_produce_a_plan_is_a_failure_of_that_family() {
        let (found, asked) = probed(
            DryRun::TimedOut(Duration::from_mins(5)),
            Ok(String::new()),
            DEFAULT_MAX_AGE_DAYS,
        );
        assert_eq!(found.failures, ["gfx1200: dry run did not finish in 300s"]);
        assert!(asked.is_empty(), "no listing is read without a plan");
        let (found, _) = probed(
            DryRun::Failed {
                code: "1".to_string(),
                tail: "no complete build".to_string(),
            },
            Ok(String::new()),
            DEFAULT_MAX_AGE_DAYS,
        );
        assert_eq!(
            found.failures,
            ["gfx1200: dry run failed (1): no complete build"]
        );
        let (found, _) = probed(
            DryRun::CannotRun("cannot run /x/rocm: gone".to_string()),
            Ok(String::new()),
            DEFAULT_MAX_AGE_DAYS,
        );
        assert_eq!(found.failures, ["gfx1200: cannot run /x/rocm: gone"]);
    }

    #[test]
    fn the_listing_is_read_from_the_plans_index_and_a_newer_build_is_only_a_warning() {
        let (found, asked) = probed(
            DryRun::Plan(SAMPLE_PLAN.to_string()),
            Ok(good_listing("10.3.0a20261103")),
            // The sample is a day old at `today`; the limit makes it pass.
            DEFAULT_MAX_AGE_DAYS,
        );
        assert_eq!(asked, ["https://nightly.repo.amd.com/rocm/whl-next/rocm/"]);
        assert_eq!(found.failures, Vec::<String>::new());
        assert_eq!(
            found.notes,
            ["gfx1200: selected 10.3.0a20261101, newest listed 10.3.0a20261103"]
        );
        assert_eq!(
            found.warnings,
            [
                "gfx1200: index lists 10.3.0a20261103, newer than the selected 10.3.0a20261101; \
                 fine if that build is still incomplete"
            ]
        );
        // The same date, or an older listing, says nothing.
        let (found, _) = probed(
            DryRun::Plan(SAMPLE_PLAN.to_string()),
            Ok(good_listing("10.3.0a20261101")),
            DEFAULT_MAX_AGE_DAYS,
        );
        assert!(found.warnings.is_empty(), "{found:?}");
        // No wheel listed: the note says so and nothing is warned.
        let (found, _) = probed(
            DryRun::Plan(SAMPLE_PLAN.to_string()),
            Ok("<html></html>".to_string()),
            DEFAULT_MAX_AGE_DAYS,
        );
        assert_eq!(
            found.notes,
            ["gfx1200: selected 10.3.0a20261101, newest listed None"]
        );
        assert!(found.warnings.is_empty(), "{found:?}");
    }

    #[test]
    fn an_unreadable_listing_is_a_warning_and_never_hides_a_finding() {
        let stale = SAMPLE_PLAN.replace("10.3.0a20261101", "10.3.0a20261020");
        let (found, _) = probed(
            DryRun::Plan(stale),
            Err("connection refused"),
            DEFAULT_MAX_AGE_DAYS,
        );
        assert_eq!(
            found.warnings,
            ["gfx1200: could not read the index listing: connection refused"]
        );
        assert!(any_contains(&found.failures, "days old"), "{found:?}");
        assert!(found.failures.iter().all(|f| f.starts_with("gfx1200: ")));
    }

    #[test]
    fn the_dry_run_asks_for_the_nightly_channel_and_the_family() {
        let dir = tempfile::tempdir().expect("scratch directory");
        let rocm = fake_rocm(
            dir.path(),
            &Fake {
                echo_args: true,
                ..Fake::default()
            },
        );
        let DryRun::Plan(plan) = dry_run_for(&rocm, "gfx1100") else {
            panic!("the stand-in rocm exits 0");
        };
        assert!(
            plan.contains("args: install sdk --channel nightly --family gfx1100 --dry-run"),
            "{plan}"
        );
    }

    /// Run the canary against `source` with the sample plan, printing into the
    /// returned lines.
    fn ran(source: Option<&str>, plan: &str, listing: &str) -> (Result<()>, Vec<String>) {
        let dir = tempfile::tempdir().expect("scratch directory");
        let source_file = dir.path().join("source.rs");
        if let Some(source) = source {
            fs::write(&source_file, source).expect("write the source");
        }
        let printed = RefCell::new(Vec::new());
        let outcome = run_with(
            Path::new("rocm"),
            &source_file,
            &["gfx1100".to_string(), "gfx1200".to_string()],
            DEFAULT_MAX_AGE_DAYS,
            &mut Env {
                today: today(),
                dry_run: &|_, _| DryRun::Plan(plan.to_string()),
                fetch: &|_| Ok(listing.to_string()),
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
    fn a_current_stream_on_every_family_exits_zero() {
        let (outcome, printed) = ran(Some(SAMPLE_SOURCE), SAMPLE_PLAN, "");
        assert!(outcome.is_ok(), "{outcome:?}");
        assert!(printed.contains(&"gfx1100: current nightly resolution ok".to_string()));
        assert!(printed.contains(&"gfx1200: current nightly resolution ok".to_string()));
        assert!(printed.iter().all(|line| !line.starts_with("::error::")));
    }

    #[test]
    fn a_finding_on_any_family_exits_one_and_names_that_family() {
        let (outcome, printed) = ran(
            Some(SAMPLE_SOURCE),
            &SAMPLE_PLAN.replace("channel: nightly", "channel: release"),
            "",
        );
        assert_eq!(exit_status(&outcome), Some(1), "{outcome:?}");
        assert!(
            printed.contains(
                &"::error::gfx1100: channel is 'release', expected 'nightly'".to_string()
            ),
            "{printed:?}"
        );
        assert!(
            printed
                .iter()
                .any(|line| line.starts_with("::error::gfx1200: "))
        );
        assert!(
            printed
                .iter()
                .all(|line| !line.ends_with("current nightly resolution ok")),
            "{printed:?}"
        );
    }

    #[test]
    fn constants_that_cannot_be_read_exit_two_before_any_probe() {
        let (outcome, printed) = ran(Some("const OTHER: &str = \"x\";"), SAMPLE_PLAN, "");
        assert_eq!(exit_status(&outcome), Some(2), "{outcome:?}");
        assert_eq!(printed.len(), 1, "{printed:?}");
        assert!(printed[0].starts_with("::error::could not read the nightly index base"));
        // A source file that is not there is the same: a check that could not run.
        let (outcome, printed) = ran(None, SAMPLE_PLAN, "");
        assert_eq!(exit_status(&outcome), Some(2), "{outcome:?}");
        assert!(printed[0].contains("cannot read"), "{printed:?}");
    }
}
