// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The block of loopback ports one end-to-end run may bind.
//!
//! Lanes on one GPU host can share a network namespace (a pod with host
//! networking), so two runs that each bind a fixed port collide. The runner
//! hands every lane a block of [`BLOCK_LEN`] consecutive ports starting at
//! `E2E_PORT_BASE`; this module is the one place the harness turns that base
//! into the ports it binds, kills listeners on and tells `rocm serve` to scan.
//!
//! The base comes from `E2E_PORT_BASE`, when set and not empty. A block is never
//! inferred from any other variable: a single port a runner hands a workload says
//! nothing about the 19 after it, and freeing listeners there could kill another
//! lane's. [`PortBlock::parse_below`] is where that holds, and
//! `only_the_runner_base_claims_a_block` is the test that shows it. With no base, [`DEFAULT_BASE`], `rocm serve`'s own first automatic
//! port, is used with nothing claimed: the harness names the ports it always did,
//! frees only those, and hands every `rocm` the CLI's own scan window, stated
//! outright so that a `ROCM_CLI_SERVE_PORT_RANGE` left in the runner's
//! environment cannot move it away from the ports the harness expects.
//!
//! A value that is set but is not a usable base (including one that is not
//! valid Unicode) is an error, never a fall back to the unclaimed layout: a lane
//! that was given a block and quietly used other ports would bind ports
//! another lane owns. So is a base whose block does not lie entirely below the
//! OS ephemeral port range (`/proc/sys/net/ipv4/ip_local_port_range` on Linux,
//! 32768 where that is unreadable): the OS hands those ports to any outgoing
//! connection, so another process could hold one of the block's ports when a
//! scenario needs it.
//!
//! Layout of the block, as offsets from the base. The `rocm serve` automatic
//! scan is confined to the whole block (see [`PortBlock::scan_range_env`]), so
//! every port a scenario can reach by scanning is inside it, the built-in
//! assistant's (an automatic `rocm serve`, so the first free port the scan
//! reaches) included; every other listener the suite starts takes an
//! OS-assigned port (`:0`), except the ones a scenario binds on
//! [`PortBlock::serve_port`] itself (the mock server that stands in for a service
//! there, and the listener that occupies it).
//!
//! | Offset | Use |
//! |-------:|-----|
//! | 0 | [`PortBlock::serve_port`]: the port every GPU serve scenario pins |
//! | 1 | [`PortBlock::adjacent_port`]: where an automatic serve lands when offset 0 is taken |
//! | 2 | [`PortBlock::other_explicit_port`]: an explicit `--port` the CLI refuses before binding |
//! | 3..=19 | left to the automatic scan |
//!
//! [`PortBlock::cleanup_ports`] is what the harness frees before a serve: the
//! whole block when one is claimed, so a listener left by an earlier scenario
//! or the assistant is freed wherever the scan put it without a kill ever
//! reaching a port another lane owns.

use std::sync::LazyLock;

/// Ports in a block, the same for every lane.
pub const BLOCK_LEN: u16 = 20;
/// The variable the runner sets to the first port of this lane's block.
pub const BASE_ENV: &str = "E2E_PORT_BASE";
/// The variable `rocm serve` reads to confine its automatic scan.
///
/// Library code cannot name `rocm_core::SERVE_PORT_RANGE_ENV`, which is only a
/// dev-dependency here (see `Cargo.toml`), so
/// `harness_names_match_the_cli_constants` ties the copy to it.
pub const SERVE_PORT_RANGE_ENV: &str = "ROCM_CLI_SERVE_PORT_RANGE";
/// `rocm serve`'s first automatic port, the base when nothing names one; tied
/// to `rocm_core::DEFAULT_LOCAL_PORT` by `harness_names_match_the_cli_constants`.
pub const DEFAULT_BASE: u16 = 11_435;

const ADJACENT_OFFSET: u16 = 1;
const OTHER_EXPLICIT_OFFSET: u16 = 2;

/// Where the harness freed a listener for the built-in assistant before a block
/// existed. Freed only when no block is claimed, so an unset environment keeps
/// its old behaviour; nothing in the CLI binds it any more.
const UNCLAIMED_ASSISTANT_PORT: u16 = 8001;
/// The last port of the CLI's own automatic scan window, which starts at
/// [`DEFAULT_BASE`]; tied to the CLI's `rocm_core::AUTO_SERVE_PORT_SPAN` by
/// `harness_names_match_the_cli_constants`.
pub const UNCLAIMED_SCAN_LAST: u16 = 11_535;
/// The explicit port the refusal scenario named before a block existed.
const UNCLAIMED_OTHER_EXPLICIT_PORT: u16 = 11_500;

/// The lowest base a block may start at: below it the ports are privileged, and
/// the harness frees every port of its block, so a mistaken base must not reach
/// the system services there.
const LOWEST_BASE: u16 = 1_024;
/// Where the OS starts handing out ephemeral ports when it cannot be read.
const DEFAULT_EPHEMERAL_FIRST: u16 = 32_768;
/// Where Linux publishes its ephemeral port range.
const EPHEMERAL_RANGE_FILE: &str = "/proc/sys/net/ipv4/ip_local_port_range";

/// The first port of the OS ephemeral range, from the contents of
/// [`EPHEMERAL_RANGE_FILE`] (`"FIRST LAST"`); the default when it is unreadable
/// or malformed.
fn ephemeral_first_from(contents: Option<&str>) -> u16 {
    contents
        .and_then(|text| text.split_whitespace().next())
        .and_then(|first| first.parse::<u16>().ok())
        .filter(|first| *first > 0)
        .unwrap_or(DEFAULT_EPHEMERAL_FIRST)
}

/// The value of a variable, trimmed, unless it is unset or empty.
fn non_empty(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|value| !value.is_empty())
}

/// One run's block of ports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortBlock {
    base: u16,
    claimed: bool,
}

impl PortBlock {
    /// Read the block from the value of [`BASE_ENV`].
    ///
    /// # Errors
    /// Returns a message naming the variable when the value that wins is not a
    /// port from 1024 whose block of [`BLOCK_LEN`] ports lies entirely below the
    /// OS ephemeral port range.
    pub fn parse(e2e_port_base: Option<&str>) -> Result<Self, String> {
        let range = std::fs::read_to_string(EPHEMERAL_RANGE_FILE).ok();
        Self::parse_below(e2e_port_base, ephemeral_first_from(range.as_deref()))
    }

    /// [`Self::parse`] with the first ephemeral port passed in.
    ///
    /// # Errors
    /// As [`Self::parse`].
    pub fn parse_below(e2e_port_base: Option<&str>, ephemeral_first: u16) -> Result<Self, String> {
        let Some(value) = non_empty(e2e_port_base) else {
            return Ok(Self {
                base: DEFAULT_BASE,
                claimed: false,
            });
        };
        let name = BASE_ENV;
        let highest_base =
            (u16::MAX - (BLOCK_LEN - 1)).min(ephemeral_first.saturating_sub(BLOCK_LEN));
        if highest_base < LOWEST_BASE {
            return Err(format!(
                "{name} cannot claim a block: the OS ephemeral range starts at {ephemeral_first}, \
                 which leaves no room for {BLOCK_LEN} ports from {LOWEST_BASE} below it, got '{value}'"
            ));
        }
        match value.parse::<u16>() {
            Ok(base) if (LOWEST_BASE..=highest_base).contains(&base) => Ok(Self {
                base,
                claimed: true,
            }),
            _ => Err(format!(
                "{name} must be a port from {LOWEST_BASE} to {highest_base} so that the {BLOCK_LEN} ports \
                 from it all lie below the OS ephemeral range, which starts at {ephemeral_first}, \
                 got '{value}'"
            )),
        }
    }

    /// The block this process's environment names.
    ///
    /// # Panics
    /// When [`BASE_ENV`] holds a value [`Self::parse`] refuses: the
    /// run must stop rather than bind ports outside the block it was given.
    #[must_use]
    pub fn current() -> Self {
        static CURRENT: LazyLock<PortBlock> = LazyLock::new(|| {
            // `var_os`, lossily decoded: a value that is not valid Unicode is
            // set, so it must reach `parse` and be refused, not read as unset.
            let env = |name| std::env::var_os(name).map(|v| v.to_string_lossy().into_owned());
            PortBlock::parse(env(BASE_ENV).as_deref()).unwrap_or_else(|message| panic!("{message}"))
        });
        *CURRENT
    }

    /// First port of the block.
    #[must_use]
    pub const fn base(self) -> u16 {
        self.base
    }

    /// Last port of the block.
    #[must_use]
    pub const fn last(self) -> u16 {
        self.base + (BLOCK_LEN - 1)
    }

    /// Whether `port` is one of the block's ports.
    #[must_use]
    pub const fn contains(self, port: u16) -> bool {
        port >= self.base && port <= self.last()
    }

    /// The port every GPU serve scenario pins, which an automatic serve tries first.
    #[must_use]
    pub const fn serve_port(self) -> u16 {
        self.base
    }

    /// The port an automatic serve takes when [`Self::serve_port`] is held.
    #[must_use]
    pub const fn adjacent_port(self) -> u16 {
        self.base + ADJACENT_OFFSET
    }

    /// The ports the harness frees before a serve, killing whatever listens on
    /// them: a listener an earlier scenario left, and the built-in assistant, which
    /// is itself an automatic serve and so sits on whichever port the scan gave it.
    ///
    /// With a block that is every port of it, all owned by this lane. Without one
    /// it is the ports the harness has always freed: 11435, and 8001, where the
    /// assistant used to listen.
    #[must_use]
    pub fn cleanup_ports(self) -> Vec<u16> {
        if self.claimed {
            (self.base..=self.last()).collect()
        } else {
            vec![self.serve_port(), UNCLAIMED_ASSISTANT_PORT]
        }
    }

    /// An explicit `--port` that a scenario asks for and the CLI refuses
    /// before it binds anything.
    #[must_use]
    pub const fn other_explicit_port(self) -> u16 {
        if self.claimed {
            self.base + OTHER_EXPLICIT_OFFSET
        } else {
            UNCLAIMED_OTHER_EXPLICIT_PORT
        }
    }

    /// The variable and value to hand every `rocm` so its automatic scan matches the
    /// ports the harness expects: the whole block when one is claimed, the CLI's own
    /// window (`DEFAULT_BASE` to `DEFAULT_BASE + 100`) when not. Always set, so a
    /// `ROCM_CLI_SERVE_PORT_RANGE` in the runner's environment cannot move the scan.
    #[must_use]
    pub fn scan_range_env(self) -> (&'static str, String) {
        let last = if self.claimed {
            self.last()
        } else {
            UNCLAIMED_SCAN_LAST
        };
        (SERVE_PORT_RANGE_ENV, format!("{}-{last}", self.base))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harness_names_match_the_cli_constants() {
        assert_eq!(SERVE_PORT_RANGE_ENV, rocm_core::SERVE_PORT_RANGE_ENV);
        assert_eq!(DEFAULT_BASE, rocm_core::DEFAULT_LOCAL_PORT);
        assert_eq!(
            UNCLAIMED_SCAN_LAST,
            rocm_core::DEFAULT_LOCAL_PORT + rocm_core::AUTO_SERVE_PORT_SPAN
        );
    }

    /// A block read against the default ephemeral boundary, not the host's own, so
    /// these layout tests do not depend on `ip_local_port_range`.
    fn block(e2e: Option<&str>) -> PortBlock {
        PortBlock::parse_below(e2e, DEFAULT_EPHEMERAL_FIRST).expect("a usable base")
    }

    #[test]
    fn nothing_set_is_the_unblocked_layout() {
        for e2e in [None, Some(""), Some("  ")] {
            let block = block(e2e);
            assert_eq!(block.serve_port(), 11_435);
            assert_eq!(block.adjacent_port(), 11_436);
            assert_eq!(block.cleanup_ports(), vec![11_435, 8001]);
            assert_eq!(block.other_explicit_port(), 11_500);
            assert_eq!(
                block.scan_range_env(),
                (SERVE_PORT_RANGE_ENV, "11435-11535".to_owned()),
                "the CLI's own window, stated so an ambient value cannot move it"
            );
        }
    }

    #[test]
    fn contains_is_exactly_the_blocks_ports() {
        let claimed = block(Some("12040"));
        assert!(!claimed.contains(12_039));
        assert!(claimed.contains(12_040) && claimed.contains(12_059));
        assert!(!claimed.contains(12_060));
    }

    #[test]
    fn only_the_runner_base_claims_a_block() {
        assert!(block(Some("12040")).claimed);
        assert_eq!(block(Some("12040")).base(), 12_040);
        assert!(!block(None).claimed, "no other variable names a block");
    }

    #[test]
    fn a_claimed_block_holds_every_port_the_harness_names_in_twenty_consecutive_ports() {
        let block = block(Some("12000"));
        assert_eq!(block.last(), 12_019);
        let named = [
            block.serve_port(),
            block.adjacent_port(),
            block.other_explicit_port(),
        ];
        for port in named {
            assert!(
                (block.base()..=block.last()).contains(&port),
                "{port} is outside the block"
            );
        }
        let mut distinct = named.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), named.len(), "the slots must not overlap");
        assert_eq!(
            block.scan_range_env(),
            (SERVE_PORT_RANGE_ENV, "12000-12019".to_owned())
        );
        assert_eq!(
            block.cleanup_ports(),
            (12_000..=12_019).collect::<Vec<u16>>(),
            "every port freed before a serve is in the block, and every one of the block"
        );
    }

    #[test]
    fn the_scan_window_is_the_whole_block_and_nothing_more() {
        let (_, value) = block(Some("17980")).scan_range_env();
        let (first, last) = value.split_once('-').expect("FIRST-LAST");
        let (first, last): (u16, u16) = (first.parse().unwrap(), last.parse().unwrap());
        assert_eq!(usize::from(last - first) + 1, usize::from(BLOCK_LEN));
    }

    #[test]
    fn a_value_that_is_not_a_usable_base_is_refused_not_skipped() {
        let highest = DEFAULT_EPHEMERAL_FIRST - BLOCK_LEN;
        for bad in [
            "0",
            "1",
            "1023",
            "abc",
            "-1",
            "70000",
            "12000-12019",
            "65535",
        ] {
            let error = PortBlock::parse_below(Some(bad), DEFAULT_EPHEMERAL_FIRST).expect_err(bad);
            assert!(error.contains(BASE_ENV), "{bad}: {error}");
        }
        let at_the_limit =
            PortBlock::parse_below(Some(&highest.to_string()), DEFAULT_EPHEMERAL_FIRST)
                .expect("the highest base that fits");
        assert_eq!(at_the_limit.last(), DEFAULT_EPHEMERAL_FIRST - 1);
    }

    #[test]
    fn a_block_that_reaches_the_ephemeral_range_is_refused_at_startup() {
        // 32749 + 19 = 32768 is the first ephemeral port: the block's last port.
        for base in ["32749", "32768", "40000", "65516"] {
            let error = PortBlock::parse_below(Some(base), 32_768).expect_err(base);
            assert!(error.contains(BASE_ENV), "{base}: {error}");
            assert!(error.contains("ephemeral"), "{base}: {error}");
        }
        PortBlock::parse_below(Some("32748"), 32_768).expect("ends at 32767");
        // A host that moved the range lower moves the limit with it.
        assert!(PortBlock::parse_below(Some("12000"), 12_010).is_err());
        PortBlock::parse_below(Some("11990"), 12_010).expect("ends at 12009");
        // Nothing is claimed, so nothing is checked.
        PortBlock::parse_below(None, 1_024).expect("the CLI's own window");
    }

    #[test]
    fn an_ephemeral_range_with_no_room_for_a_block_says_so_instead_of_an_impossible_range() {
        // The highest base would be 1023, below the lowest allowed one (1024).
        for ephemeral_first in [1_043, 1_024, 20, 0] {
            let error = PortBlock::parse_below(Some("1024"), ephemeral_first).expect_err("no room");
            assert!(error.contains("no room"), "{ephemeral_first}: {error}");
            assert!(
                !error.contains("from 1024 to"),
                "{ephemeral_first}: {error}"
            );
        }
        PortBlock::parse_below(Some("1024"), 1_044).expect("1024..=1043 fits below 1044");
    }

    #[test]
    fn the_ephemeral_range_is_read_from_its_first_port() {
        assert_eq!(ephemeral_first_from(Some("32768\t60999\n")), 32_768);
        assert_eq!(ephemeral_first_from(Some("15000 61000")), 15_000);
        for unusable in [None, Some(""), Some("abc 1"), Some("0 5"), Some("70000 1")] {
            assert_eq!(ephemeral_first_from(unusable), DEFAULT_EPHEMERAL_FIRST);
        }
    }
}
