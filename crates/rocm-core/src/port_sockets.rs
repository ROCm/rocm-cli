// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! A text snapshot of every TCP socket on one local port, for the service log.
//!
//! A managed engine that fails to bind its port with `Address already in use`
//! leaves nothing behind to look at: the process that failed has exited, and a
//! socket in `TIME_WAIT` has no process at all. The snapshot is taken at the two
//! moments that bracket the engine's start (when the CLI hands the port over, and
//! when the engine adapter is about to spawn the server) and lands in the service
//! log next to the engine's own output, so the two can be read together.
//!
//! Linux only. It reads `/proc/net/tcp` and `/proc/net/tcp6` rather than running
//! `ss`, which the e2e lanes do not have, and names a holder by matching a
//! socket's inode against `/proc/<pid>/fd` of the processes it can read. A
//! `TIME_WAIT` socket has inode 0 and no holder. A process whose descriptors it
//! cannot read, another user's for one, is not reported: its sockets read as
//! "holder not found". The walk ends once every wanted socket has a holder, and
//! stops after `HOLDER_SCAN_BUDGET` with a line saying so.
//!
//! The e2e harness reads the same two files for its own failure reports
//! (`tcp_state_name`, `socket_address`, `sockets_where` and `is_proc_net_table` in
//! `tests/e2e-cucumber/src/host_state.rs`) and keeps its own copy of the parsing:
//! outside its tests the harness may not depend on this crate (see
//! `xtask/src/crate_edges.rs`), and it spells states the way `ss` does
//! (`TIME-WAIT`). The test `the_rocm_core_parser_reads_the_same_rows_as_this_one`
//! in `host_state.rs` holds the two equal for every state code and on the rows of
//! the fixtures it reads, malformed ones included.

#[cfg(any(target_os = "linux", test))]
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::net::{Ipv4Addr, Ipv6Addr};

/// How many `TIME_WAIT` rows the snapshot lists; the rest are only counted. The
/// count is what shows the pile rising, and a few rows show which peers they were
/// with.
#[cfg(any(target_os = "linux", test))]
const TIME_WAIT_ROWS_LISTED: usize = 5;

/// How many rows in any other state the snapshot lists. A port has a handful of
/// them; the cap keeps the text, which travels in an environment variable, small
/// however many sockets a host holds.
#[cfg(any(target_os = "linux", test))]
const OTHER_ROWS_LISTED: usize = 20;

/// What every line this module writes to a service log starts with.
///
/// A reader of the log that wants the engine's own lines leaves these out, as
/// `latest_meaningful_log_line` in `apps/rocm/src/serve_progress.rs` does.
pub const LOG_LINE_PREFIX: &str = "rocm: ";

/// The first line the vLLM adapter writes to its service log.
///
/// It says what the lines that start with [`LOG_LINE_PREFIX`] are, so a reader of
/// `rocm services logs` does not take them for the engine's output. It starts with
/// the prefix itself, so every reader that leaves rocm's lines out leaves this one
/// out too.
pub const LOG_HEAD_LEGEND: &str = "rocm: lines that start with `rocm: ` are written by rocm, not by the engine. \
They record what, if anything, held the engine's port around its launch and how the installed vLLM binds it; \
the engine's own output follows.";

/// One row of `/proc/net/tcp` or `/proc/net/tcp6` whose local port matched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SocketRow {
    /// Local address and port, as `127.0.0.1:11435` or `[::1]:11435`.
    pub local: String,
    /// Peer address and port; all zeros for a listener.
    pub remote: String,
    /// The TCP state, `LISTEN`, `TIME_WAIT`, `ESTABLISHED` and so on.
    pub state: &'static str,
    /// The socket's inode, which `/proc/<pid>/fd` names; 0 for a `TIME_WAIT`
    /// socket, which no process holds.
    pub inode: u64,
}

/// The kernel's name for the hex state in column `st` of `/proc/net/tcp`.
const fn state_name(hex: &str) -> &'static str {
    match u8::from_str_radix(hex, 16) {
        Ok(0x01) => "ESTABLISHED",
        Ok(0x02) => "SYN_SENT",
        Ok(0x03) => "SYN_RECV",
        Ok(0x04) => "FIN_WAIT1",
        Ok(0x05) => "FIN_WAIT2",
        Ok(0x06) => "TIME_WAIT",
        Ok(0x07) => "CLOSE",
        Ok(0x08) => "CLOSE_WAIT",
        Ok(0x09) => "LAST_ACK",
        Ok(0x0A) => "LISTEN",
        Ok(0x0B) => "CLOSING",
        Ok(0x0C) => "NEW_SYN_RECV",
        _ => "UNKNOWN",
    }
}

/// `0100007F:2CCB` (IPv4) or the 32-digit IPv6 form, as text and port.
///
/// The kernel prints each 32-bit word of the address in host byte order, which
/// is little-endian on every host this runs on, so each word's bytes are
/// reversed.
fn parse_endpoint(field: &str) -> Option<(String, u16)> {
    let (addr, port) = field.split_once(':')?;
    let port = u16::from_str_radix(port, 16).ok()?;
    if addr.len() != 8 && addr.len() != 32 {
        return None;
    }
    let words: Vec<u32> = (0..addr.len() / 8)
        .map(|i| u32::from_str_radix(addr.get(i * 8..i * 8 + 8)?, 16).ok())
        .collect::<Option<_>>()?;
    match words.as_slice() {
        [word] => Some((Ipv4Addr::from(word.swap_bytes()).to_string(), port)),
        [a, b, c, d] => {
            let mut octets = [0u8; 16];
            for (chunk, word) in octets.chunks_mut(4).zip([a, b, c, d]) {
                chunk.copy_from_slice(&word.swap_bytes().to_be_bytes());
            }
            Some((format!("[{}]", Ipv6Addr::from(octets)), port))
        }
        _ => None,
    }
}

/// The rows of one `/proc/net/tcp`-format file whose local port is `port`.
///
/// A line that does not parse is skipped, not an error: the snapshot is
/// diagnostic text and must not be the thing that fails a launch.
#[must_use]
pub fn parse_proc_net_tcp(text: &str, port: u16) -> Vec<SocketRow> {
    text.lines()
        .skip(1)
        .filter_map(|line| {
            let mut columns = line.split_whitespace();
            let _slot = columns.next()?;
            let (local, local_port) = parse_endpoint(columns.next()?)?;
            if local_port != port {
                return None;
            }
            let (remote, remote_port) = parse_endpoint(columns.next()?)?;
            let state = state_name(columns.next()?);
            // Skip tx/rx queue, timer, retransmits, uid and timeout; the inode follows.
            let inode = columns.nth(5)?.parse().ok()?;
            Some(SocketRow {
                local: format!("{local}:{local_port}"),
                remote: format!("{remote}:{remote_port}"),
                state,
                inode,
            })
        })
        .collect()
}

/// Whether `text` starts with the column header every `/proc/net/tcp*` file has,
/// so an empty file, a different layout or a sandboxed `/proc` is not read as a
/// table with no row on the port.
#[must_use]
pub fn is_socket_table(text: &str) -> bool {
    text.lines().next().is_some_and(|header| {
        header
            .split_whitespace()
            .take(2)
            .eq(["sl", "local_address"])
    })
}

/// `text` as one line: terminal control sequences and every control or format
/// character removed (the helper the rest of the crate uses for untrusted log
/// text), and the ends trimmed. A process's `comm` is its own to set, and
/// without this a name holding a newline could write a log line of its own.
#[cfg(any(target_os = "linux", test))]
fn one_line(text: &str) -> String {
    crate::terminal::strip_terminal_control_sequences(text)
        .trim()
        .to_owned()
}

/// The snapshot text for `rows`, with `holder_of` naming the process that holds
/// a socket's inode when it can.
///
/// Every state with a row is counted on the first line, so a pile of `TIME_WAIT`
/// sockets reads as a number. Rows that are not `TIME_WAIT` are listed, each with
/// its holder, up to [`OTHER_ROWS_LISTED`]; `TIME_WAIT` rows up to
/// [`TIME_WAIT_ROWS_LISTED`]. Rows in the other states that are not listed are
/// counted on a line of their own; the summary line has every state's total.
#[cfg(any(target_os = "linux", test))]
fn render_snapshot(
    port: u16,
    rows: &[SocketRow],
    holder_of: &dyn Fn(u64) -> Option<String>,
) -> String {
    if rows.is_empty() {
        return format!("port {port}: no TCP socket with this local port");
    }
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for row in rows {
        *counts.entry(row.state).or_default() += 1;
    }
    let summary = counts
        .iter()
        .map(|(state, count)| format!("{state} {count}"))
        .collect::<Vec<_>>()
        .join(", ");
    let mut text = format!("port {port}: {} TCP socket(s): {summary}", rows.len());
    let others: Vec<&SocketRow> = rows.iter().filter(|r| r.state != "TIME_WAIT").collect();
    for row in others.iter().take(OTHER_ROWS_LISTED) {
        let holder = if row.inode == 0 {
            "no inode".to_owned()
        } else {
            holder_of(row.inode).map_or_else(
                || {
                    format!(
                        "holder not found among the processes this one can read (inode {})",
                        row.inode
                    )
                },
                |holder| one_line(&holder),
            )
        };
        let _ = write!(
            text,
            "\n  {} {} -> {} [{holder}]",
            row.state, row.local, row.remote
        );
    }
    if others.len() > OTHER_ROWS_LISTED {
        let _ = write!(
            text,
            "\n  (+{} more not listed)",
            others.len() - OTHER_ROWS_LISTED
        );
    }
    for row in rows
        .iter()
        .filter(|row| row.state == "TIME_WAIT")
        .take(TIME_WAIT_ROWS_LISTED)
    {
        let _ = write!(text, "\n  TIME_WAIT {} -> {}", row.local, row.remote);
    }
    text
}

/// How long the walk of `/proc/<pid>/fd` that names holders may run. A snapshot is
/// taken in the middle of a launch, by the CLI between releasing the port lease and
/// spawning the engine and by the engine adapter just before it spawns the server,
/// so a host with very many processes must not hold either back for long.
#[cfg(any(target_os = "linux", test))]
const HOLDER_SCAN_BUDGET: std::time::Duration = std::time::Duration::from_secs(2);

/// What a walk of `/proc/<pid>/fd` found for the wanted inodes, and whether it
/// stopped at [`HOLDER_SCAN_BUDGET`] before it had looked everywhere.
#[cfg(any(target_os = "linux", test))]
#[derive(Default)]
struct HolderScan {
    found: BTreeMap<u64, String>,
    cut_short: bool,
}

/// The snapshot for `port`, reading the two socket tables through `read_file` and
/// the holders of the wanted inodes through `holders`.
///
/// A table that cannot be read is named in the text and is not "no socket": with
/// neither readable, the text says no table could be read at all. A missing
/// `tcp6` is not a failure, since a host with IPv6 off has none.
#[cfg(any(target_os = "linux", test))]
fn snapshot_with(
    read_file: &dyn Fn(&str) -> std::io::Result<String>,
    holders: &dyn Fn(&BTreeSet<u64>) -> HolderScan,
    port: u16,
) -> String {
    let mut rows = Vec::new();
    let mut unread = Vec::new();
    let mut tables_read = 0;
    for file in ["/proc/net/tcp", "/proc/net/tcp6"] {
        match read_file(file) {
            Ok(text) if is_socket_table(&text) => {
                tables_read += 1;
                rows.extend(parse_proc_net_tcp(&text, port));
            }
            Ok(_) => unread.push(format!("{file}: not a socket table")),
            Err(error)
                if file.ends_with("tcp6") && error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => unread.push(format!("{file}: {error}")),
        }
    }
    let wanted: BTreeSet<u64> = rows
        .iter()
        .filter(|row| row.state != "TIME_WAIT" && row.inode != 0)
        .take(OTHER_ROWS_LISTED)
        .map(|row| row.inode)
        .collect();
    // A scan of every process's descriptors, so only when a socket has an owner
    // to look for.
    let scan = if wanted.is_empty() {
        HolderScan::default()
    } else {
        holders(&wanted)
    };
    let mut text = if tables_read == 0 {
        format!("port {port}: no socket table could be read")
    } else {
        render_snapshot(port, &rows, &|inode| scan.found.get(&inode).cloned())
    };
    if scan.cut_short {
        let _ = write!(
            text,
            "\n  (the holder scan stopped after {} s, so a holder may be missing)",
            HOLDER_SCAN_BUDGET.as_secs()
        );
    }
    for failure in unread {
        let _ = write!(text, "\n  (could not read {failure})");
    }
    text
}

/// Every TCP socket whose local port is `port`, as text for a log.
///
/// Best effort, and never fails: a socket table that cannot be read is named in
/// the text, and a process that cannot be read is simply not among the holders
/// searched.
#[cfg(target_os = "linux")]
#[must_use]
pub fn port_socket_snapshot(port: u16) -> String {
    snapshot_with(
        &|file| std::fs::read_to_string(file),
        &holders_by_inode,
        port,
    )
}

/// [`port_socket_snapshot`] on a platform with no `/proc/net/tcp`.
#[cfg(not(target_os = "linux"))]
#[must_use]
pub fn port_socket_snapshot(port: u16) -> String {
    format!("port {port}: no socket snapshot on this platform")
}

/// The snapshot for `port` as a block of log lines, each starting `rocm: `, headed
/// by `moment` (what it was taken just before or after), ending in a newline.
///
/// Every line starts with [`LOG_LINE_PREFIX`].
#[must_use]
pub fn port_snapshot_log_block(port: u16, moment: &str) -> String {
    let mut block = format!("{LOG_LINE_PREFIX}socket snapshot, {moment}:");
    for line in port_socket_snapshot(port).lines() {
        let _ = write!(block, "\n{LOG_LINE_PREFIX}{}", line.trim_start());
    }
    block.push('\n');
    block
}

/// `pid=<n> comm=<name>` for each of the `wanted` socket inodes some readable
/// process holds open.
///
/// `comm` is another process's text and is passed on as it is: the renderer
/// makes every holder one line ([`one_line`]).
///
/// It ends as soon as every wanted inode has a holder, and at [`HOLDER_SCAN_BUDGET`]
/// with what it has, saying so in [`HolderScan::cut_short`].
#[cfg(target_os = "linux")]
fn holders_by_inode(wanted: &BTreeSet<u64>) -> HolderScan {
    holders_by_inode_within(wanted, HOLDER_SCAN_BUDGET)
}

/// [`holders_by_inode`] with the budget given, so a test can use a short one.
#[cfg(target_os = "linux")]
fn holders_by_inode_within(wanted: &BTreeSet<u64>, budget: std::time::Duration) -> HolderScan {
    let started = std::time::Instant::now();
    let mut scan = HolderScan::default();
    let Ok(procs) = std::fs::read_dir("/proc") else {
        return scan;
    };
    for entry in procs.flatten() {
        let name = entry.file_name();
        let Some(pid) = name
            .to_str()
            .filter(|n| n.bytes().all(|b| b.is_ascii_digit()))
        else {
            continue;
        };
        // Other users' descriptors are not readable; their sockets read as "holder not found".
        let Ok(fds) = std::fs::read_dir(entry.path().join("fd")) else {
            continue;
        };
        for fd in fds.flatten() {
            if started.elapsed() >= budget {
                scan.cut_short = true;
                return scan;
            }
            let Ok(target) = std::fs::read_link(fd.path()) else {
                continue;
            };
            let target = target.to_string_lossy();
            let Some(inode) = target
                .strip_prefix("socket:[")
                .and_then(|rest| rest.strip_suffix(']'))
                .and_then(|inode| inode.parse::<u64>().ok())
                .filter(|inode| wanted.contains(inode) && !scan.found.contains_key(inode))
            else {
                continue;
            };
            let comm = std::fs::read_to_string(entry.path().join("comm")).unwrap_or_default();
            scan.found
                .insert(inode, format!("pid={pid} comm={}", comm.trim_end()));
            if scan.found.len() == wanted.len() {
                return scan;
            }
        }
    }
    scan
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs on the non-Linux jobs, the only place the fallback is compiled in.
    #[cfg(not(target_os = "linux"))]
    #[test]
    fn a_platform_with_no_proc_says_so_in_one_line() {
        assert_eq!(
            port_socket_snapshot(11435),
            "port 11435: no socket snapshot on this platform"
        );
    }

    const HEADER: &str = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n";

    /// Two rows on port 11435 (`2CAB`: a listener and a `TIME_WAIT` socket) and one
    /// on port 11467 (`2CCB`), which a read of port 11435 must leave out.
    fn table() -> String {
        format!(
            "{HEADER}\
   0: 0100007F:2CAB 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 4242 1 0000000000000000 100 0 0 10 0\n\
   1: 0100007F:2CAB 0100007F:C350 06 00000000:00000000 03:0000047D 00000000     0        0 0 3 0000000000000000\n\
   2: 0100007F:2CCB 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 9999 1 0000000000000000 100 0 0 10 0\n"
        )
    }

    #[test]
    fn a_listener_and_a_time_wait_row_on_the_port_are_read_and_others_are_not() {
        let rows = parse_proc_net_tcp(&table(), 11435);
        assert_eq!(
            rows,
            vec![
                SocketRow {
                    local: "127.0.0.1:11435".into(),
                    remote: "0.0.0.0:0".into(),
                    state: "LISTEN",
                    inode: 4242,
                },
                SocketRow {
                    local: "127.0.0.1:11435".into(),
                    remote: "127.0.0.1:50000".into(),
                    state: "TIME_WAIT",
                    inode: 0,
                },
            ]
        );
    }

    #[test]
    fn an_ipv6_loopback_address_is_read_with_each_word_reversed() {
        // ::1 is printed as four host-order words, the last 0x01000000.
        let text = format!(
            "{HEADER}   0: 00000000000000000000000001000000:2CAB 00000000000000000000000000000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 7 1 0000000000000000 100 0 0 10 0\n"
        );
        let rows = parse_proc_net_tcp(&text, 11435);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].local, "[::1]:11435");
        assert_eq!(rows[0].remote, "[::]:0");
    }

    /// Three of `::1`'s four words are all zeros, so reversing or reordering them
    /// changes nothing and the loopback test cannot show a parser that gets that
    /// wrong. Here all four words differ (`2001:db8:1:2:3:4:5:6`), and a
    /// dual-stack listener's IPv4-mapped form is read too.
    #[test]
    fn an_ipv6_address_is_read_word_by_word_in_order() {
        let row = |local: &str, remote: &str, port: &str| {
            format!(
                "   0: {local}:{port} {remote}:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 7 1 0000000000000000 100 0 0 10 0\n"
            )
        };
        let text = format!(
            "{HEADER}{}{}",
            row(
                "B80D0120020001000400030006000500",
                "0000000000000000FFFF00000100007F",
                "2EE0"
            ),
            row(
                "0000000000000000FFFF00000100007F",
                "B80D0120000000000000000001000000",
                "2EE1"
            ),
        );
        let rows = parse_proc_net_tcp(&text, 12_000);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].local, "[2001:db8:1:2:3:4:5:6]:12000");
        assert_eq!(rows[0].remote, "[::ffff:127.0.0.1]:0");
        let rows = parse_proc_net_tcp(&text, 12_001);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].local, "[::ffff:127.0.0.1]:12001");
        assert_eq!(rows[0].remote, "[2001:db8::1]:0");
    }

    #[test]
    fn a_line_that_does_not_parse_is_skipped() {
        let text = format!("{HEADER}garbage\n   0: nonsense\n");
        assert!(parse_proc_net_tcp(&text, 11435).is_empty());
        assert!(parse_proc_net_tcp("", 11435).is_empty());
    }

    #[test]
    fn the_snapshot_counts_every_state_names_holders_and_caps_the_time_wait_rows() {
        let time_wait = |peer: u16| SocketRow {
            local: "127.0.0.1:11435".into(),
            remote: format!("127.0.0.1:{peer}"),
            state: "TIME_WAIT",
            inode: 0,
        };
        let mut rows = vec![SocketRow {
            local: "127.0.0.1:11435".into(),
            remote: "0.0.0.0:0".into(),
            state: "LISTEN",
            inode: 4242,
        }];
        rows.extend((0..8).map(|n| time_wait(50000 + n)));
        let text = render_snapshot(11435, &rows, &|inode| {
            (inode == 4242).then(|| "pid=7 comm=python3".to_owned())
        });
        assert!(
            text.starts_with("port 11435: 9 TCP socket(s): LISTEN 1, TIME_WAIT 8"),
            "{text}"
        );
        assert!(
            text.contains("LISTEN 127.0.0.1:11435 -> 0.0.0.0:0 [pid=7 comm=python3]"),
            "{text}"
        );
        assert_eq!(
            text.matches("\n  TIME_WAIT ").count(),
            TIME_WAIT_ROWS_LISTED
        );
    }

    #[test]
    fn rows_in_other_states_are_capped_and_the_rest_are_counted() {
        let rows: Vec<SocketRow> = (0..OTHER_ROWS_LISTED + 3)
            .map(|n| SocketRow {
                local: "127.0.0.1:11435".into(),
                remote: format!("127.0.0.1:{}", 40000 + n),
                state: "ESTABLISHED",
                inode: 100 + n as u64,
            })
            .collect();
        let text = render_snapshot(11435, &rows, &|_| None);
        assert_eq!(text.matches("\n  ESTABLISHED ").count(), OTHER_ROWS_LISTED);
        assert!(text.ends_with("\n  (+3 more not listed)"), "{text}");
        // However many sockets a host holds, the text stays small enough to
        // travel in an environment variable.
        assert!(text.len() < 8 * 1024, "{} bytes", text.len());
    }

    #[test]
    fn a_socket_with_no_findable_holder_says_so_and_an_empty_port_says_so() {
        let row = SocketRow {
            local: "127.0.0.1:1".into(),
            remote: "0.0.0.0:0".into(),
            state: "LISTEN",
            inode: 55,
        };
        let text = render_snapshot(1, &[row], &|_| None);
        assert!(
            text.contains("[holder not found among the processes this one can read (inode 55)]"),
            "{text}"
        );
        assert_eq!(
            render_snapshot(1, &[], &|_| None),
            "port 1: no TCP socket with this local port"
        );
    }

    fn no_holders(_: &BTreeSet<u64>) -> HolderScan {
        HolderScan::default()
    }

    /// A host whose `tcp` table is [`table`] and which has no `tcp6` one.
    fn only_v4(file: &str) -> std::io::Result<String> {
        match file {
            "/proc/net/tcp" => Ok(table()),
            _ => Err(std::io::Error::from(std::io::ErrorKind::NotFound)),
        }
    }

    #[test]
    fn tables_that_cannot_be_read_are_not_reported_as_an_empty_port() {
        let text = snapshot_with(
            &|_| Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied)),
            &no_holders,
            11435,
        );
        assert!(
            text.starts_with("port 11435: no socket table could be read"),
            "{text}"
        );
        assert!(!text.contains("no TCP socket"), "{text}");
        assert!(text.contains("(could not read /proc/net/tcp: "), "{text}");
        assert!(text.contains("(could not read /proc/net/tcp6: "), "{text}");
    }

    #[test]
    fn a_host_with_no_tcp6_table_is_not_a_failure() {
        let text = snapshot_with(&only_v4, &no_holders, 11435);
        assert!(text.contains("LISTEN 1, TIME_WAIT 1"), "{text}");
        assert!(!text.contains("could not read"), "{text}");
        // A missing `tcp` table, which every Linux host has, is one.
        let text = snapshot_with(
            &|file| match file {
                "/proc/net/tcp6" => Ok(table()),
                _ => Err(std::io::Error::from(std::io::ErrorKind::NotFound)),
            },
            &no_holders,
            11435,
        );
        assert!(text.contains("(could not read /proc/net/tcp: "), "{text}");
    }

    #[test]
    fn only_the_inodes_a_row_needs_are_looked_up() {
        let asked = std::cell::RefCell::new(BTreeSet::new());
        let text = snapshot_with(
            &only_v4,
            &|wanted| {
                asked.borrow_mut().extend(wanted.iter().copied());
                HolderScan {
                    found: BTreeMap::from([(4242, "pid=7 comm=python3".to_owned())]),
                    cut_short: false,
                }
            },
            11435,
        );
        assert!(text.contains("[pid=7 comm=python3]"), "{text}");
        assert!(!text.contains("holder scan stopped"), "{text}");
        // The listener's inode and no other: not the TIME_WAIT row's 0, not the
        // other port's 9999.
        assert_eq!(*asked.borrow(), BTreeSet::from([4242]));
    }

    #[test]
    fn a_holder_scan_that_stopped_early_says_so_instead_of_reading_as_complete() {
        let text = snapshot_with(
            &only_v4,
            &|_| HolderScan {
                found: BTreeMap::new(),
                cut_short: true,
            },
            11435,
        );
        assert!(
            text.contains("(the holder scan stopped after 2 s, so a holder may be missing)"),
            "{text}"
        );
        assert!(
            text.contains("holder not found among the processes this one can read"),
            "{text}"
        );
    }

    /// Against the real kernel: with room to run, the walk names this process as the
    /// holder of a listener it owns and does not report itself cut short; with none,
    /// it stops at once and says so.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_holder_walk_stops_at_its_budget_and_otherwise_finishes() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let table = std::fs::read_to_string("/proc/net/tcp").expect("read /proc/net/tcp");
        let rows = parse_proc_net_tcp(&table, port);
        let inode = rows.first().expect("the listener is in the table").inode;
        let wanted = BTreeSet::from([inode]);

        let scan = holders_by_inode_within(&wanted, std::time::Duration::from_mins(1));
        assert!(!scan.cut_short);
        let holder = scan.found.get(&inode).expect("the listener has a holder");
        assert!(
            holder.starts_with(&format!("pid={} ", std::process::id())),
            "{holder}"
        );

        let scan = holders_by_inode_within(&wanted, std::time::Duration::ZERO);
        assert!(scan.cut_short);
        assert!(scan.found.is_empty(), "{:?}", scan.found);
    }

    #[test]
    fn the_log_block_prefixes_every_line_and_names_the_moment() {
        let text = port_snapshot_log_block(1, "before the engine spawns");
        assert!(
            text.starts_with("rocm: socket snapshot, before the engine spawns:\nrocm: port 1: "),
            "{text}"
        );
        assert!(
            text.lines().all(|line| line.starts_with("rocm: ")),
            "{text}"
        );
        assert!(text.ends_with('\n'), "{text}");
    }

    /// Against the real kernel: a listener this process holds is found, with this
    /// process as its holder.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_listener_held_by_this_process_is_named_with_its_pid() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let text = port_socket_snapshot(port);
        let pid = std::process::id();
        assert!(text.contains("LISTEN 1"), "{text}");
        assert!(text.contains(&format!("pid={pid} ")), "{text}");
    }

    /// A holder's name is another process's text: a newline or an escape sequence
    /// in it must not write a log line of its own, or recolour one.
    #[test]
    fn a_holder_name_with_a_newline_cannot_forge_a_log_line() {
        let row = SocketRow {
            local: "127.0.0.1:1".into(),
            remote: "0.0.0.0:0".into(),
            state: "LISTEN",
            inode: 55,
        };
        let text = render_snapshot(1, &[row], &|_| {
            Some("pid=7 comm=a\nrocm: forged\u{1b}[31m\u{202e}x\n".to_owned())
        });
        assert!(text.contains("[pid=7 comm=arocm: forgedx]"), "{text}");
        assert_eq!(text.lines().count(), 2, "{text}");
    }

    #[test]
    fn a_file_that_is_not_a_socket_table_is_not_read_as_an_empty_port() {
        let text = snapshot_with(&|_| Ok(String::new()), &no_holders, 11435);
        assert!(
            text.starts_with("port 11435: no socket table could be read"),
            "{text}"
        );
        assert!(
            text.contains("(could not read /proc/net/tcp: not a socket table)"),
            "{text}"
        );
        // An address that is neither an IPv4 nor an IPv6 length is not a row.
        let bad = format!(
            "{HEADER}   0: 0100007F0:2CAB 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 4242 1 0\n"
        );
        assert!(parse_proc_net_tcp(&bad, 11435).is_empty());
    }
}
