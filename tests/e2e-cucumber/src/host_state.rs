// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! A snapshot of the sockets on the serve ports and the engine processes that
//! are alive, for failure reports and the teardown audit.
//!
//! A serve step that fails because a port or the device is still held sees the
//! client side of it. The holder is usually gone by the time the report is
//! written, so the report needs a listing taken *before* the launch and another
//! taken at the moment of failure; the difference between them is the evidence.
//! A socket row names its state, addresses, uid and inode, and the process that
//! holds it where the scan of `/proc/<pid>/fd` finds one (`owner=`): a lingering
//! `TIME-WAIT` socket has none, and a row says so rather than leaving the reader
//! to guess. The process list beside it names the engines. The helper
//! [`port_holders`](crate::serve_log::port_holders) answers the narrower question
//! of who holds one port that stayed unusable, with `ss` and `fuser` and then
//! [`port_listing`], the same `/proc` reader for that one port.
//!
//! The parsing is separate from the probing so it is tested on fixed text:
//! [`snapshot`] takes its file reader and probe runner as arguments, and
//! [`capture`] runs it for real on Linux. The sockets come from the kernel's own
//! files because `ss` may not be installed (a lane's `host-state.log` reported
//! `could not run ss: No such file or directory` for each entry). A probe that
//! could not be read is a [`Reading::Unread`] with its reason rather than an
//! empty list, so a missing tool is not read as "nothing is running"; other
//! platforms report both probes unread.

use crate::port_block::{DEFAULT_BASE, PortBlock, UNCLAIMED_SCAN_LAST};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The ports `rocm serve` scans when `--port` is omitted: `AUTO_PORT_FIRST`
/// through `AUTO_PORT_LAST` in `apps/rocm/src/serve_port.rs`. Built from the
/// harness's `DEFAULT_BASE` and `UNCLAIMED_SCAN_LAST` in `port_block.rs`, which
/// `harness_names_match_the_cli_constants` there ties to the CLI's own constants.
///
/// Only a diagnostic filter: a value that drifted from the product would narrow
/// the listing, not change any scenario's outcome. A lane that claims a port
/// block (`E2E_PORT_BASE`, see [`PortBlock`]) has its block watched as well, since
/// its serves do not use these ports.
const SERVE_PORTS: std::ops::RangeInclusive<u16> = DEFAULT_BASE..=UNCLAIMED_SCAN_LAST;

/// Other ports a scenario's engine or the CLI's built-in assistant can hold:
/// vLLM's own default, where the assistant used to listen
/// (`UNCLAIMED_ASSISTANT_PORT` in `port_block.rs`, which `PortBlock::cleanup_ports`
/// still frees on an unclaimed lane) and Lemonade's router.
const OTHER_ENGINE_PORTS: [u16; 3] = [8000, 8001, 13305];

/// A process whose command line contains one of these is listed. Engines show
/// up under the name of their server (`vllm`, its `EngineCore` child, `lemond`,
/// `lemonade`, `llama-server`) and ROCm's own supervisors under `rocmd` or
/// `rocm-engine`.
const ENGINE_MARKERS: [&str; 7] = [
    "vllm",
    "EngineCore",
    "lemond",
    "lemonade",
    "llama-server",
    "rocmd",
    "rocm-engine",
];

/// Longest line kept from `ps`: a vLLM command line can run to kilobytes.
const MAX_LINE_CHARS: usize = 240;

/// How long the `ps` probe runs before it is killed; it answers in milliseconds
/// on a healthy host.
#[cfg(target_os = "linux")]
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// How long a finished or killed probe gets for its output pipes to close.
#[cfg(target_os = "linux")]
const PROBE_DRAIN_GRACE: Duration = Duration::from_secs(1);

/// What one probe found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reading {
    /// The probe ran; the rows it kept, possibly none.
    Rows(Vec<String>),
    /// The probe could not be read, and why. This is not "none".
    Unread(String),
}

impl Reading {
    /// The rows found; empty for an unread probe.
    #[must_use]
    fn rows(&self) -> &[String] {
        match self {
            Self::Rows(rows) => rows,
            Self::Unread(_) => &[],
        }
    }

    fn render(&self) -> String {
        match self {
            Self::Rows(rows) if rows.is_empty() => "    none".to_owned(),
            Self::Rows(rows) => rows
                .iter()
                .map(|row| format!("    {row}"))
                .collect::<Vec<_>>()
                .join("\n"),
            Self::Unread(reason) => format!("    not read: {reason}"),
        }
    }
}

/// What was listening and running at one moment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostState {
    /// Seconds since the Unix epoch when the snapshot was taken.
    pub taken_at_unix_secs: u64,
    /// TCP sockets from `/proc/net/tcp` and `/proc/net/tcp6` whose local port is
    /// a watched one, every socket state: a `TIME-WAIT` row has no process behind
    /// it (its inode is 0) and still blocks a bind.
    pub listeners: Reading,
    /// `ps` rows (pid, parent, state, age in seconds, command line) of live engine
    /// processes; unreaped (zombie) ones are left out.
    pub processes: Reading,
}

impl HostState {
    /// Whether an engine process or a socket that is still in use was found. A
    /// run with neither is not worth a line in the teardown audit.
    ///
    /// A `TIME-WAIT` row does not count: any scenario that served a request
    /// leaves one on its port for a minute after a clean stop, so counting it
    /// would record nearly every serve. It is still listed when something else
    /// qualifies the entry, and the listings taken before a launch and at a
    /// failure show it either way.
    #[must_use]
    fn has_findings(&self) -> bool {
        !self.processes.rows().is_empty()
            || self
                .listeners
                .rows()
                .iter()
                .any(|row| !row.starts_with(TIME_WAIT))
    }

    /// Whether either probe could not be read. A host nobody could look at is not
    /// a quiet one, so [`teardown_audit_entry`] records it too (on Linux, the one
    /// platform the probes exist for).
    const fn any_unread(&self) -> bool {
        matches!(self.listeners, Reading::Unread(_)) || matches!(self.processes, Reading::Unread(_))
    }

    /// The snapshot as report text, under `label` (for example `before launch`).
    #[must_use]
    pub fn render(&self, label: &str) -> String {
        format!(
            "host state {label} (unix {}s)\n  listeners on {}-{}{} and {}:\n{}\n  engine processes \
             (pid ppid state age_s command):\n{}",
            self.taken_at_unix_secs,
            SERVE_PORTS.start(),
            SERVE_PORTS.end(),
            claimed_block_note(),
            OTHER_ENGINE_PORTS.map(|port| port.to_string()).join(", "),
            render_listeners(&self.listeners),
            self.processes.render(),
        )
    }
}

/// A snapshot in which neither probe could be read, for `reason`.
#[must_use]
fn unread(reason: &str) -> HostState {
    HostState {
        taken_at_unix_secs: now_unix_secs(),
        listeners: Reading::Unread(reason.to_owned()),
        processes: Reading::Unread(reason.to_owned()),
    }
}

/// Whether a serve can use `port`: one of the ports `rocm serve` scans, or one
/// an engine or the built-in assistant holds.
#[must_use]
fn is_watched_port(port: u16) -> bool {
    is_watched_port_in(port, PortBlock::current())
}

/// [`is_watched_port`] for a given block, so a claimed one can be tested.
fn is_watched_port_in(port: u16, block: PortBlock) -> bool {
    SERVE_PORTS.contains(&port) || OTHER_ENGINE_PORTS.contains(&port) || block.contains(port)
}

/// `, <first>-<last>` naming the lane's block when it lies outside
/// [`SERVE_PORTS`], else nothing, so the report says which ports were watched.
fn claimed_block_note() -> String {
    claimed_block_note_for(PortBlock::current())
}

/// [`claimed_block_note`] for a given block.
fn claimed_block_note_for(block: PortBlock) -> String {
    if SERVE_PORTS.contains(&block.base()) && SERVE_PORTS.contains(&block.last()) {
        String::new()
    } else {
        format!(", {}-{}", block.base(), block.last())
    }
}

/// The state name of a socket that lingers after its owner closed it. It holds
/// a port against a bind but belongs to no process.
const TIME_WAIT: &str = "TIME-WAIT";

/// The state a `/proc/net/tcp` row's `st` column (hex) stands for.
///
/// This, `socket_address` and `sockets_where` below are a copy of the parser in
/// `rocm_core::port_sockets`, which cannot be a dependency of this library; the test
/// `the_rocm_core_parser_reads_the_same_rows_as_this_one` holds the two equal for
/// every state code and for the rows of its fixtures.
fn tcp_state_name(code: &str) -> &'static str {
    match code {
        "01" => "ESTAB",
        "02" => "SYN-SENT",
        "03" => "SYN-RECV",
        "04" => "FIN-WAIT1",
        "05" => "FIN-WAIT2",
        "06" => TIME_WAIT,
        "07" => "CLOSE",
        "08" => "CLOSE-WAIT",
        "09" => "LAST-ACK",
        "0A" => "LISTEN",
        "0B" => "CLOSING",
        "0C" => "NEW-SYN-RECV",
        _ => "UNKNOWN",
    }
}

/// An address column of `/proc/net/tcp` or `/proc/net/tcp6` (`<hex address>:<hex
/// port>`) as text and port.
///
/// The kernel prints each 32-bit word of the address in host byte order, so on
/// the little-endian hosts this runs on `0100007F` is `127.0.0.1`, and an IPv6
/// address is four such words.
fn socket_address(field: &str) -> Option<(String, u16)> {
    let (address, port) = field.split_once(':')?;
    let port = u16::from_str_radix(port, 16).ok()?;
    let word = |hex: &str| u32::from_str_radix(hex, 16).ok();
    match address.len() {
        8 => {
            let ip = std::net::Ipv4Addr::from(word(address)?.to_le_bytes());
            Some((format!("{ip}:{port}"), port))
        }
        32 => {
            let mut bytes = [0_u8; 16];
            for (index, chunk) in address.as_bytes().chunks(8).enumerate() {
                let hex = std::str::from_utf8(chunk).ok()?;
                bytes[index * 4..index * 4 + 4].copy_from_slice(&word(hex)?.to_le_bytes());
            }
            let ip = std::net::Ipv6Addr::from(bytes);
            Some((format!("[{ip}]:{port}"), port))
        }
        _ => None,
    }
}

fn truncated(line: &str) -> String {
    let line = line.trim();
    if line.chars().count() <= MAX_LINE_CHARS {
        return line.to_owned();
    }
    let kept: String = line.chars().take(MAX_LINE_CHARS).collect();
    format!("{kept}…")
}

/// The rows of a `/proc/net/tcp` or `/proc/net/tcp6` file whose *local* port
/// satisfies `watch`, each as `<state> <local> peer <remote> uid=<n> inode=<n>`.
///
/// A client connection to a watched port has that port in the remote column only
/// and is left out: it is not what holds the port. The header row has no hex
/// address, so it never matches.
fn sockets_where(proc_net: &str, watch: &dyn Fn(u16) -> bool) -> Vec<String> {
    proc_net
        .lines()
        .filter_map(|row| {
            let fields: Vec<&str> = row.split_whitespace().collect();
            let (local, remote, state) = (fields.get(1)?, fields.get(2)?, fields.get(3)?);
            let (uid, inode) = (fields.get(7)?, fields.get(9)?);
            let (local, local_port) = socket_address(local)?;
            if !watch(local_port) {
                return None;
            }
            let (remote, _) = socket_address(remote)?;
            Some(truncated(&format!(
                "{} {local} peer {remote} uid={uid} inode={inode}",
                tcp_state_name(state)
            )))
        })
        .collect()
}

/// Whether `text` starts with the column header every `/proc/net/tcp*` file has.
///
/// Anything else (empty, a different layout, a sandboxed `/proc`) is not a table
/// that was read and found empty.
///
/// A copy of `rocm_core::port_sockets::is_socket_table`, held equal to it by
/// `the_rocm_core_parser_reads_the_same_rows_as_this_one`.
fn is_proc_net_table(text: &str) -> bool {
    text.lines().next().is_some_and(|header| {
        header
            .split_whitespace()
            .take(2)
            .eq(["sl", "local_address"])
    })
}

/// The sockets of both address families, read through `read`.
///
/// IPv4 is required: a failure to read it, or a file that is not a socket table,
/// leaves the listing unread. IPv6 is absent where the kernel has it disabled, so
/// only a missing file is skipped there; any other failure leaves the listing
/// unread too, since a dual-stack listener would otherwise be reported as none.
fn sockets_reading(read: &FileReader, watch: &dyn Fn(u16) -> bool) -> Reading {
    let v4 = match read(PROC_NET_TCP) {
        Ok(text) => text,
        Err(error) => return Reading::Unread(format!("could not read {PROC_NET_TCP}: {error}")),
    };
    if !is_proc_net_table(&v4) {
        return Reading::Unread(format!("{PROC_NET_TCP} is not a socket table"));
    }
    let mut rows = sockets_where(&v4, watch);
    match read(PROC_NET_TCP6) {
        Ok(v6) if is_proc_net_table(&v6) => rows.extend(sockets_where(&v6, watch)),
        Ok(_) => return Reading::Unread(format!("{PROC_NET_TCP6} is not a socket table")),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Reading::Unread(format!("could not read {PROC_NET_TCP6}: {error}")),
    }
    Reading::Rows(rows)
}

/// The kernel's table of IPv4 TCP sockets.
const PROC_NET_TCP: &str = "/proc/net/tcp";

/// The kernel's table of IPv6 TCP sockets.
const PROC_NET_TCP6: &str = "/proc/net/tcp6";

/// The columns [`snapshot`] asks `ps` for. [`engine_process_lines`] reads the
/// state from the column at [`PS_STATE_COLUMN`], so the two move together.
const PS_COLUMNS: &str = "pid,ppid,stat,etimes,args";

/// Where `stat` sits in [`PS_COLUMNS`], counting from zero.
const PS_STATE_COLUMN: usize = 2;

/// Whether a `ps` row is a zombie: an exited process its parent has not reaped.
/// It still has a row (and a name that can match an engine marker, as in
/// `[vllm] <defunct>`) but holds no socket and no device memory, so it is not a
/// leftover engine.
fn is_zombie(row: &str) -> bool {
    row.split_whitespace()
        .nth(PS_STATE_COLUMN)
        .is_some_and(|state| state.starts_with('Z'))
}

/// The rows of `ps -eo` [`PS_COLUMNS`] output that belong to a live engine or to
/// ROCm's supervisors.
fn engine_process_lines(ps_output: &str) -> Vec<String> {
    ps_output
        .lines()
        .filter(|row| !is_zombie(row))
        .filter(|row| ENGINE_MARKERS.iter().any(|marker| row.contains(marker)))
        .map(truncated)
        .collect()
}

/// A probe runner: runs a program with arguments and returns its stdout, or why
/// it could not be read.
type ProbeRunner = dyn Fn(&str, &[&str]) -> Result<String, String>;

/// A file reader: returns a file's text, or the I/O error that stopped it.
type FileReader = dyn Fn(&str) -> std::io::Result<String>;

/// Read the sockets through `read` and the processes through `run`, keeping the
/// sockets whose local port satisfies `watch`.
///
/// Both are arguments so a test can feed fixed output and so a failed probe is
/// exercised on every platform; [`capture`] passes the real ones.
#[must_use]
fn snapshot(run: &ProbeRunner, read: &FileReader, watch: &dyn Fn(u16) -> bool) -> HostState {
    let processes = match run("ps", &["-eo", PS_COLUMNS]) {
        Ok(text) => Reading::Rows(engine_process_lines(&text)),
        Err(reason) => Reading::Unread(reason),
    };
    HostState {
        taken_at_unix_secs: now_unix_secs(),
        listeners: sockets_reading(read, watch),
        processes,
    }
}

#[cfg(target_os = "linux")]
fn read_proc_file(path: &str) -> std::io::Result<String> {
    std::fs::read_to_string(path)
}

#[cfg(target_os = "linux")]
fn run_probe(program: &str, args: &[&str]) -> Result<String, String> {
    use crate::capability::Finished;
    let mut command = std::process::Command::new(program);
    command.args(args);
    match crate::capability::output_within(command, PROBE_TIMEOUT, PROBE_DRAIN_GRACE) {
        Err(error) => Err(format!("could not run {program}: {error}")),
        Ok(Finished::WaitFailed(error)) => {
            Err(format!("{program} could not be waited on: {error}"))
        }
        Ok(Finished::TimedOut { .. }) => Err(format!(
            "{program} did not exit within {PROBE_TIMEOUT:?} and was killed"
        )),
        Ok(Finished::Exited {
            output,
            stdout_drained: false,
        }) if output.status.success() => Err(format!(
            "{program} exited but its output was still open {PROBE_DRAIN_GRACE:?} later, so the \
             listing may be cut short"
        )),
        Ok(Finished::Exited { output, .. }) if output.status.success() => {
            Ok(String::from_utf8_lossy(&output.stdout).into_owned())
        }
        Ok(Finished::Exited { output, .. }) => Err(format!(
            "{program} exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )),
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

/// [`snapshot`] with the ports a serve can use ([`is_watched_port`]).
///
/// This is what [`capture`] takes, with the probe runner and file reader left to
/// the caller so a test can check that filter against fixed output.
#[must_use]
fn capture_with(run: &ProbeRunner, read: &FileReader) -> HostState {
    snapshot(run, read, &is_watched_port)
}

/// Take a snapshot now.
///
/// Blocks its thread for the probes (bounded, a few milliseconds when healthy);
/// async callers use [`capture_async`], and [`audit_teardown_in_background`]
/// runs it on a thread of its own. Linux only: elsewhere both probes are
/// reported unread.
#[must_use]
fn capture() -> HostState {
    let state = capture_with(&run_probe, &read_proc_file);
    HostState {
        listeners: annotate_listeners(
            state.listeners,
            Path::new(PROC_ROOT),
            Instant::now() + OWNER_SCAN_BUDGET,
        ),
        ..state
    }
}

#[cfg(not(target_os = "linux"))]
const LINUX_ONLY: &str = "the listing reads /proc and `ps`, which this harness runs on Linux only";

#[cfg(not(target_os = "linux"))]
fn read_proc_file(_path: &str) -> std::io::Result<String> {
    Err(std::io::Error::other(LINUX_ONLY))
}

#[cfg(not(target_os = "linux"))]
fn run_probe(_program: &str, _args: &[&str]) -> Result<String, String> {
    Err(LINUX_ONLY.to_owned())
}

/// [`capture`] off the async worker.
pub async fn capture_async() -> HostState {
    match tokio::task::spawn_blocking(capture).await {
        Ok(state) => state,
        Err(error) => unread(&format!("the snapshot did not complete: {error}")),
    }
}

/// The kernel's process table.
const PROC_ROOT: &str = "/proc";

/// How long the owner scan may run. It lists every process's descriptor table,
/// which takes milliseconds on a healthy host and must not hold up a failure
/// report on a stalled one. [`scan_owners`] checks it between descriptors.
const OWNER_SCAN_BUDGET: Duration = Duration::from_secs(2);

/// The most processes quoted for one socket, so a listener that a pool of
/// workers inherited cannot make one row unbounded.
const MAX_OWNERS_PER_SOCKET: usize = 4;

/// The inode a `/proc/<pid>/fd/<n>` link names when the descriptor is a socket:
/// `socket:[12345]` is inode 12345.
fn socket_inode(link: &str) -> Option<u64> {
    link.strip_prefix("socket:[")?
        .strip_suffix(']')?
        .parse()
        .ok()
}

/// The inode a row of [`sockets_where`] ends with (`inode=<n>`).
fn inode_of(row: &str) -> Option<u64> {
    row.split_whitespace()
        .find_map(|field| field.strip_prefix("inode="))?
        .parse()
        .ok()
}

/// Which processes have which of a set of sockets open.
#[derive(Debug, Default, PartialEq, Eq)]
struct SocketOwners {
    /// `pid (command)` of the processes holding each inode, at most
    /// [`MAX_OWNERS_PER_SOCKET`] of them and then a `…`.
    holders: BTreeMap<u64, Vec<String>>,
    /// Processes whose descriptor table could not be listed, or had a descriptor
    /// that could not be read, so a socket they hold might not be found, and
    /// process-table entries that could not be read. A process or descriptor that
    /// vanished during the scan is not counted: it holds nothing now.
    unreadable: usize,
    /// Whether the scan stopped at its deadline before it had seen every
    /// descriptor of every process.
    cut_short: bool,
}

/// The command name in a process's directory of the process table, or `?`.
fn command_name(process_dir: &Path) -> String {
    std::fs::read_to_string(process_dir.join("comm"))
        .map(|name| name.trim().to_owned())
        .ok()
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "?".to_owned())
}

/// Find the processes that hold the sockets `wanted` (by inode), by listing
/// `<proc_root>/<pid>/fd` for every process.
///
/// This is what `ss -p` and `fuser` do, without needing either installed: the
/// MI325X queue lane has neither. `proc_root` is an argument so a test can plant
/// a process table, and `deadline` bounds the scan.
///
/// The deadline is checked before each process and before each descriptor, so one
/// process with a very large table cannot run past it; a single blocked system
/// call is not interrupted. Every process is named once per socket however many
/// descriptors it holds for it. An entry that cannot be read is counted as
/// unreadable, except one that vanished (`NotFound`: the process or descriptor
/// closed during the scan and holds nothing now). With `hidepid=2` on `/proc` the
/// processes of other users are not listed at all, so a socket one of them holds
/// is reported as having no owner without being counted as unreadable, as in
/// `lemond_processes_in` in [`crate::lemonade_runtime_evidence`].
///
/// # Errors
/// The reason `proc_root` itself could not be listed.
fn socket_owners(
    proc_root: &Path,
    wanted: &BTreeSet<u64>,
    deadline: Instant,
) -> Result<SocketOwners, String> {
    scan_owners(proc_root, wanted, deadline, &|link| {
        std::fs::read_link(link)
    })
}

/// [`socket_owners`] with the function that reads where a descriptor link points
/// given, so a test can make one fail the way a denied or vanished descriptor
/// does.
fn scan_owners(
    proc_root: &Path,
    wanted: &BTreeSet<u64>,
    deadline: Instant,
    read_link: &dyn Fn(&Path) -> std::io::Result<PathBuf>,
) -> Result<SocketOwners, String> {
    let processes = std::fs::read_dir(proc_root)
        .map_err(|error| format!("could not read {}: {error}", proc_root.display()))?;
    let mut owners = SocketOwners::default();
    for entry in processes {
        let Ok(process) = entry else {
            // An entry that could not be read may have been a process that holds
            // the socket, and its pid is not known.
            owners.unreadable += 1;
            continue;
        };
        let Some(pid) = process
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<u32>().ok())
        else {
            continue;
        };
        if Instant::now() >= deadline {
            owners.cut_short = true;
            break;
        }
        let descriptors = match std::fs::read_dir(process.path().join("fd")) {
            Ok(descriptors) => descriptors,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => {
                owners.unreadable += 1;
                continue;
            }
        };
        let mut held = BTreeSet::new();
        let mut incomplete = false;
        for descriptor in descriptors {
            if Instant::now() >= deadline {
                owners.cut_short = true;
                break;
            }
            let link = match descriptor.and_then(|entry| read_link(&entry.path())) {
                Ok(link) => link,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(_) => {
                    incomplete = true;
                    continue;
                }
            };
            if let Some(inode) = link.to_str().and_then(socket_inode)
                && wanted.contains(&inode)
            {
                held.insert(inode);
            }
        }
        if incomplete {
            owners.unreadable += 1;
        }
        if !held.is_empty() {
            let label = format!("pid {pid} ({})", command_name(&process.path()));
            for inode in held {
                let holders = owners.holders.entry(inode).or_default();
                if holders.len() < MAX_OWNERS_PER_SOCKET {
                    holders.push(label.clone());
                } else if holders.len() == MAX_OWNERS_PER_SOCKET {
                    holders.push("…".to_owned());
                }
            }
        }
        if owners.cut_short {
            break;
        }
    }
    Ok(owners)
}

/// What to say about the owner of the socket with `inode`.
///
/// Every outcome says what was and was not established: a lingering socket has
/// no owner at all, a socket nobody was found holding is different from one the
/// scan could not have found, and a scan that could not run says so.
fn owner_note(inode: u64, owners: &Result<SocketOwners, String>) -> String {
    if inode == 0 {
        return "none (lingering socket, no process behind it)".to_owned();
    }
    let owners = match owners {
        Ok(owners) => owners,
        Err(reason) => return format!("not read ({reason})"),
    };
    if let Some(holders) = owners.holders.get(&inode) {
        return holders.join(", ");
    }
    if owners.unreadable == 0 && !owners.cut_short {
        return "not found (no process has it open)".to_owned();
    }
    let mut why = Vec::new();
    if owners.unreadable > 0 {
        why.push(format!(
            "{} processes' descriptor tables not fully readable",
            owners.unreadable
        ));
    }
    if owners.cut_short {
        why.push("scan cut short at its deadline".to_owned());
    }
    format!("not found ({})", why.join(", "))
}

/// `listeners` with every socket row followed by `owner=<note>`.
///
/// The process table is scanned only when some row has a process behind it, and
/// a reading that could not be taken is returned as it was.
fn annotate_listeners(listeners: Reading, proc_root: &Path, deadline: Instant) -> Reading {
    annotate_listeners_with(listeners, &|wanted| {
        socket_owners(proc_root, wanted, deadline)
    })
}

/// [`annotate_listeners`] with the process-table scan given, so a test can count
/// the scans a listing causes.
fn annotate_listeners_with(
    listeners: Reading,
    scan: &dyn Fn(&BTreeSet<u64>) -> Result<SocketOwners, String>,
) -> Reading {
    let Reading::Rows(rows) = listeners else {
        return listeners;
    };
    let wanted: BTreeSet<u64> = rows
        .iter()
        .filter_map(|row| inode_of(row))
        .filter(|inode| *inode != 0)
        .collect();
    let owners = if wanted.is_empty() {
        Ok(SocketOwners::default())
    } else {
        scan(&wanted)
    };
    Reading::Rows(
        rows.into_iter()
            .map(|row| match inode_of(&row) {
                Some(inode) => format!("{row} owner={}", owner_note(inode, &owners)),
                None => row,
            })
            .collect(),
    )
}

/// How many sockets are in each state, as `<STATE> <n>, ...` in name order.
fn state_counts(rows: &[String]) -> String {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for row in rows {
        if let Some(state) = row.split_whitespace().next() {
            *counts.entry(state).or_default() += 1;
        }
    }
    counts
        .iter()
        .map(|(state, count)| format!("{state} {count}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// A socket reading as report text: the count of each state first, because a
/// port can hold over a hundred lingering rows, then the rows.
fn render_listeners(listeners: &Reading) -> String {
    match listeners {
        Reading::Rows(rows) if !rows.is_empty() => {
            format!("    states: {}\n{}", state_counts(rows), listeners.render())
        }
        _ => listeners.render(),
    }
}

/// Every TCP socket whose local port is `port`, in every state, with the process
/// that holds it where one can be found, as report text.
///
/// For the failure report of a port that never became usable on a host without
/// `ss` or `fuser`: it reads the same files as [`capture`] and attributes the
/// sockets the same way, so there is one reader of them.
#[must_use]
pub fn port_listing(port: u16) -> String {
    port_listing_with(&read_proc_file, Path::new(PROC_ROOT), port)
}

/// [`port_listing`] with the file reader and the process table given.
fn port_listing_with(read: &FileReader, proc_root: &Path, port: u16) -> String {
    let sockets = sockets_reading(read, &|local| local == port);
    render_listeners(&annotate_listeners(
        sockets,
        proc_root,
        Instant::now() + OWNER_SCAN_BUDGET,
    ))
}

/// Start of the account `stop_managed_services` (in `tests/e2e.rs`) returns when
/// the scenario's isolated root has no service directory.
pub const NO_SERVICE_RECORDS: &str = "no service records";

/// Start of the account `stop_managed_services` returns when the directory holds
/// no record to stop.
pub const NO_SERVICES_RECORDED: &str = "no services recorded";

/// A service whose `rocm services stop` exited non-zero. `stop_managed_services`
/// puts this in its outcome line and [`teardown_audit_entry`] looks for it, so
/// the two cannot drift apart.
pub const STOP_FAILED: &str = "STOP FAILED";

/// A service whose `rocm services stop` could not be started.
pub const STOP_NOT_RUN: &str = "STOP NOT RUN";

/// A service record that could not be read, so its service was not stopped.
pub const RECORD_UNREADABLE: &str = "UNREADABLE record";

/// A service record that could not be parsed, so its service was not stopped.
pub const RECORD_UNPARSABLE: &str = "UNPARSABLE record";

/// A service record with no `service_id`, so its service was not stopped.
pub const RECORD_NO_SERVICE_ID: &str = "record has no service_id";

/// The markers of a stop outcome line that mean the engine it started may still
/// be running.
const UNSTOPPED_MARKERS: [&str; 5] = [
    STOP_FAILED,
    STOP_NOT_RUN,
    RECORD_UNREADABLE,
    RECORD_UNPARSABLE,
    RECORD_NO_SERVICE_ID,
];

/// Whether `stop_outcomes` (what `stop_managed_services` returned) says the
/// scenario launched no service, so there is no teardown to audit.
#[must_use]
pub fn launched_nothing(stop_outcomes: &str) -> bool {
    stop_outcomes.starts_with(NO_SERVICE_RECORDS) || stop_outcomes.starts_with(NO_SERVICES_RECORDED)
}

/// The `host-state.log` entry for one scenario's teardown, or `None` when
/// nothing about it is worth recording.
///
/// An entry is worth writing when a service was not stopped, when `state`, read
/// after the stops, still shows a live socket or an engine process, or when a
/// probe could not be read: the first two are how a later scenario's serve meets
/// a port or a device it cannot get, and the third means nobody can say it will
/// not. A scenario that launched no service has no teardown to audit, whatever
/// else is running on the host, so a quiet host and an unrelated process are not
/// recorded. Off Linux the probes never run, so an unread one says nothing and
/// does not qualify the entry.
///
/// The listing is of the whole host. Where scenarios run concurrently (the
/// lanes without a GPU) an entry can therefore name another scenario's process.
#[must_use]
fn teardown_audit_entry(scenario: &str, stop_outcomes: &str, state: &HostState) -> Option<String> {
    if launched_nothing(stop_outcomes) {
        return None;
    }
    let stop_failed = UNSTOPPED_MARKERS
        .iter()
        .any(|marker| stop_outcomes.contains(marker));
    let unchecked = cfg!(target_os = "linux") && state.any_unread();
    if !stop_failed && !unchecked && !state.has_findings() {
        return None;
    }
    Some(format!(
        "=== {scenario} ===\nstops: {stop_outcomes}\n{}\n",
        state.render("after teardown")
    ))
}

/// Threads started by [`audit_teardown_in_background`] that
/// [`finish_background_audits`] has not yet joined.
static BACKGROUND_AUDITS: Mutex<Vec<JoinHandle<()>>> = Mutex::new(Vec::new());

/// Record what a scenario's teardown left running, without making the caller
/// wait for the probes.
///
/// The whole cucumber run is one future under `block_on` on one thread (see
/// `main` in `tests/e2e.rs`), so a probe that blocks that thread, for up to
/// [`PROBE_TIMEOUT`] plus [`PROBE_DRAIN_GRACE`] when `ps` is stuck, stalls every
/// scenario running beside it. The teardown that calls this is synchronous (a
/// `Drop`) and cannot await [`capture_async`], so the snapshot is taken on a
/// thread of its own, started right after the stops so an engine still exiting
/// shows up. A scenario that launched nothing starts no thread.
///
/// The entry is appended to [`AUDIT_LOG_NAME`] in `results_dir`;
/// [`finish_background_audits`] waits for the ones still running.
pub fn audit_teardown_in_background(results_dir: PathBuf, scenario: String, stop_outcomes: String) {
    let Some(handle) = spawn_audit(capture, results_dir, scenario, stop_outcomes) else {
        return;
    };
    register_audit(&BACKGROUND_AUDITS, handle);
}

/// Add `handle` to `registry`, first joining the threads in it that have already
/// finished so a panic one of them ended with is reported rather than dropped.
/// Returns how many of those had panicked.
fn register_audit(registry: &Mutex<Vec<JoinHandle<()>>>, handle: JoinHandle<()>) -> usize {
    let mut pending = registry.lock().unwrap_or_else(PoisonError::into_inner);
    let (finished, running): (Vec<_>, Vec<_>) = std::mem::take(&mut *pending)
        .into_iter()
        .partition(JoinHandle::is_finished);
    *pending = running;
    pending.push(handle);
    finished
        .into_iter()
        .map(join_audit)
        .filter(|clean| !clean)
        .count()
}

/// Join an audit thread, saying so when it panicked. Whether it ended cleanly.
fn join_audit(handle: JoinHandle<()>) -> bool {
    let clean = handle.join().is_ok();
    if !clean {
        eprintln!("a teardown audit thread panicked");
    }
    clean
}

/// The thread [`audit_teardown_in_background`] starts, or `None` for a scenario
/// that launched nothing or when the thread could not be started.
fn spawn_audit(
    take: impl FnOnce() -> HostState + Send + 'static,
    results_dir: PathBuf,
    scenario: String,
    stop_outcomes: String,
) -> Option<JoinHandle<()>> {
    if launched_nothing(&stop_outcomes) {
        return None;
    }
    std::thread::Builder::new()
        .name("host-state-audit".to_owned())
        .spawn(move || {
            let state = take();
            let Some(entry) = teardown_audit_entry(&scenario, &stop_outcomes, &state) else {
                return;
            };
            if let Err(error) = append_audit_entry(&results_dir, &entry) {
                eprintln!("teardown audit could not be written: {error}");
            }
        })
        .map_err(|error| eprintln!("teardown audit could not be started: {error}"))
        .ok()
}

/// Wait for every audit [`audit_teardown_in_background`] started, so the last
/// scenarios' entries are in the log before the run ends.
///
/// Call it once, after every scenario's teardown has run (`run_suite` in
/// `tests/e2e.rs` does, once the cucumber run returns): an audit started after
/// it is not waited for.
pub fn finish_background_audits() {
    let pending = std::mem::take(
        &mut *BACKGROUND_AUDITS
            .lock()
            .unwrap_or_else(PoisonError::into_inner),
    );
    for handle in pending {
        join_audit(handle);
    }
}
/// The file in the results directory that [`append_audit_entry`] writes.
const AUDIT_LOG_NAME: &str = "host-state.log";

/// Append `entry` to [`AUDIT_LOG_NAME`] in `results_dir`.
///
/// The directory and the file are created when they are missing. Earlier entries
/// are kept: the log holds one entry per scenario that left something behind.
///
/// # Errors
/// Returns the I/O error from creating the directory or writing the file.
fn append_audit_entry(results_dir: &Path, entry: &str) -> std::io::Result<()> {
    use std::io::Write as _;
    std::fs::create_dir_all(results_dir)?;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(results_dir.join(AUDIT_LOG_NAME))?
        .write_all(entry.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block claimed outside the default scan window, as a runner hands one out.
    fn claimed_block() -> PortBlock {
        PortBlock::parse_below(Some("12000"), 32_768).expect("12000 is a usable base")
    }

    #[test]
    fn a_claimed_block_is_watched_and_named_in_the_report() {
        let block = claimed_block();
        assert!(is_watched_port_in(12_000, block), "first port of the block");
        assert!(is_watched_port_in(12_019, block), "last port of the block");
        assert!(!is_watched_port_in(12_020, block), "one past the block");
        assert!(
            is_watched_port_in(11_435, block),
            "the default window stays watched beside a claimed block"
        );
        assert_eq!(claimed_block_note_for(block), ", 12000-12019");
    }

    #[test]
    fn an_unclaimed_lane_watches_only_the_default_window_and_names_no_block() {
        let block = PortBlock::parse_below(None, 32_768).expect("unset is the unclaimed layout");
        assert!(is_watched_port_in(11_535, block));
        assert!(!is_watched_port_in(11_536, block));
        assert_eq!(claimed_block_note_for(block), "");
    }

    /// A real `/proc/net/tcp` shape (ports in hex: 2CAB is 11435, 2CAC 11436,
    /// 1F41 8001), with the rows that must be left out: an unrelated port, a port
    /// just past the range, and a client connection that names a watched port
    /// only as its remote end.
    const TCP: &str = "\
  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 0100007F:2CAB 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 11111 1 0000000000000000 100 0 0 10 0
   1: 0100007F:2CAC 0100007F:C350 06 00000000:00000000 03:0000012C 00000000     0        0 0 3 0000000000000000
   2: 00000000:1F41 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 22222 1 0000000000000000 100 0 0 10 0
   3: 0100007F:A319 0100007F:2CAB 01 00000000:00000000 00:00000000 00000000     0        0 33333 1 0000000000000000 20 4 30 10 -1
   4: 00000000:0016 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 44444 1 0000000000000000 100 0 0 10 0
   5: 0100007F:2D10 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 55555 1 0000000000000000 100 0 0 10 0
";

    /// The same for IPv6: a loopback listener on 2CEC (11500).
    const TCP6: &str = "\
  sl  local_address                         remote_address                        st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 00000000000000000000000001000000:2CEC 00000000000000000000000000000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 66666 1 0000000000000000 100 0 0 10 0
";

    /// `rocm_core::port_sockets` reads the same two files for the service log and
    /// keeps its own parser, because outside its tests this crate may not depend on
    /// `rocm-core` (`xtask/src/crate_edges.rs`) and states are spelled the way `ss`
    /// spells them here. This holds the two equal on the rows both read: the same
    /// rows for each port, with the same addresses, state and inode. The `states`
    /// table has a row for every two-digit state code, so a code that one parser
    /// names and the other leaves `UNKNOWN` fails here whichever code it is, and
    /// the `words` table has IPv6 addresses whose words all differ, so a parser that
    /// reads some of them reversed or out of order fails here too.
    #[test]
    fn the_rocm_core_parser_reads_the_same_rows_as_this_one() {
        let ports = [
            11_435, 11_436, 8_001, 22, 11_500, 11_536, 41_753, 9_999, 12_000, 12_001,
        ];
        let header = TCP.lines().next().unwrap_or_default();
        // A row whose address is neither an IPv4 nor an IPv6 length is skipped by both.
        let bad = format!(
            "{header}\n   0: 0100007F0:2CAB 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 1 1 0\n",
        );
        // Every state code the `st` column can hold, on port 9999 (0x270F).
        let states: String = std::iter::once(format!("{header}\n"))
            .chain((0..=0xFF_u8).map(|code| {
                format!(
                    "{code:4}: 0100007F:270F 00000000:0000 {code:02X} 00000000:00000000 00:00000000 00000000     0        0 {} 1 0\n",
                    1_000 + u32::from(code)
                )
            }))
            .collect();
        assert_eq!(
            rocm_core::port_sockets::parse_proc_net_tcp(&states, 9_999).len(),
            256,
            "the states table is read in full, so the comparison below is not vacuous"
        );
        // IPv6 rows whose four words all differ, and an IPv4-mapped one, on ports
        // 12000 and 12001: a parser that reverses only some words, or reads them out
        // of order, gets a different address from the other one.
        let words = format!(
            "{header}\n\
   0: B80D0120020001000400030006000500:2EE0 0000000000000000FFFF00000100007F:0000 0A 00000000:00000000 00:00000000 00000000     0        0 31 1 0\n\
   1: 0000000000000000FFFF00000100007F:2EE1 B80D0120000000000000000001000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 32 1 0\n"
        );
        assert_eq!(
            rocm_core::port_sockets::parse_proc_net_tcp(&words, 12_000).len(),
            1,
            "the words table is read, so the comparison below is not vacuous"
        );
        for table in [TCP, TCP6, bad.as_str(), states.as_str(), words.as_str()] {
            assert!(is_proc_net_table(table), "{table}");
        }
        for text in [
            "",
            "\n",
            header,
            "sl local_address",
            "  sl  local_address rem_address",
            "x local_address",
            "sl rem_address local_address",
            "local_address sl",
            "# local_address",
            "sl\tlocal_address",
            "Inter-|   Receive\n sl local_address",
        ] {
            assert_eq!(
                is_proc_net_table(text),
                rocm_core::port_sockets::is_socket_table(text),
                "{text:?}"
            );
        }
        for table in [TCP, TCP6, bad.as_str(), states.as_str(), words.as_str()] {
            for port in ports {
                let ours = sockets_where(table, &|p| p == port);
                let theirs = rocm_core::port_sockets::parse_proc_net_tcp(table, port);
                assert_eq!(
                    ours.len(),
                    theirs.len(),
                    "port {port}: {ours:?} / {theirs:?}"
                );
                for (line, row) in ours.iter().zip(&theirs) {
                    // This parser says `ESTAB` and `TIME-WAIT`, as `ss` does.
                    let state = row.state.replace('_', "-").replace("ESTABLISHED", "ESTAB");
                    assert!(
                        line.starts_with(&format!("{state} {} peer {} ", row.local, row.remote))
                            && line.ends_with(&format!(" inode={}", row.inode)),
                        "{line} / {row:?}"
                    );
                }
            }
        }
    }

    /// A real `ps -eo pid,ppid,stat,etimes,args` shape. Two rows are zombies of an
    /// engine that exited and was not reaped, which `ps` still prints under the
    /// engine's name.
    const PS: &str = "\
    PID    PPID STAT ELAPSED COMMAND
      1       0 Ss     90000 /sbin/init
   4242    4200 Sl       120 /opt/runtimes/bin/python3 /opt/runtimes/bin/vllm serve Qwen/Qwen2.5-0.5B-Instruct
   4300    4242 Sl       118 VLLM::EngineCore
   4400       1 Ssl       60 /usr/local/bin/lemond --port 13305
   4500    4400 Sl        59 /usr/bin/llama-server -m model.gguf
   4600       1 Ss       500 /build/release/rocmd run
   4700    4242 Z          5 [vllm] <defunct>
   4701    4242 ZN         5 [lemond] <defunct>
   9998    9990 R          0 ps -eo pid,ppid,stat,etimes,args
";

    fn processes(ps: &'static str) -> impl Fn(&str, &[&str]) -> Result<String, String> {
        move |program, _args| match program {
            "ps" => Ok(ps.to_owned()),
            other => Err(format!("unexpected probe {other}")),
        }
    }

    fn files(
        tcp: &'static str,
        tcp6: Option<&'static str>,
    ) -> impl Fn(&str) -> std::io::Result<String> {
        move |path| match (path, tcp6) {
            (PROC_NET_TCP, _) => Ok(tcp.to_owned()),
            (PROC_NET_TCP6, Some(text)) => Ok(text.to_owned()),
            (PROC_NET_TCP6, None) => Err(std::io::ErrorKind::NotFound.into()),
            (other, _) => Err(std::io::Error::other(format!("unexpected file {other}"))),
        }
    }

    fn quiet() -> HostState {
        HostState {
            taken_at_unix_secs: 9,
            listeners: Reading::Rows(Vec::new()),
            processes: Reading::Rows(Vec::new()),
        }
    }

    fn with_process() -> HostState {
        HostState {
            processes: Reading::Rows(vec!["4242 1 5 vllm serve".to_owned()]),
            ..quiet()
        }
    }

    /// The local port of a row [`sockets_where`] produced: `<state> <local> ...`.
    fn port_of(row: &str) -> Option<u16> {
        row.split_whitespace()
            .nth(1)?
            .rsplit_once(':')?
            .1
            .parse()
            .ok()
    }

    fn ports_of(reading: &Reading) -> Vec<u16> {
        reading
            .rows()
            .iter()
            .filter_map(|row| port_of(row))
            .collect()
    }

    #[test]
    fn the_production_filter_keeps_only_sockets_held_on_a_watched_local_port() {
        let state = capture_with(&processes(PS), &files(TCP, Some(TCP6)));
        assert_eq!(
            ports_of(&state.listeners),
            [11435, 11436, 8001, 11500],
            "{state:#?}"
        );
    }

    #[test]
    fn a_socket_is_reported_with_its_state_addresses_and_inode() {
        let state = capture_with(&processes(PS), &files(TCP, Some(TCP6)));
        let rows = state.listeners.rows();
        assert_eq!(
            rows[0],
            "LISTEN 127.0.0.1:11435 peer 0.0.0.0:0 uid=0 inode=11111"
        );
        assert_eq!(
            rows[1], "TIME-WAIT 127.0.0.1:11436 peer 127.0.0.1:50000 uid=0 inode=0",
            "a TIME-WAIT row blocks a bind and has no process (inode 0)"
        );
        assert_eq!(
            rows[2],
            "LISTEN 0.0.0.0:8001 peer 0.0.0.0:0 uid=0 inode=22222"
        );
        assert_eq!(
            rows[3], "LISTEN [::1]:11500 peer [::]:0 uid=0 inode=66666",
            "{rows:#?}"
        );
    }

    #[test]
    fn a_host_without_ipv6_still_reads_its_ipv4_sockets() {
        let state = capture_with(&processes(PS), &files(TCP, None));
        assert_eq!(ports_of(&state.listeners), [11435, 11436, 8001]);
        assert!(matches!(state.listeners, Reading::Rows(_)), "{state:#?}");
    }

    #[test]
    fn a_host_whose_ipv4_table_cannot_be_read_says_so_and_never_says_none() {
        let read = |_: &str| {
            Err::<String, std::io::Error>(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "denied",
            ))
        };
        let state = capture_with(&processes(PS), &read);
        assert_eq!(
            state.listeners,
            Reading::Unread("could not read /proc/net/tcp: denied".to_owned())
        );
        let text = state.render("at failure");
        assert!(
            text.contains("not read: could not read /proc/net/tcp: denied"),
            "{text}"
        );
        assert!(!state.processes.rows().is_empty());
    }

    #[test]
    fn an_unreadable_ipv6_table_leaves_the_listing_unread_but_a_missing_one_does_not() {
        let read = |path: &str| match path {
            PROC_NET_TCP => Ok(TCP.to_owned()),
            _ => Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied)),
        };
        let state = capture_with(&processes(PS), &read);
        let Reading::Unread(reason) = &state.listeners else {
            panic!("a dual-stack listener could hide behind it: {state:#?}");
        };
        assert!(reason.contains(PROC_NET_TCP6), "{reason}");
        let state = capture_with(&processes(PS), &files(TCP, None));
        assert!(matches!(state.listeners, Reading::Rows(_)), "{state:#?}");
    }

    #[test]
    fn a_file_that_is_not_a_socket_table_is_unread_not_empty() {
        for body in ["", "nothing like a table\n", "0: 0100007F:2CAB\n"] {
            // Only the IPv4 file has this body, so it is the IPv4 check that is
            // exercised; the IPv6 file is simply absent.
            let read = |path: &str| match path {
                PROC_NET_TCP => Ok(body.to_owned()),
                _ => Err(std::io::Error::from(std::io::ErrorKind::NotFound)),
            };
            let state = capture_with(&processes(PS), &read);
            assert_eq!(
                state.listeners,
                Reading::Unread(format!("{PROC_NET_TCP} is not a socket table")),
                "{body:?}"
            );
        }
        let read = |path: &str| match path {
            PROC_NET_TCP => Ok(TCP.to_owned()),
            _ => Ok("nothing like a table\n".to_owned()),
        };
        let state = capture_with(&processes(PS), &read);
        assert_eq!(
            state.listeners,
            Reading::Unread(format!("{PROC_NET_TCP6} is not a socket table"))
        );
    }

    #[test]
    fn a_host_holding_only_a_lingering_time_wait_socket_has_no_findings() {
        const ONLY_TIME_WAIT: &str = "\
  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 0100007F:2CAB 0100007F:C350 06 00000000:00000000 03:0000012C 00000000     0        0 0 3 0000000000000000
";
        let state = capture_with(
            &processes("PID PPID STAT ELAPSED COMMAND\n1 0 Ss 5 /sbin/init\n"),
            &files(ONLY_TIME_WAIT, None),
        );
        assert_eq!(state.listeners.rows().len(), 1, "{state:#?}");
        assert!(state.listeners.rows()[0].starts_with(TIME_WAIT));
        assert!(!state.has_findings());
    }

    #[test]
    fn the_range_edges_are_inside_and_their_neighbours_outside() {
        assert!(is_watched_port(11435) && is_watched_port(11535));
        assert!(!is_watched_port(11434) && !is_watched_port(11536));
        assert!(is_watched_port(8000) && is_watched_port(8001) && is_watched_port(13305));
    }

    #[test]
    fn the_header_row_and_unparsable_rows_never_match() {
        assert!(
            sockets_where("  sl  local_address rem_address   st\nnot a row", &|_| true).is_empty()
        );
        assert_eq!(socket_address("0100007F:ZZZZ"), None);
        assert_eq!(socket_address("0100007F"), None);
        assert_eq!(socket_address("0100:2CAB"), None);
    }

    #[test]
    fn addresses_are_read_in_the_kernels_host_byte_order() {
        assert_eq!(
            socket_address("0100007F:2CAB"),
            Some(("127.0.0.1:11435".to_owned(), 11435))
        );
        assert_eq!(
            socket_address("00000000:0016"),
            Some(("0.0.0.0:22".to_owned(), 22))
        );
        assert_eq!(
            socket_address("00000000000000000000000001000000:2CEC"),
            Some(("[::1]:11500".to_owned(), 11500))
        );
        assert_eq!(
            socket_address("0000000000000000FFFF00000100007F:2CAB"),
            Some(("[::ffff:127.0.0.1]:11435".to_owned(), 11435))
        );
    }

    #[test]
    fn engine_and_supervisor_processes_are_listed_and_the_rest_are_not() {
        let state = capture_with(&processes(PS), &files(TCP, Some(TCP6)));
        let pids: Vec<_> = state
            .processes
            .rows()
            .iter()
            .filter_map(|row| row.split_whitespace().next())
            .collect();
        assert_eq!(pids, ["4242", "4300", "4400", "4500", "4600"], "{state:#?}");
    }

    #[test]
    fn an_exited_engine_that_was_not_reaped_is_not_listed() {
        let state = capture_with(&processes(PS), &files(TCP, Some(TCP6)));
        let rows = state.processes.rows();
        for zombie in ["4700", "4701"] {
            assert!(
                !rows
                    .iter()
                    .any(|row| row.split_whitespace().next() == Some(zombie)),
                "a zombie holds no port or device memory, so it is no leftover: {rows:#?}"
            );
        }
        assert!(
            !rows.iter().any(|row| row.contains("<defunct>")),
            "{rows:#?}"
        );
    }

    #[test]
    fn a_host_holding_only_zombies_has_no_findings() {
        const ONLY_ZOMBIES: &str = "\
    PID    PPID STAT ELAPSED COMMAND
   4700    4242 Z          5 [vllm] <defunct>
   4701    4242 ZN         5 [lemond] <defunct>
";
        let state = capture_with(
            &processes(ONLY_ZOMBIES),
            &files("  sl  local_address rem_address   st\n", None),
        );
        assert_eq!(state.processes, Reading::Rows(Vec::new()));
        assert!(!state.has_findings());
        assert_eq!(
            teardown_audit_entry("s", "vllm-x: stopped", &state),
            None,
            "a clean stop that only left an unreaped engine is not worth an entry"
        );
    }

    #[test]
    fn the_state_the_parser_reads_is_the_column_ps_is_asked_for() {
        assert_eq!(
            PS_COLUMNS.split(',').nth(PS_STATE_COLUMN),
            Some("stat"),
            "{PS_COLUMNS}"
        );
        let asked = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let sink = std::rc::Rc::clone(&asked);
        let run = move |program: &str, args: &[&str]| {
            sink.borrow_mut()
                .push(format!("{program} {}", args.join(" ")));
            Ok(String::new())
        };
        let _ = snapshot(&run, &files(TCP, None), &is_watched_port);
        assert!(
            asked.borrow().contains(&format!("ps -eo {PS_COLUMNS}")),
            "{:?}",
            asked.borrow()
        );
    }

    #[test]
    fn a_long_command_line_is_cut_with_an_ellipsis() {
        let long = format!("PID COMMAND\n1 vllm {}", "x".repeat(1000));
        let rows = engine_process_lines(&long);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].chars().count(), MAX_LINE_CHARS + 1);
        assert!(rows[0].ends_with('…'));
    }

    #[test]
    fn a_failed_ps_says_why_and_never_says_none() {
        let run =
            |_: &str, _: &[&str]| Err::<String, String>("could not run ps: not found".to_owned());
        let state = snapshot(&run, &files(TCP, Some(TCP6)), &is_watched_port);
        assert_eq!(
            state.processes,
            Reading::Unread("could not run ps: not found".to_owned())
        );
        assert!(!state.listeners.rows().is_empty());
        let text = state.render("at failure");
        assert!(
            text.contains("not read: could not run ps: not found"),
            "{text}"
        );
        assert!(
            !text.contains("none"),
            "the ps probe was not read, so it found nothing to report: {text}"
        );
    }

    #[test]
    fn a_probe_that_ran_and_found_nothing_says_none() {
        let state = snapshot(
            &processes("PID COMMAND\n1 /sbin/init\n"),
            &files("  sl  local_address rem_address   st\n", None),
            &is_watched_port,
        );
        let text = state.render("before launch");
        assert!(text.contains("host state before launch (unix"), "{text}");
        assert_eq!(text.matches("none").count(), 2, "{text}");
        assert!(!text.contains("not read"), "{text}");
        assert!(!state.has_findings());
    }

    #[test]
    fn an_unread_snapshot_reports_both_probes_unread() {
        let state = unread("no tools here");
        let text = state.render("at failure");
        assert_eq!(text.matches("not read: no tools here").count(), 2, "{text}");
        assert!(!text.contains("none"), "{text}");
        assert!(!state.has_findings());
        assert!(state.any_unread());
    }

    #[test]
    fn one_unread_probe_is_enough_to_call_the_host_unchecked() {
        assert!(!quiet().any_unread());
        let no_ps = HostState {
            processes: Reading::Unread("could not run ps".to_owned()),
            ..quiet()
        };
        let no_proc = HostState {
            listeners: Reading::Unread("could not read /proc/net/tcp".to_owned()),
            ..quiet()
        };
        assert!(no_ps.any_unread() && no_proc.any_unread());
    }

    /// A clean stop on a host nobody could look at is not a clean host: where the
    /// probes run, the entry is written and says "not read" rather than "none".
    #[cfg(target_os = "linux")]
    #[test]
    fn a_clean_stop_on_a_host_whose_probes_could_not_be_read_is_still_recorded() {
        for state in [
            unread("ps is not installed"),
            HostState {
                processes: Reading::Unread("could not run ps".to_owned()),
                ..quiet()
            },
            HostState {
                listeners: Reading::Unread("could not read /proc/net/tcp".to_owned()),
                ..quiet()
            },
        ] {
            let entry = teardown_audit_entry("s", "vllm-x: stopped", &state)
                .unwrap_or_else(|| panic!("an unread probe is worth an entry: {state:#?}"));
            assert!(entry.contains("not read: "), "{entry}");
        }
    }

    /// Off Linux both probes are always unread, so that alone records nothing.
    #[cfg(not(target_os = "linux"))]
    #[test]
    fn off_linux_an_unread_probe_alone_is_not_recorded() {
        let state = unread("this harness runs the probes on Linux only");
        assert_eq!(teardown_audit_entry("s", "vllm-x: stopped", &state), None);
    }

    #[test]
    fn render_lists_every_finding() {
        let state = HostState {
            taken_at_unix_secs: 1,
            listeners: Reading::Rows(vec![
                "LISTEN 127.0.0.1:11435 peer 0.0.0.0:0 uid=0 inode=1".to_owned(),
            ]),
            processes: Reading::Rows(vec!["4242 1 5 vllm serve".to_owned()]),
        };
        let text = state.render("after teardown");
        assert!(text.contains("    LISTEN 127.0.0.1:11435"), "{text}");
        assert!(text.contains("    4242 1 5 vllm serve"), "{text}");
        assert!(!text.contains("none"), "{text}");
        assert!(state.has_findings());
    }

    /// The real kernel tables, with the watch narrowed to a port this test owns,
    /// so a developer's own serve on 11435 cannot change the answer. Skipped,
    /// saying so, only where `/proc/net/tcp` cannot be read.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_real_listener_is_found_in_the_kernels_socket_table() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let state = snapshot(&run_probe, &read_proc_file, &|candidate| candidate == port);
        if let Reading::Unread(reason) = &state.listeners {
            eprintln!("skipped: /proc/net/tcp is not readable here: {reason}");
            return;
        }
        assert!(
            state
                .listeners
                .rows()
                .iter()
                .any(|row| row.starts_with(&format!("LISTEN 127.0.0.1:{port} "))),
            "the listener this test holds on {port} was not reported: {state:#?}"
        );
        drop(listener);
    }

    #[test]
    fn a_scenario_that_launched_nothing_is_never_audited() {
        for stops in [
            format!("{NO_SERVICE_RECORDS}: /tmp/x/data/services (not found)"),
            format!("{NO_SERVICES_RECORDED} in /tmp/x/data/services"),
        ] {
            assert!(launched_nothing(&stops), "{stops}");
            assert_eq!(
                teardown_audit_entry("s", &stops, &with_process()),
                None,
                "{stops}"
            );
        }
        assert!(!launched_nothing("vllm-x: stopped"));
    }

    #[test]
    fn a_clean_stop_on_a_quiet_host_is_not_recorded() {
        assert_eq!(teardown_audit_entry("s", "vllm-x: stopped", &quiet()), None);
    }

    #[test]
    fn a_leftover_after_a_clean_stop_is_recorded_with_the_scenario_name() {
        let entry = teardown_audit_entry("serve-05 - vLLM", "vllm-x: stopped", &with_process())
            .expect("a leftover engine is worth an entry");
        assert!(entry.starts_with("=== serve-05 - vLLM ===\n"), "{entry}");
        assert!(entry.contains("stops: vllm-x: stopped"), "{entry}");
        assert!(entry.contains("4242 1 5 vllm serve"), "{entry}");
        assert!(entry.contains("after teardown"), "{entry}");
    }

    #[test]
    fn every_outcome_that_leaves_a_service_running_is_recorded_even_on_a_quiet_host() {
        for marker in UNSTOPPED_MARKERS {
            let outcome = format!("vllm-x: {marker} (detail)");
            assert!(
                teardown_audit_entry("s", &outcome, &quiet()).is_some(),
                "{outcome}"
            );
        }
    }

    #[test]
    fn a_lingering_time_wait_socket_alone_is_not_a_finding_but_is_still_listed_with_one() {
        let time_wait = "TIME-WAIT 127.0.0.1:11435 peer 127.0.0.1:50000 uid=0 inode=0".to_owned();
        let lingering = HostState {
            listeners: Reading::Rows(vec![time_wait.clone()]),
            ..quiet()
        };
        assert!(!lingering.has_findings());
        assert_eq!(
            teardown_audit_entry("s", "vllm-x: stopped", &lingering),
            None,
            "a clean stop that only left TIME-WAIT is not worth an entry"
        );

        let with_engine = HostState {
            processes: with_process().processes,
            ..lingering
        };
        assert!(with_engine.has_findings());
        let entry = teardown_audit_entry("s", "vllm-x: stopped", &with_engine)
            .expect("a leftover engine qualifies the entry");
        assert!(entry.contains(&time_wait), "{entry}");

        let listening = HostState {
            listeners: Reading::Rows(vec![
                "LISTEN 127.0.0.1:11435 peer 0.0.0.0:0 uid=0 inode=1".to_owned(),
            ]),
            ..quiet()
        };
        assert!(listening.has_findings());
    }

    #[test]
    fn entries_are_appended_to_one_log_in_a_directory_that_is_created_on_demand() {
        let results = tempfile::tempdir().expect("tempdir");
        let dir = results.path().join("not").join("yet");
        append_audit_entry(&dir, "=== first ===\n").expect("first entry");
        append_audit_entry(&dir, "=== second ===\n").expect("second entry");
        let text = std::fs::read_to_string(dir.join(AUDIT_LOG_NAME)).expect("log");
        assert_eq!(text, "=== first ===\n=== second ===\n");
    }

    fn audited(
        take: impl FnOnce() -> HostState + Send + 'static,
        scenario: &str,
        stop_outcomes: &str,
    ) -> (tempfile::TempDir, Option<JoinHandle<()>>) {
        let results = tempfile::tempdir().expect("tempdir");
        let handle = spawn_audit(
            take,
            results.path().to_owned(),
            scenario.to_owned(),
            stop_outcomes.to_owned(),
        );
        (results, handle)
    }

    fn log_of(results: &tempfile::TempDir) -> Option<String> {
        std::fs::read_to_string(results.path().join(AUDIT_LOG_NAME)).ok()
    }

    #[test]
    fn a_background_audit_writes_the_entry_for_a_leftover_engine() {
        let (results, handle) = audited(with_process, "serve-05 - vLLM", "vllm-x: stopped");
        handle.expect("a thread").join().expect("audit thread");
        let text = log_of(&results).expect("an entry was written");
        assert!(text.starts_with("=== serve-05 - vLLM ===\n"), "{text}");
        assert!(text.contains("4242 1 5 vllm serve"), "{text}");
    }

    #[test]
    fn a_background_audit_of_a_quiet_clean_teardown_writes_nothing() {
        let (results, handle) = audited(quiet, "s", "vllm-x: stopped");
        handle.expect("a thread").join().expect("audit thread");
        assert_eq!(log_of(&results), None);
    }

    #[test]
    fn a_scenario_that_launched_nothing_starts_no_thread_and_takes_no_snapshot() {
        let (results, handle) = audited(
            || panic!("a scenario that launched nothing has no teardown to snapshot"),
            "s",
            &format!("{NO_SERVICES_RECORDED} in /services"),
        );
        assert!(handle.is_none());
        assert_eq!(log_of(&results), None);
    }

    #[test]
    fn the_caller_gets_its_thread_back_before_a_slow_snapshot_finishes() {
        let (release, hold) = std::sync::mpsc::channel::<()>();
        let (results, handle) = audited(
            move || {
                let _ = hold.recv();
                with_process()
            },
            "slow",
            "vllm-x: stopped",
        );
        let handle = handle.expect("a thread");
        assert!(!handle.is_finished(), "the snapshot is still blocked");
        assert_eq!(log_of(&results), None);
        release.send(()).expect("snapshot thread is waiting");
        handle.join().expect("audit thread");
        assert!(log_of(&results).is_some());
    }

    /// The path the teardown takes: a thread registered by
    /// [`audit_teardown_in_background`] is waited for by
    /// [`finish_background_audits`], so the last scenarios' entries are written
    /// before the run ends. The only test that registers a thread, because the
    /// registry is process-wide and `finish_background_audits` takes every
    /// handle in it.
    #[test]
    fn finish_waits_for_an_audit_started_through_the_teardown_entry_point() {
        let results = tempfile::tempdir().expect("tempdir");
        audit_teardown_in_background(
            results.path().to_owned(),
            "service-cleanup-07".to_owned(),
            format!("vllm-x: {STOP_FAILED} (rc=1) boom"),
        );
        finish_background_audits();
        let text = log_of(&results).expect("the stop failure is recorded");
        assert!(text.contains(STOP_FAILED), "{text}");
    }

    #[test]
    fn a_panicked_audit_is_reported_when_the_next_one_registers_not_dropped() {
        let registry = Mutex::new(Vec::new());
        let panicked = spawn_audit(
            || panic!("the snapshot panicked"),
            std::env::temp_dir(),
            "s".to_owned(),
            format!("vllm-x: {STOP_FAILED} (rc=1)"),
        )
        .expect("a thread");
        while !panicked.is_finished() {
            std::thread::yield_now();
        }
        assert_eq!(register_audit(&registry, panicked), 0);
        let (release, hold) = std::sync::mpsc::channel::<()>();
        let still_running = std::thread::spawn(move || {
            let _ = hold.recv();
        });
        assert_eq!(
            register_audit(&registry, still_running),
            1,
            "the earlier panic is counted once, when its handle is reaped"
        );
        release.send(()).expect("thread is waiting");
        let remaining = std::mem::take(&mut *registry.lock().expect("registry"));
        for handle in remaining {
            let _ = handle.join();
        }
    }

    /// A probe that exits 0 while a process it started still holds its stdout
    /// is a listing that may be cut short, not a complete one.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_listing_whose_pipe_stays_open_after_the_exit_is_unread() {
        let error = run_probe("sh", &["-c", "sleep 3 & echo partial"])
            .expect_err("an open pipe means the output may be incomplete");
        assert!(error.contains("still open"), "{error}");
    }

    /// A process table under `root` for the owner scan: `<pid>/comm` and one
    /// `<pid>/fd/<n>` link per socket, named the way the kernel names them.
    #[cfg(unix)]
    fn plant_process(root: &Path, pid: u32, command: &str, sockets: &[u64]) {
        let dir = root.join(pid.to_string());
        std::fs::create_dir_all(dir.join("fd")).expect("plant the descriptor directory");
        std::fs::write(dir.join("comm"), format!("{command}\n")).expect("plant the command name");
        for (number, inode) in sockets.iter().enumerate() {
            std::os::unix::fs::symlink(
                format!("socket:[{inode}]"),
                dir.join("fd").join(number.to_string()),
            )
            .expect("plant a socket descriptor");
        }
    }

    const LISTEN_ROW: &str = "LISTEN 127.0.0.1:11435 peer 0.0.0.0:0 uid=0 inode=11111";

    fn rows_of(reading: &Reading) -> Vec<String> {
        reading.rows().to_vec()
    }

    fn annotated(row: &str, root: &Path, deadline: Instant) -> String {
        let reading = annotate_listeners(Reading::Rows(vec![row.to_owned()]), root, deadline);
        rows_of(&reading).remove(0)
    }

    fn in_a_while() -> Instant {
        Instant::now() + Duration::from_mins(1)
    }

    /// The socket a process holds is attributed to that process and not to the
    /// one next to it, and a link that is not a socket is not mistaken for one.
    /// The process holds it through five descriptors (a duplicated or inherited
    /// socket) and is still named once.
    #[cfg(unix)]
    #[test]
    fn a_socket_is_attributed_to_the_process_that_holds_it() {
        let root = tempfile::tempdir().expect("tempdir");
        plant_process(root.path(), 4242, "python3", &[11111; 5]);
        plant_process(root.path(), 5, "sh", &[99]);
        assert_eq!(socket_inode("pipe:[11111]"), None, "a pipe is not a socket");
        assert_eq!(socket_inode("socket:[11111]"), Some(11111));

        let wanted = BTreeSet::from([11111]);
        let owners = socket_owners(root.path(), &wanted, in_a_while()).expect("readable");
        assert_eq!(
            owners.holders.get(&11111),
            Some(&vec!["pid 4242 (python3)".to_owned()])
        );
        assert_eq!(
            owners.holders.len(),
            1,
            "the other process's socket is unwanted"
        );
        assert_eq!(
            annotated(LISTEN_ROW, root.path(), in_a_while()),
            format!("{LISTEN_ROW} owner=pid 4242 (python3)")
        );
    }

    /// A listener a pool of workers inherited names the first few and marks the
    /// rest, so one row stays bounded.
    #[cfg(unix)]
    #[test]
    fn a_socket_held_by_many_processes_names_a_few_and_marks_the_rest() {
        let root = tempfile::tempdir().expect("tempdir");
        for pid in 100..106 {
            plant_process(root.path(), pid, "worker", &[7]);
        }
        let owners =
            socket_owners(root.path(), &BTreeSet::from([7]), in_a_while()).expect("readable");
        let holders = &owners.holders[&7];
        assert_eq!(holders.len(), MAX_OWNERS_PER_SOCKET + 1, "{holders:?}");
        assert_eq!(holders.last().map(String::as_str), Some("…"));
        assert!(
            holders[..MAX_OWNERS_PER_SOCKET]
                .iter()
                .all(|label| label.starts_with("pid "))
        );
    }

    /// Nobody was found holding the socket, and every table was read: that is
    /// said as a finding, and entries that are not processes are not read.
    #[cfg(unix)]
    #[test]
    fn a_socket_nobody_holds_is_not_found_when_every_table_was_read() {
        let root = tempfile::tempdir().expect("tempdir");
        plant_process(root.path(), 7, "other", &[5]);
        // `self` is not a process directory: a socket it names is not attributed.
        plant_process(root.path(), 8, "x", &[]);
        std::fs::rename(root.path().join("8"), root.path().join("self")).expect("rename");
        std::os::unix::fs::symlink(
            "socket:[11111]",
            root.path().join("self").join("fd").join("0"),
        )
        .expect("plant");
        assert_eq!(
            annotated(LISTEN_ROW, root.path(), in_a_while()),
            format!("{LISTEN_ROW} owner=not found (no process has it open)")
        );
    }

    /// A process whose descriptor table cannot be listed is counted, because the
    /// socket may be in it, and a process that exited mid-scan is not.
    #[cfg(unix)]
    #[test]
    fn an_unreadable_process_is_counted_and_an_exited_one_is_not() {
        let root = tempfile::tempdir().expect("tempdir");
        // A file where the descriptor directory should be cannot be listed, and
        // fails with an error other than "not found".
        std::fs::create_dir_all(root.path().join("11")).expect("plant");
        std::fs::write(root.path().join("11").join("fd"), "").expect("plant");
        // A process directory with no descriptor directory: it exited.
        std::fs::create_dir_all(root.path().join("12")).expect("plant");

        let owners =
            socket_owners(root.path(), &BTreeSet::from([11111]), in_a_while()).expect("readable");
        assert_eq!(owners.unreadable, 1);
        assert!(!owners.cut_short);
        assert_eq!(
            annotated(LISTEN_ROW, root.path(), in_a_while()),
            format!(
                "{LISTEN_ROW} owner=not found (1 processes' descriptor tables not fully readable)"
            )
        );
    }

    /// A link reader that fails with `kind` for the descriptor named `0` and
    /// reads every other one for real.
    #[cfg(unix)]
    fn failing_first_descriptor(
        kind: std::io::ErrorKind,
    ) -> impl Fn(&Path) -> std::io::Result<PathBuf> {
        move |path: &Path| match path.file_name().and_then(|name| name.to_str()) {
            Some("0") => Err(std::io::Error::from(kind)),
            _ => std::fs::read_link(path),
        }
    }

    /// A descriptor whose link cannot be read (permission denied, say) makes the
    /// scan incomplete, so the report cannot say that nobody holds the socket; a
    /// descriptor that vanished mid-scan holds nothing now and does not. A
    /// process still holds the socket through a descriptor that can be read.
    #[cfg(unix)]
    #[test]
    fn an_unreadable_descriptor_makes_the_scan_incomplete_but_a_vanished_one_does_not() {
        let wanted = BTreeSet::from([7]);

        let denied = tempfile::tempdir().expect("tempdir");
        plant_process(denied.path(), 32, "other", &[7]);
        let owners = scan_owners(
            denied.path(),
            &wanted,
            in_a_while(),
            &failing_first_descriptor(std::io::ErrorKind::PermissionDenied),
        )
        .expect("readable");
        assert_eq!(owners.unreadable, 1);
        assert_eq!(
            owner_note(7, &Ok(owners)),
            "not found (1 processes' descriptor tables not fully readable)"
        );

        let vanished = tempfile::tempdir().expect("tempdir");
        plant_process(vanished.path(), 32, "other", &[7]);
        let owners = scan_owners(
            vanished.path(),
            &wanted,
            in_a_while(),
            &failing_first_descriptor(std::io::ErrorKind::NotFound),
        )
        .expect("readable");
        assert_eq!(owners.unreadable, 0);
        assert_eq!(
            owner_note(7, &Ok(owners)),
            "not found (no process has it open)"
        );

        let partly = tempfile::tempdir().expect("tempdir");
        plant_process(partly.path(), 33, "worker", &[5, 7]);
        let owners = scan_owners(
            partly.path(),
            &wanted,
            in_a_while(),
            &failing_first_descriptor(std::io::ErrorKind::PermissionDenied),
        )
        .expect("readable");
        assert_eq!(
            owners.holders.get(&7),
            Some(&vec!["pid 33 (worker)".to_owned()]),
            "a readable descriptor still names the holder"
        );
        assert_eq!(owners.unreadable, 1);
    }

    /// A scan that ran out of time says so instead of reporting that nobody holds
    /// the socket.
    #[cfg(unix)]
    #[test]
    fn a_scan_past_its_deadline_says_it_was_cut_short() {
        let root = tempfile::tempdir().expect("tempdir");
        plant_process(root.path(), 4242, "python3", &[11111]);
        let row = annotated(LISTEN_ROW, root.path(), Instant::now());
        assert_eq!(
            row,
            format!("{LISTEN_ROW} owner=not found (scan cut short at its deadline)")
        );
    }

    /// The deadline is also checked between the descriptors of one process, so a
    /// process with a huge table cannot run the scan past it, and when that
    /// process is the last one the scan still says it was cut short. What had
    /// been found by then is returned.
    #[cfg(unix)]
    #[test]
    fn a_deadline_that_passes_inside_one_descriptor_table_cuts_the_scan_short() {
        let root = tempfile::tempdir().expect("tempdir");
        plant_process(root.path(), 100, "worker", &[7; 5]);
        // The first read takes longer than the whole budget; the process itself
        // was reached well inside it.
        let reads = std::cell::Cell::new(0_u32);
        let slow_first_read = |path: &Path| {
            if reads.replace(reads.get() + 1) == 0 {
                std::thread::sleep(Duration::from_millis(700));
            }
            std::fs::read_link(path)
        };
        let deadline = Instant::now() + Duration::from_millis(500);

        let owners = scan_owners(
            root.path(),
            &BTreeSet::from([7]),
            deadline,
            &slow_first_read,
        )
        .expect("readable");

        assert!(owners.cut_short);
        assert_eq!(
            owners.holders.get(&7),
            Some(&vec!["pid 100 (worker)".to_owned()]),
            "the descriptor read before the deadline is kept"
        );
        assert_eq!(reads.get(), 1, "no descriptor is read after the deadline");
    }

    /// A process that holds a socket through many descriptors is one holder, so it
    /// cannot fill the cap and hide the other holders.
    #[cfg(unix)]
    #[test]
    fn a_process_holding_a_socket_through_many_descriptors_does_not_hide_other_holders() {
        let root = tempfile::tempdir().expect("tempdir");
        plant_process(root.path(), 100, "worker", &[7; 5]);
        plant_process(root.path(), 101, "a", &[7]);
        plant_process(root.path(), 102, "b", &[7]);

        let owners =
            socket_owners(root.path(), &BTreeSet::from([7]), in_a_while()).expect("readable");

        let mut holders = owners.holders[&7].clone();
        holders.sort();
        assert_eq!(
            holders,
            ["pid 100 (worker)", "pid 101 (a)", "pid 102 (b)"],
            "each process once, and no ellipsis"
        );
    }

    /// A process table that cannot be listed is a row that says so with the
    /// reason, never a row that claims no owner.
    #[test]
    fn an_unreadable_process_table_is_reported_not_read() {
        let missing = Path::new("/nonexistent-process-table-for-the-owner-scan");
        let row = annotated(LISTEN_ROW, missing, in_a_while());
        assert!(
            row.starts_with(&format!("{LISTEN_ROW} owner=not read (could not read ")),
            "{row}"
        );
    }

    /// A lingering socket has no process behind it, which is stated, and the
    /// process table is not scanned for it: the scan is never started while every
    /// row is lingering. A row with a process behind it does start it, which is
    /// what keeps the count from being vacuous.
    #[cfg(unix)]
    #[test]
    fn a_lingering_socket_has_no_owner_and_needs_no_scan() {
        let root = tempfile::tempdir().expect("tempdir");
        plant_process(root.path(), 4242, "python3", &[11111]);
        let scans = std::cell::Cell::new(0_u32);
        let counting = |wanted: &BTreeSet<u64>| {
            scans.set(scans.get() + 1);
            socket_owners(root.path(), wanted, in_a_while())
        };
        let lingering = "TIME-WAIT 127.0.0.1:11435 peer 127.0.0.1:41532 uid=0 inode=0";

        let annotated = rows_of(&annotate_listeners_with(
            Reading::Rows(vec![lingering.to_owned()]),
            &counting,
        ));
        assert_eq!(
            annotated,
            [format!(
                "{lingering} owner=none (lingering socket, no process behind it)"
            )]
        );
        assert_eq!(scans.get(), 0, "a lingering socket does not start a scan");

        let held = "LISTEN 127.0.0.1:11435 peer 0.0.0.0:0 uid=0 inode=11111";
        let annotated = rows_of(&annotate_listeners_with(
            Reading::Rows(vec![lingering.to_owned(), held.to_owned()]),
            &counting,
        ));
        assert_eq!(
            annotated[1],
            format!("{held} owner=pid 4242 (python3)"),
            "{annotated:?}"
        );
        assert_eq!(
            scans.get(),
            1,
            "a socket with a process behind it is scanned"
        );
    }

    /// A listing that could not be read stays unread, with its reason.
    #[test]
    fn an_unread_listing_is_left_as_it_was() {
        let unread = Reading::Unread("could not read /proc/net/tcp".to_owned());
        let missing = Path::new("/nonexistent-process-table-for-the-owner-scan");
        assert_eq!(
            annotate_listeners(unread.clone(), missing, in_a_while()),
            unread
        );
    }

    /// The report gives the count of each state before the rows, since a port can
    /// hold over a hundred lingering sockets; an empty or unread listing has no
    /// counts to give.
    #[test]
    fn the_report_counts_each_state_before_listing_the_rows() {
        let rows = vec![
            "TIME-WAIT 127.0.0.1:11435 peer 127.0.0.1:1 uid=0 inode=0".to_owned(),
            LISTEN_ROW.to_owned(),
            "TIME-WAIT 127.0.0.1:11435 peer 127.0.0.1:2 uid=0 inode=0".to_owned(),
        ];
        let text = render_listeners(&Reading::Rows(rows));
        assert!(
            text.starts_with(
                "    states: LISTEN 1, TIME-WAIT 2\n    TIME-WAIT 127.0.0.1:11435 peer"
            ),
            "{text}"
        );
        assert_eq!(render_listeners(&Reading::Rows(Vec::new())), "    none");
        assert_eq!(
            render_listeners(&Reading::Unread("why".to_owned())),
            "    not read: why"
        );
    }

    /// The listing of one port through the shared reader: a port with no sockets
    /// says none, one with a listener names its owner and counts its states, and
    /// a table that cannot be read says so.
    #[cfg(unix)]
    #[test]
    fn a_port_listing_reads_one_port_through_the_shared_reader() {
        let root = tempfile::tempdir().expect("tempdir");
        plant_process(root.path(), 4242, "python3", &[11111]);

        let quiet = port_listing_with(&files(TCP, Some(TCP6)), root.path(), 9);
        assert_eq!(quiet, "    none");

        let held = port_listing_with(&files(TCP, Some(TCP6)), root.path(), 11_435);
        assert_eq!(
            held,
            "    states: LISTEN 1\n    LISTEN 127.0.0.1:11435 peer 0.0.0.0:0 uid=0 inode=11111 \
             owner=pid 4242 (python3)"
        );

        let unreadable = |_: &str| Err(std::io::Error::other("denied"));
        let unread = port_listing_with(&unreadable, root.path(), 11_435);
        assert_eq!(unread, "    not read: could not read /proc/net/tcp: denied");
    }

    /// Through the real `/proc` of this host: a listener this test owns is found
    /// and attributed to this process, which is the case the lane needs where
    /// `ss` and `fuser` are absent.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_real_proc_attributes_a_listener_of_this_process_to_this_process() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind a listener");
        let port = listener.local_addr().expect("address").port();
        let text = port_listing(port);
        let pid = std::process::id();
        assert!(
            text.contains(&format!("LISTEN 127.0.0.1:{port} "))
                && text.contains(&format!("owner=pid {pid} (")),
            "{text}"
        );
        drop(listener);
    }
}
