// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! What a Lemonade runtime tree says about its llama.cpp backend, for a scenario
//! that found the backend in a state it did not expect (ROCMAI-1318).
//!
//! The runtime-33 install scenario expects the next install to reuse the pinned
//! backend. When it reinstalls instead, the install output alone cannot say
//! whether Lemonade did not list the backend as installed, the pin file moved, or
//! the build on disk is not the one the pin names. Each of those is one read of
//! the tree, so they are all taken at once and attached to the failure.
//!
//! Read-only apart from the `lemonade backends` listing, which is the same
//! command the engine runs to choose a backend, and the `lemonade status` run
//! beside it (below). Both run in the harness's own environment, not the
//! engine's managed library environment, so a listing that fails here is
//! evidence about that environment and not about the engine.
//!
//! The `backends` listing is given no `--host` or `--port`, here and in the engine
//! (`run_lemonade_backends_list` in `engines/lemonade`'s `llamacpp_backend.rs`),
//! unlike the engine's `status` poll (`wait_for_lemonade_cli_status`) and
//! `backends install`, which name the server it started. The Lemonade client
//! then checks `127.0.0.1:13305` and, when nothing answers there, listens for up
//! to 3 s for a loopback beacon from a `lemond` that broadcasts, and uses the
//! first it hears (`discover_local_server_port` and its caller in
//! `src/cpp/cli/main.cpp`, at the 2026.44.1 tag; discovery is skipped when
//! `--host`, `--port` or `--no-discovery` is given, and the client also reads
//! the first two from `LEMONADE_HOST` and `LEMONADE_PORT`). So the table can
//! describe a server other than the tree being examined.
//!
//! In nightly run 48242072714 the evidence listing succeeded after the install
//! had stopped the last server it started (that server's `install-lemond.log`,
//! which each spawn starts afresh on Unix, ends in its shutdown), so a server other than
//! that one answered it, while the tree held the backend the table called "not
//! installed". That does not show that the engine's own listing met the same
//! server. Two more sections show what is there to be met: the `lemonade status`
//! run with no `--host` or `--port`, a separate client run whose first line,
//! when a server answers, names that server's port (not necessarily the one
//! `backends` met), and (on Linux, in this process's PID namespace) the
//! processes named `lemond`, each with its state and, for one the engine
//! started, the tree it was started on (its first argument; a `lemond` started
//! another way may have none).
//!
//! Nightly run 45950344128 showed the listing calling `llamacpp:rocm`
//! "installable ... not installed" on a tree whose
//! `bin/llamacpp/rocm-stable/version.txt` named the pinned build, which the pin,
//! build-marker and install-log files this module reads do not explain. So the
//! tree under `bin/llamacpp` is listed too, with sizes and, on Unix, modes, to
//! show whether the server binary is where the engine looks for it and can run,
//! and so are the `.rocm-cli-*.json` records the engine keeps in the runtime
//! directory. All of it is read after the install under test has run, so it
//! shows the state that install left, not the one it found.
//!
//! Every listing and every group of files read here is bounded by a count (the
//! constants below), the bound counts everything it examines, `Err` items
//! included, and each one says in a row when it left something out. Apart from
//! the time allowed each `lemonade` client run (`CLIENT_TIMEOUT`) there is no
//! wall-clock deadline: it runs once, over a local tree and the process table.
//!
//! Never panics: it only runs while a scenario failure is being reported, and a
//! second panic would replace that report.

use std::fmt::Write as _;
use std::io::Read as _;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use crate::serve_log::slugify;

/// Most bytes of one file or one output stream kept in the evidence.
const MAX_BYTES: u64 = 64 * 1024;
/// Time allowed for each run of the `lemonade` client (`backends`, then
/// `status`, one after the other). A bound so a hung run cannot stall the
/// failure report. The client may also spend a few seconds listening for a
/// server's beacon before it asks anything (see the module docs).
const CLIENT_TIMEOUT: Duration = Duration::from_secs(30);
/// Levels of `bin/llamacpp` the tree lists: the entries of `bin/llamacpp` are
/// level 1, so a directory at level 4 is named and not opened. The engine looks
/// for the server in a backend directory or one build directory below it
/// (`find_binary_in` in `engines/lemonade`'s `llamacpp_backend.rs`), which is
/// levels 2 and 3; level 4 is listed as well so that a server extracted one
/// directory too deep is visible.
const MAX_TREE_DEPTH: usize = 4;
/// Most directories named in the whole tree; the rest are counted.
const MAX_TREE_DIRECTORIES: usize = 100;
/// Most files, links and other entries named in the whole tree, the always-listed
/// names within their own caps aside; the rest are counted.
const MAX_TREE_FILES: usize = 300;
/// Most files, links and other entries of one directory named, the always-listed
/// names within their own caps aside; the rest are counted.
const MAX_FILES_PER_DIRECTORY: usize = 40;
/// Most entries examined in one directory, `Err` items included, before the rest
/// are left unread. Every listing in this module (the tree's directories, the
/// `rocm*` build directories under `bin/llamacpp`, the runtime directory the
/// records are looked for in and the process table) is held to it by
/// [`read_bounded`].
const MAX_ENTRIES_READ_PER_DIRECTORY: usize = 2000;
/// Most always-listed names (see [`is_always_listed`]) one directory of the tree
/// lists outside the file caps. A real build directory holds one server binary and
/// one build marker; the room above that is for a leftover or a `.exe` beside it.
const MAX_ALWAYS_LISTED_PER_DIRECTORY: usize = 10;
/// Most always-listed names the whole tree lists outside the file caps. Past
/// either always-listed cap a name is an ordinary entry and counts against
/// [`MAX_FILES_PER_DIRECTORY`] and [`MAX_TREE_FILES`] like any other.
const MAX_ALWAYS_LISTED_IN_TREE: usize = 100;
/// Most `rocm*` build directories under `bin/llamacpp` whose `version.txt` is
/// read; the rest are counted.
const MAX_VERSION_FILES: usize = 20;
/// Most `.rocm-cli-*.json*` records read and attached; the rest are counted.
const MAX_RECORDS: usize = 20;
/// Names that start with one of these are listed whatever the file caps, up to
/// the always-listed caps: the server binary the engine looks for
/// (`find_llama_server_binary_for_backend` in `engines/lemonade`'s
/// `llamacpp_backend.rs`, by its `llama-server` name, `.exe` suffix included) and
/// the `version.txt` build marker this module already prints. The engine builds
/// its name with `platform_binary_name` in `install.rs`, which is not public, and
/// this crate does not depend on the engine crates, so the literal is repeated
/// here (as `lemonade_backend.rs` and `lemonade_diagnostics.rs` each repeat it)
/// and nothing ties it to the engine's.
const ALWAYS_LISTED_PREFIXES: [&str; 2] = ["llama-server", "version.txt"];
/// Most `lemond` processes listed; the rest are counted. Read only where the
/// process table is (see [`lemond_processes_in`]).
#[cfg(any(target_os = "linux", test))]
const MAX_LEMOND_PROCESSES: usize = 20;
/// Where the evidence is archived, under the suite's results directory.
const ARCHIVE_SUBDIR: &str = "lemonade-runtime-evidence";

/// The evidence for the Lemonade runtime tree at `runtime_dir`.
///
/// In order: the `lemonade backends` listing, the `lemonade status` run and the
/// `lemond` processes there are to be reached, then the files and the directory
/// tree that may explain what the listing says.
pub async fn collect(runtime_dir: &Path) -> String {
    let mut report = format!("Lemonade runtime tree: {}\n\n", runtime_dir.display());
    report.push_str(&lemonade_backends(runtime_dir, CLIENT_TIMEOUT).await);
    report.push('\n');
    report.push_str(&lemonade_status(runtime_dir, CLIENT_TIMEOUT).await);
    report.push('\n');
    report.push_str(&lemond_processes());
    report.push('\n');
    report.push_str(&files(runtime_dir));
    report
}

/// Write `evidence` under `results_dir`, which CI uploads, so it outlives the
/// scenario's temporary root. Returns where it went, or why it did not.
#[must_use]
pub fn archive(evidence: &str, results_dir: &Path, scenario: &str) -> String {
    let dir = results_dir.join(ARCHIVE_SUBDIR);
    if let Err(error) = std::fs::create_dir_all(&dir) {
        return format!(
            "<not archived: failed to create {}: {error}>",
            dir.display()
        );
    }
    let name = format!("{}.txt", slugify(scenario));
    match std::fs::write(dir.join(&name), evidence) {
        Ok(()) => format!("archived to {ARCHIVE_SUBDIR}/{name}"),
        Err(error) => format!(
            "<not archived: failed to write {}: {error}>",
            dir.join(&name).display()
        ),
    }
}

fn lemonade_binary(runtime_dir: &Path) -> std::path::PathBuf {
    runtime_dir.join(if cfg!(windows) {
        "lemonade.exe"
    } else {
        "lemonade"
    })
}

/// What `lemonade backends` says when run with the engine's arguments (no
/// `--host` or `--port`) but not its environment.
async fn lemonade_backends(runtime_dir: &Path, timeout: Duration) -> String {
    run_lemonade(
        runtime_dir,
        "backends",
        "run in the harness environment, not the engine's managed one, and given no \
         --host or --port: the client uses the default server or one it discovers",
        timeout,
    )
    .await
}

/// What `lemonade status` says in the same environment and with the same lack of
/// a target as [`lemonade_backends`]: when a server answers, its first line is
/// `Server is running on port <n>`, the port of the server the client reached,
/// and its table gives that server's version and loaded models; when none
/// answers, the client's own message says so and the exit status is not 0.
async fn lemonade_status(runtime_dir: &Path, timeout: Duration) -> String {
    run_lemonade(
        runtime_dir,
        "status",
        "same environment and no --host or --port: which server, if any, answers \
         the client when this run starts",
        timeout,
    )
    .await
}

/// `lemonade <subcommand>` from `runtime_dir`'s own client binary, with `how`
/// said in the heading, its exit status and both output streams (each clamped).
async fn run_lemonade(
    runtime_dir: &Path,
    subcommand: &str,
    how: &str,
    timeout: Duration,
) -> String {
    let binary = lemonade_binary(runtime_dir);
    let mut report = format!("== `{} {subcommand}` ({how}) ==\n", binary.display());
    let mut command = tokio::process::Command::new(&binary);
    command
        .arg(subcommand)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    match tokio::time::timeout(timeout, command.output()).await {
        Err(_) => {
            let _ = writeln!(report, "<did not finish within {timeout:?}; killed>");
        }
        Ok(Err(error)) => {
            let _ = writeln!(report, "<failed to run: {error}>");
        }
        Ok(Ok(output)) => {
            let _ = writeln!(report, "result: {}", output.status);
            for (stream, bytes) in [("stdout", &output.stdout), ("stderr", &output.stderr)] {
                let _ = writeln!(report, "-- {stream} --");
                report.push_str(&clamp(bytes));
                if !report.ends_with('\n') {
                    report.push('\n');
                }
            }
        }
    }
    report
}

/// The processes in this PID namespace named `lemond`, each with the tree it was
/// started on (for one the engine started).
///
/// The install under test stops each server it starts and waits for it
/// (`install_best_llamacpp_backend` and `best_llamacpp_backend_for_host` in
/// `engines/lemonade`'s `llamacpp_backend.rs`; the stop's result is discarded,
/// and `terminate_pid` in `engines/lemonade`'s `state.rs` can report it
/// unconfirmed), so one listed here is normally some other server, which the
/// listings above can describe.
fn lemond_processes() -> String {
    #[cfg(target_os = "linux")]
    return lemond_processes_in(Path::new("/proc"));
    #[cfg(not(target_os = "linux"))]
    String::from(
        "== lemond processes ==\n<not collected: only read from /proc, which this OS \
         does not have>\n",
    )
}

/// [`lemond_processes`] over the process table at `proc_root`, so a test can lay
/// one out. Names each pid with its state (the `State:` line of its `status`),
/// the executable it runs and its command line (whose first argument is the tree
/// the engine starts it on), and says when the table could not be read, when an
/// entry's `comm` could not be read (so that it could not be told apart from a
/// `lemond`), or when a bound left some of it out. A process that has exited and
/// not been reaped still has the name `lemond`, and shows as state `Z` with no
/// executable and an empty command line: it answers nothing, so read the state
/// before treating a row as a server.
#[cfg(any(target_os = "linux", test))]
fn lemond_processes_in(proc_root: &Path) -> String {
    let mut report = format!("== lemond processes ({}) ==\n", proc_root.display());
    let entries = match std::fs::read_dir(proc_root) {
        Ok(entries) => entries,
        Err(error) => {
            let _ = writeln!(report, "<cannot list: {error}>");
            return report;
        }
    };
    let read = read_bounded(entries, MAX_ENTRIES_READ_PER_DIRECTORY);
    let mut found: Vec<(u64, std::path::PathBuf)> = Vec::new();
    // Process entries whose name could not be read: a process that exited
    // mid-scan, or one `/proc` hides with `hidepid=1`. Any of them might have
    // been a `lemond`. (With `hidepid=2` the entry is not listed at all, so it
    // is not counted either.)
    let mut unreadable_names = 0_usize;
    for entry in &read.items {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u64>() else {
            continue;
        };
        match read_clamped(&entry.path().join("comm")) {
            Ok(comm) if comm.trim() == "lemond" => found.push((pid, entry.path())),
            Ok(_) => {}
            Err(_) => unreadable_names += 1,
        }
    }
    found.sort();
    if found.is_empty() {
        report.push_str("<none>\n");
    }
    let left_out = found.len().saturating_sub(MAX_LEMOND_PROCESSES);
    for (pid, dir) in found.iter().take(MAX_LEMOND_PROCESSES) {
        let state = read_clamped(&dir.join("status")).map_or_else(
            |error| format!("<cannot read: {error}>"),
            |text| {
                text.lines()
                    .find_map(|line| line.strip_prefix("State:"))
                    .map_or_else(
                        || "<no State line>".to_owned(),
                        |rest| rest.trim().to_owned(),
                    )
            },
        );
        let exe = std::fs::read_link(dir.join("exe")).map_or_else(
            |error| format!("<cannot read: {error}>"),
            |target| target.display().to_string(),
        );
        // Arguments are NUL-separated.
        let cmdline = read_clamped(&dir.join("cmdline")).map_or_else(
            |error| format!("<cannot read: {error}>"),
            |text| text.trim_end_matches('\0').replace('\0', " "),
        );
        let _ = writeln!(
            report,
            "pid {pid}: state {state}; exe {exe}; command line: {cmdline}"
        );
    }
    if left_out > 0 {
        let _ = writeln!(report, "<{left_out} more lemond processes not listed>");
    }
    if unreadable_names > 0 {
        let _ = writeln!(
            report,
            "<{unreadable_names} process entries whose name could not be read, so none \
             of them is known not to be a lemond>"
        );
    }
    report.push_str(&read.notes(proc_root));
    report
}

/// `resources/backend_versions.json`, every `bin/llamacpp/rocm*/version.txt`
/// (up to [`MAX_VERSION_FILES`]), the tree under `bin/llamacpp`, the
/// `.rocm-cli-*.json` records and `install-lemond.log`, each named by its path
/// whether or not it exists.
fn files(runtime_dir: &Path) -> String {
    let mut report = String::new();
    section(
        &mut report,
        &runtime_dir.join("resources/backend_versions.json"),
    );
    let llamacpp = runtime_dir.join("bin").join("llamacpp");
    match std::fs::read_dir(&llamacpp) {
        Err(error) => {
            let _ = writeln!(
                report,
                "== {} ==\n<cannot list: {error}>\n",
                llamacpp.display()
            );
        }
        Ok(entries) => {
            let read = read_bounded(entries, MAX_ENTRIES_READ_PER_DIRECTORY);
            let mut dirs: Vec<_> = read
                .items
                .iter()
                .filter(|entry| entry.file_name().to_string_lossy().starts_with("rocm"))
                .map(std::fs::DirEntry::path)
                .collect();
            dirs.sort();
            if dirs.is_empty() {
                let _ = writeln!(
                    report,
                    "== {}/rocm* ==\n<no such directory>\n",
                    llamacpp.display()
                );
            }
            let left_out = dirs.len().saturating_sub(MAX_VERSION_FILES);
            for dir in dirs.iter().take(MAX_VERSION_FILES) {
                section(&mut report, &dir.join("version.txt"));
            }
            if left_out > 0 {
                let _ = writeln!(
                    report,
                    "== {}/rocm* ==\n<{left_out} more directories not read>\n",
                    llamacpp.display()
                );
            }
            report.push_str(&read.notes(&llamacpp));
        }
    }
    report.push_str(&llamacpp_tree(runtime_dir));
    report.push_str(&records(runtime_dir));
    section(&mut report, &runtime_dir.join("install-lemond.log"));
    report
}

/// What [`read_bounded`] took from a directory listing.
struct Bounded<T> {
    items: Vec<T>,
    /// Items that were `Err`: counted toward the bound, and not in `items`.
    unreadable: usize,
    /// The listing had more items than the bound, and the rest were not looked at.
    cut_off: bool,
}

impl<T> Bounded<T> {
    /// Rows saying what the bound left out of `dir`'s listing, if anything. They
    /// are one row each so that no silent drop of an `Err` item or of the tail of
    /// a long listing is possible.
    fn notes(&self, dir: &Path) -> String {
        let mut notes = String::new();
        if self.unreadable > 0 {
            let _ = writeln!(
                notes,
                "== {} ==\n<{} entries could not be read>\n",
                dir.display(),
                self.unreadable
            );
        }
        if self.cut_off {
            let _ = writeln!(
                notes,
                "== {} ==\n<only the first {MAX_ENTRIES_READ_PER_DIRECTORY} entries were read>\n",
                dir.display()
            );
        }
        notes
    }
}

/// At most `limit` items of `listing`, every one of them counted whether it is
/// `Ok` or `Err`. An error that does not advance the count would let a listing
/// that keeps failing run the loop to the end of the directory, which is the stall
/// a bound exists to prevent (`Search::visit` in `lemonade_diagnostics.rs` counts
/// the same way). Whether an item beyond `limit` exists is learned by asking the
/// iterator for it, so exactly `limit` items is not a cut-off.
fn read_bounded<T>(
    listing: impl IntoIterator<Item = std::io::Result<T>>,
    limit: usize,
) -> Bounded<T> {
    let mut read = Bounded {
        items: Vec::new(),
        unreadable: 0,
        cut_off: false,
    };
    for (examined, item) in listing.into_iter().enumerate() {
        if examined >= limit {
            read.cut_off = true;
            break;
        }
        match item {
            Ok(item) => read.items.push(item),
            Err(_) => read.unreadable += 1,
        }
    }
    read
}

/// What is on disk under `bin/llamacpp`, one row per entry: its path from there,
/// its kind, and for a file its size and, on Unix, its mode. A link is named with
/// its target and not followed, so the walk does not leave the tree below
/// `bin/llamacpp` (the engine's own lookup does follow links, so a linked build
/// directory shows here as a link and nothing more). No cap truncates silently,
/// and each says in a row when it left something out:
/// [`MAX_TREE_DIRECTORIES`] directories and [`MAX_TREE_FILES`] other entries in
/// all, and [`MAX_FILES_PER_DIRECTORY`] other entries per directory, each with
/// how many; [`MAX_TREE_DEPTH`] levels and [`MAX_ENTRIES_READ_PER_DIRECTORY`]
/// items examined per directory, each with that it did, not how many. The names
/// in [`ALWAYS_LISTED_PREFIXES`] are listed outside the file caps, up to
/// [`MAX_ALWAYS_LISTED_PER_DIRECTORY`] per directory and
/// [`MAX_ALWAYS_LISTED_IN_TREE`] in all, and past those count as ordinary files.
/// An entry whose kind or metadata cannot be read is a file for the caps and
/// says so in its row.
fn llamacpp_tree(runtime_dir: &Path) -> String {
    tree_with(
        runtime_dir,
        std::fs::DirEntry::file_type,
        std::fs::DirEntry::metadata,
    )
}

/// The stat calls a [`Tree`] makes on an entry, taken as arguments so that a test
/// can make one fail: the standard library gives no way to make a real entry
/// fail either.
type FileTypeOf = fn(&std::fs::DirEntry) -> std::io::Result<std::fs::FileType>;
type MetadataOf = fn(&std::fs::DirEntry) -> std::io::Result<std::fs::Metadata>;

fn tree_with(runtime_dir: &Path, file_type_of: FileTypeOf, metadata_of: MetadataOf) -> String {
    let root = runtime_dir.join("bin").join("llamacpp");
    let mut tree = Tree {
        file_type_of,
        metadata_of,
        files_listed: 0,
        always_listed: 0,
        directories_listed: 0,
        report: format!(
            "== {} (tree, up to depth {MAX_TREE_DEPTH}) ==\n",
            root.display()
        ),
    };
    if let Err(error) = tree.walk(&root, Path::new(""), 1) {
        let _ = writeln!(tree.report, "<cannot list: {error}>");
    }
    tree.report.push('\n');
    tree.report
}

/// Whether `name` is one of the entries kept visible past the file caps.
fn is_always_listed(name: &str) -> bool {
    ALWAYS_LISTED_PREFIXES
        .iter()
        .any(|prefix| name.starts_with(prefix))
}

/// The state [`llamacpp_tree`] carries down the walk.
struct Tree {
    file_type_of: FileTypeOf,
    metadata_of: MetadataOf,
    /// Files, links and other entries named so far, the always-listed ones within
    /// their caps not counted.
    files_listed: usize,
    /// Always-listed entries named so far outside the file caps.
    always_listed: usize,
    /// Directories named so far.
    directories_listed: usize,
    report: String,
}

impl Tree {
    /// One level. `Err` is only for the directory it was asked to list; an entry
    /// that cannot be read is counted or written as such and the walk goes on.
    fn walk(&mut self, dir: &Path, shown_as: &Path, depth: usize) -> std::io::Result<()> {
        let read = read_bounded(std::fs::read_dir(dir)?, MAX_ENTRIES_READ_PER_DIRECTORY);
        let mut entries = read.items;
        entries.sort_by_key(std::fs::DirEntry::file_name);
        let mut files_here = 0_usize;
        let mut always_here = 0_usize;
        let mut files_skipped = 0_usize;
        let mut directories_skipped = 0_usize;
        for entry in entries {
            let name = entry.file_name();
            let path = entry.path();
            let shown = shown_as.join(&name);
            let file_type = (self.file_type_of)(&entry);
            if file_type.as_ref().is_ok_and(std::fs::FileType::is_dir) {
                if self.directories_listed >= MAX_TREE_DIRECTORIES {
                    directories_skipped += 1;
                    continue;
                }
                self.directories_listed += 1;
                if depth < MAX_TREE_DEPTH {
                    let _ = writeln!(self.report, "{}  dir", shown.display());
                    if let Err(error) = self.walk(&path, &shown, depth + 1) {
                        let _ =
                            writeln!(self.report, "{}  <cannot list: {error}>", shown.display());
                    }
                } else {
                    let _ = writeln!(self.report, "{}  dir  (not descended)", shown.display());
                }
                continue;
            }
            if is_always_listed(&name.to_string_lossy())
                && always_here < MAX_ALWAYS_LISTED_PER_DIRECTORY
                && self.always_listed < MAX_ALWAYS_LISTED_IN_TREE
            {
                always_here += 1;
                self.always_listed += 1;
            } else if files_here >= MAX_FILES_PER_DIRECTORY || self.files_listed >= MAX_TREE_FILES {
                files_skipped += 1;
                continue;
            } else {
                files_here += 1;
                self.files_listed += 1;
            }
            self.list_file(&entry, &file_type, &shown);
        }
        let label = if shown_as.as_os_str().is_empty() {
            ".".to_owned()
        } else {
            shown_as.display().to_string()
        };
        for (count, what) in [
            (files_skipped, "more files not listed"),
            (directories_skipped, "more directories not listed"),
            (read.unreadable, "entries could not be read"),
        ] {
            if count > 0 {
                let _ = writeln!(self.report, "{label}  <{count} {what}>");
            }
        }
        if read.cut_off {
            let _ = writeln!(
                self.report,
                "{label}  <only the first {MAX_ENTRIES_READ_PER_DIRECTORY} entries were read>"
            );
        }
        Ok(())
    }

    /// The row of one file, link or other entry that the caps let through. Its
    /// metadata is read here, only for a file that gets a row, and not for every
    /// name of the directory; the kind of each name comes from the directory entry
    /// (`DirEntry::file_type`), which costs no extra system call on Windows and
    /// most Unix platforms.
    fn list_file(
        &mut self,
        entry: &std::fs::DirEntry,
        file_type: &std::io::Result<std::fs::FileType>,
        shown: &Path,
    ) {
        let shown = shown.display();
        match file_type {
            Err(error) => {
                let _ = writeln!(self.report, "{shown}  <cannot stat: {error}>");
            }
            Ok(file_type) if file_type.is_file() => match (self.metadata_of)(entry) {
                Ok(metadata) => {
                    let _ = writeln!(
                        self.report,
                        "{shown}  file  {} bytes{}",
                        metadata.len(),
                        mode_suffix(&metadata)
                    );
                }
                Err(error) => {
                    let _ = writeln!(self.report, "{shown}  <cannot stat: {error}>");
                }
            },
            Ok(file_type) if file_type.is_symlink() => {
                let target = std::fs::read_link(entry.path()).map_or_else(
                    |error| format!("<unreadable: {error}>"),
                    |target| target.display().to_string(),
                );
                let _ = writeln!(self.report, "{shown}  link -> {target}");
            }
            Ok(_) => {
                let _ = writeln!(self.report, "{shown}  other");
            }
        }
    }
}

#[cfg(unix)]
fn mode_suffix(metadata: &std::fs::Metadata) -> String {
    use std::os::unix::fs::PermissionsExt as _;
    format!("  mode {:o}", metadata.permissions().mode() & 0o777)
}

#[cfg(not(unix))]
const fn mode_suffix(_metadata: &std::fs::Metadata) -> String {
    String::new()
}

/// Up to [`MAX_RECORDS`] of the files directly under `runtime_dir` whose name
/// starts `.rocm-cli-` and holds `.json`, in name order: the records the engine
/// keeps there between installs (a failed alignment writes
/// `.rocm-cli-alignment-failed.json`, which the steps in
/// `tests/e2e-cucumber/tests/e2e/lemonade_install_steps.rs` hard-code as
/// `ALIGNMENT_FAILURE_RECORD`). The rest are counted in a row, and the listing of
/// `runtime_dir` is bounded like every other ([`read_bounded`]).
/// The pattern is wider than that one name on purpose: a record renamed or added
/// by the engine is still attached, and so is a temporary file a crashed atomic
/// write left beside one (`rocm-core`'s `write_file_atomically`, in
/// `atomic_write.rs`, names it `<name>.tmp-<pid>-<millis>-<n>`). A link or
/// anything else that is not a regular file is named and not opened (see
/// [`read_clamped`]).
fn records(runtime_dir: &Path) -> String {
    let entries = match std::fs::read_dir(runtime_dir) {
        Ok(entries) => entries,
        Err(error) => {
            return format!(
                "== {} (records) ==\n<cannot list: {error}>\n\n",
                runtime_dir.display()
            );
        }
    };
    let read = read_bounded(entries, MAX_ENTRIES_READ_PER_DIRECTORY);
    let mut found: Vec<_> = read
        .items
        .iter()
        .filter(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            name.starts_with(".rocm-cli-") && name.contains(".json")
        })
        .map(std::fs::DirEntry::path)
        .collect();
    found.sort();
    let mut report = String::new();
    if found.is_empty() {
        let _ = writeln!(
            report,
            "== {} ==\n<none>\n",
            runtime_dir.join(".rocm-cli-*.json*").display()
        );
    }
    let left_out = found.len().saturating_sub(MAX_RECORDS);
    for path in found.iter().take(MAX_RECORDS) {
        section(&mut report, path);
    }
    if left_out > 0 {
        let _ = writeln!(
            report,
            "== {} ==\n<{left_out} more records not read>\n",
            runtime_dir.join(".rocm-cli-*.json*").display()
        );
    }
    report.push_str(&read.notes(runtime_dir));
    report
}

fn section(report: &mut String, path: &Path) {
    let _ = writeln!(report, "== {} ==", path.display());
    match read_clamped(path) {
        Ok(text) => report.push_str(&text),
        Err(error) => {
            let _ = write!(report, "<cannot read: {error}>");
        }
    }
    if !report.ends_with('\n') {
        report.push('\n');
    }
    report.push('\n');
}

/// The first [`MAX_BYTES`] of the regular file at `path`. Anything else, a link
/// included, is refused rather than opened, so the report does not carry a file
/// that `path` itself links to and a pipe cannot stall it. Only the last path
/// component is checked, so a link in a parent directory is followed, and the
/// kind is read just before the open, so a path swapped for a link in between is
/// not guarded against.
fn read_clamped(path: &Path) -> std::io::Result<String> {
    let file_type = std::fs::symlink_metadata(path)?.file_type();
    if !file_type.is_file() {
        let kind = if file_type.is_symlink() {
            "link"
        } else if file_type.is_dir() {
            "directory"
        } else {
            "other"
        };
        return Err(std::io::Error::other(format!(
            "not a regular file: not opened ({kind})"
        )));
    }
    let mut body = Vec::new();
    std::fs::File::open(path)?
        .take(MAX_BYTES + 1)
        .read_to_end(&mut body)?;
    Ok(clamp(&body))
}

fn clamp(bytes: &[u8]) -> String {
    let max = usize::try_from(MAX_BYTES).unwrap_or(usize::MAX);
    if bytes.len() <= max {
        return String::from_utf8_lossy(bytes).into_owned();
    }
    format!(
        "{}\n<truncated at {MAX_BYTES} bytes>",
        String::from_utf8_lossy(&bytes[..max])
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plants a stand-in `lemonade` client in `dir`, the way the repo's
    /// testing guide asks for any fake executable (`docs/testing/rust-tests.md`,
    /// "Tests that run a fake executable"): a plain write followed by a
    /// permission change leaves a window in which another test's spawn makes the
    /// first run fail with "Text file busy".
    #[cfg(unix)]
    fn stand_in_lemonade(dir: &Path, script: &str) {
        rocm_core::fake_executable::write_fake_executable(&dir.join("lemonade"), script).unwrap();
    }

    fn write(root: &Path, relative: &str, body: &str) {
        let path = root.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, body).unwrap();
    }

    #[test]
    fn every_rocm_build_version_file_is_included_and_other_backends_are_not() {
        let root = tempfile::tempdir().unwrap();
        write(
            root.path(),
            "resources/backend_versions.json",
            "{\"pin\":1}",
        );
        write(root.path(), "bin/llamacpp/rocm-stable/version.txt", "b1111");
        write(root.path(), "bin/llamacpp/rocm/version.txt", "b2222");
        write(root.path(), "bin/llamacpp/vulkan/version.txt", "b3333");
        write(root.path(), "install-lemond.log", "installed ok");
        let report = files(root.path());
        for expected in ["{\"pin\":1}", "b1111", "b2222", "installed ok"] {
            assert!(report.contains(expected), "missing `{expected}`:\n{report}");
        }
        assert!(!report.contains("b3333"), "vulkan is not ROCm:\n{report}");
    }

    /// Whether Lemonade lists a backend as installed presumably depends on what
    /// it finds on disk (not established), so the evidence shows the disk: where
    /// the server binary sits and how big it is.
    #[test]
    fn the_backend_tree_names_the_server_binary_where_it_sits() {
        let root = tempfile::tempdir().unwrap();
        write(root.path(), "bin/llamacpp/rocm-stable/version.txt", "b1111");
        write(
            root.path(),
            "bin/llamacpp/rocm-stable/build-b1111/llama-server",
            "binary",
        );
        let report = files(root.path());
        let server = Path::new("rocm-stable")
            .join("build-b1111")
            .join("llama-server");
        assert!(
            report.contains(&format!("{}  file  6 bytes", server.display())),
            "{report}"
        );
        assert!(report.contains("(tree, up to depth"), "{report}");
    }

    /// A directory left behind by an alignment that was killed half way, a build
    /// directory with no server in it, and a backend other than ROCm are each a
    /// row of the tree, so none of them has to be inferred from the files read
    /// below it.
    #[test]
    fn the_backend_tree_shows_leftovers_and_empty_build_directories() {
        let root = tempfile::tempdir().unwrap();
        write(root.path(), "bin/llamacpp/rocm-stable/version.txt", "b1111");
        std::fs::create_dir_all(root.path().join("bin/llamacpp/rocm-stable/build-b2222")).unwrap();
        std::fs::create_dir_all(root.path().join("bin/llamacpp/rocm-stable.pre-alignment"))
            .unwrap();
        std::fs::create_dir_all(root.path().join("bin/llamacpp/vulkan")).unwrap();
        let report = files(root.path());
        for expected in [
            "rocm-stable.pre-alignment  dir",
            "vulkan  dir",
            "build-b2222  dir",
        ] {
            assert!(report.contains(expected), "missing `{expected}`:\n{report}");
        }
    }

    #[test]
    fn a_missing_backend_tree_is_named_in_its_own_section() {
        let root = tempfile::tempdir().unwrap();
        let report = files(root.path());
        assert!(report.contains("(tree, up to depth"), "{report}");
        assert!(report.matches("<cannot list:").count() >= 2, "{report}");
    }

    /// Past the per-directory cap the files are counted, not listed. The server
    /// and version files sort before the libraries here and are exempt from the
    /// cap without using it up, so exactly the cap's worth of libraries follow
    /// them.
    #[test]
    fn a_crowded_directory_lists_the_cap_counts_the_rest_and_keeps_the_exempt_names() {
        let root = tempfile::tempdir().unwrap();
        for index in 0..(MAX_FILES_PER_DIRECTORY + 25) {
            write(
                root.path(),
                &format!("bin/llamacpp/rocm-stable/zlib{index:04}.so"),
                "x",
            );
        }
        write(root.path(), "bin/llamacpp/rocm-stable/llama-server", "bin");
        write(root.path(), "bin/llamacpp/rocm-stable/version.txt", "b1111");
        let tree = llamacpp_tree(root.path());
        assert!(tree.contains("llama-server  file  3 bytes"), "{tree}");
        assert!(tree.contains("version.txt  file  5 bytes"), "{tree}");
        let last_listed = format!("zlib{:04}.so", MAX_FILES_PER_DIRECTORY - 1);
        let first_unlisted = format!("zlib{MAX_FILES_PER_DIRECTORY:04}.so");
        assert!(tree.contains(&last_listed), "{tree}");
        assert!(!tree.contains(&first_unlisted), "{tree}");
        assert_eq!(
            tree.matches("zlib").count(),
            MAX_FILES_PER_DIRECTORY,
            "{tree}"
        );
        assert!(
            tree.contains("rocm-stable  <25 more files not listed>"),
            "{tree}"
        );
    }

    /// The whole-tree file cap counts what it leaves out and never takes the
    /// server binary or the build marker of a directory that comes later in the
    /// walk, and nothing is said twice.
    #[test]
    fn the_whole_tree_file_cap_spares_the_exempt_names_of_later_directories() {
        let root = tempfile::tempdir().unwrap();
        let backends = ["rocm", "rocm-nightly", "rocm-stable", "vulkan"];
        for backend in backends {
            for index in 0..MAX_FILES_PER_DIRECTORY {
                write(
                    root.path(),
                    &format!("bin/llamacpp/{backend}/lib{index:04}.so"),
                    "x",
                );
            }
            write(
                root.path(),
                &format!("bin/llamacpp/{backend}/llama-server"),
                "bin",
            );
            write(
                root.path(),
                &format!("bin/llamacpp/{backend}/version.txt"),
                "b1",
            );
        }
        // Four directories of 40 libraries is 160 files, under the 300 cap.
        assert!(!llamacpp_tree(root.path()).contains("not listed"));
        // Eight more directories take the total past it.
        for index in 0..8 {
            for lib in 0..MAX_FILES_PER_DIRECTORY {
                write(
                    root.path(),
                    &format!("bin/llamacpp/zz{index}/lib{lib:04}.so"),
                    "x",
                );
            }
            write(
                root.path(),
                &format!("bin/llamacpp/zz{index}/llama-server"),
                "bin",
            );
            write(
                root.path(),
                &format!("bin/llamacpp/zz{index}/version.txt"),
                "b1",
            );
        }
        let tree = llamacpp_tree(root.path());
        assert_eq!(tree.matches("llama-server").count(), 12, "{tree}");
        assert_eq!(tree.matches("version.txt").count(), 12, "{tree}");
        assert_eq!(tree.matches(".so").count(), MAX_TREE_FILES, "{tree}");
        // Twelve directories of 40 libraries against a cap of 300: seven are
        // listed whole, the eighth in part, and the last four not at all.
        assert_eq!(tree.matches("more files not listed").count(), 5, "{tree}");
    }

    #[test]
    fn directories_past_the_cap_are_counted_once() {
        let root = tempfile::tempdir().unwrap();
        for index in 0..(MAX_TREE_DIRECTORIES + 5) {
            std::fs::create_dir_all(root.path().join(format!("bin/llamacpp/d{index:04}"))).unwrap();
        }
        let tree = llamacpp_tree(root.path());
        assert_eq!(
            tree.matches("  dir").count(),
            MAX_TREE_DIRECTORIES,
            "{tree}"
        );
        assert_eq!(
            tree.matches("<5 more directories not listed>").count(),
            1,
            "{tree}"
        );
    }

    /// Entries of the fourth level are named, and a directory there is not opened.
    #[test]
    fn the_depth_cap_names_a_directory_without_opening_it() {
        let root = tempfile::tempdir().unwrap();
        write(root.path(), "bin/llamacpp/a/b/c/d/e/deep.txt", "x");
        write(root.path(), "bin/llamacpp/a/b/c/shallow.txt", "x");
        let tree = llamacpp_tree(root.path());
        let fourth_level = Path::new("a").join("b").join("c").join("d");
        assert!(
            tree.contains(&format!("{}  dir  (not descended)", fourth_level.display())),
            "{tree}"
        );
        assert!(tree.contains("shallow.txt"), "{tree}");
        assert!(!tree.contains("deep.txt"), "{tree}");
    }

    #[test]
    fn a_directory_with_more_entries_than_are_read_says_so() {
        let root = tempfile::tempdir().unwrap();
        for index in 0..=MAX_ENTRIES_READ_PER_DIRECTORY {
            write(root.path(), &format!("bin/llamacpp/f{index:05}"), "");
        }
        let tree = llamacpp_tree(root.path());
        assert!(
            tree.contains(&format!(
                ".  <only the first {MAX_ENTRIES_READ_PER_DIRECTORY} entries were read>"
            )),
            "{tree}"
        );
    }

    /// The tree is read-only and bounded: a link is named with its target and not
    /// followed, so a link back up the tree cannot make the walk run away.
    #[cfg(unix)]
    #[test]
    fn a_link_is_named_with_its_target_and_not_followed() {
        let root = tempfile::tempdir().unwrap();
        let llamacpp = root.path().join("bin/llamacpp");
        std::fs::create_dir_all(llamacpp.join("rocm-stable")).unwrap();
        std::os::unix::fs::symlink(&llamacpp, llamacpp.join("rocm-stable/loop")).unwrap();
        let tree = llamacpp_tree(root.path());
        assert!(
            tree.contains(&format!("loop  link -> {}", llamacpp.display())),
            "{tree}"
        );
        assert!(!tree.contains("loop/rocm-stable"), "{tree}");
    }

    /// A server that was extracted without its execute bit is the kind of thing the
    /// tree has to show, so the mode of each file is part of its row.
    #[cfg(unix)]
    #[test]
    fn each_files_mode_is_part_of_its_row() {
        use std::os::unix::fs::PermissionsExt as _;
        let root = tempfile::tempdir().unwrap();
        for (build, mode) in [("runs", 0o755), ("stuck", 0o644)] {
            let server = root
                .path()
                .join(format!("bin/llamacpp/rocm-stable/{build}/llama-server"));
            write(
                root.path(),
                &format!("bin/llamacpp/rocm-stable/{build}/llama-server"),
                "bin",
            );
            std::fs::set_permissions(&server, std::fs::Permissions::from_mode(mode)).unwrap();
        }
        let tree = llamacpp_tree(root.path());
        assert!(
            tree.contains(&format!(
                "{}  file  3 bytes  mode 755",
                Path::new("rocm-stable")
                    .join("runs")
                    .join("llama-server")
                    .display()
            )),
            "{tree}"
        );
        assert!(
            tree.contains(&format!(
                "{}  file  3 bytes  mode 644",
                Path::new("rocm-stable")
                    .join("stuck")
                    .join("llama-server")
                    .display()
            )),
            "{tree}"
        );
    }

    /// A failed alignment writes a record under the runtime directory, and whether
    /// it is there and what it says decide whether the next install skips the
    /// alignment, so every `.rocm-cli-*.json` is attached, and so is the temporary
    /// file a crashed atomic write leaves beside one.
    #[test]
    fn the_records_the_engine_keeps_in_the_runtime_directory_are_attached() {
        let root = tempfile::tempdir().unwrap();
        write(
            root.path(),
            ".rocm-cli-alignment-failed.json",
            "{\"target_rocm_version\":\"7.99.0\"}",
        );
        write(
            root.path(),
            ".rocm-cli-alignment-failed.json.tmp-12-34-0",
            "half written",
        );
        write(root.path(), ".rocm-cli-notes.txt", "not a record");
        write(root.path(), "unrelated.json", "{\"other\":1}");
        let report = files(root.path());
        assert!(
            report.contains(".rocm-cli-alignment-failed.json =="),
            "{report}"
        );
        assert!(
            report.contains("{\"target_rocm_version\":\"7.99.0\"}"),
            "{report}"
        );
        assert!(report.contains("half written"), "{report}");
        assert!(!report.contains("not a record"), "{report}");
        assert!(!report.contains("{\"other\":1}"), "{report}");
    }

    #[test]
    fn no_record_is_said_rather_than_left_out() {
        let root = tempfile::tempdir().unwrap();
        let report = files(root.path());
        assert!(report.contains(".rocm-cli-*.json*"), "{report}");
        assert!(report.contains("<none>"), "{report}");
    }

    /// A record that is a link is named and not opened: what it points at is
    /// outside the tree, and the report must not carry it.
    #[cfg(unix)]
    #[test]
    fn a_record_that_is_a_link_is_named_and_not_opened() {
        let root = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        write(elsewhere.path(), "secret.txt", "outside the tree");
        std::os::unix::fs::symlink(
            elsewhere.path().join("secret.txt"),
            root.path().join(".rocm-cli-alignment-failed.json"),
        )
        .unwrap();
        let report = records(root.path());
        assert!(
            report.contains("not a regular file: not opened (link)"),
            "{report}"
        );
        assert!(!report.contains("outside the tree"), "{report}");
    }

    /// Exactly as many entries as are read is not a cut-off, and says nothing.
    #[test]
    fn a_directory_with_exactly_the_entries_read_says_nothing_about_a_cut_off() {
        let root = tempfile::tempdir().unwrap();
        for index in 0..MAX_ENTRIES_READ_PER_DIRECTORY {
            write(root.path(), &format!("bin/llamacpp/f{index:05}"), "");
        }
        let tree = llamacpp_tree(root.path());
        assert!(!tree.contains("entries were read"), "{tree}");
    }

    /// A pipe in place of a file must not stall the failure report, which is what
    /// opening it would do: the guard refuses anything that is not a regular
    /// file, not only links. The read runs on its own thread so that a broken
    /// guard fails the test instead of hanging it.
    #[cfg(unix)]
    #[test]
    fn a_pipe_in_place_of_a_record_is_refused_not_opened() {
        let root = tempfile::tempdir().unwrap();
        let pipe = root.path().join(".rocm-cli-alignment-failed.json");
        let made = std::process::Command::new("mkfifo")
            .arg(&pipe)
            .status()
            .unwrap();
        assert!(made.success(), "mkfifo failed");
        let runtime_dir = root.path().to_path_buf();
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = sender.send(records(&runtime_dir));
        });
        let report = receiver
            .recv_timeout(Duration::from_secs(10))
            .expect("reading a pipe as a record stalled");
        assert!(
            report.contains("not a regular file: not opened (other)"),
            "{report}"
        );
    }

    /// An `Err` item is an item read: a listing that keeps failing stops at the
    /// bound like one that keeps succeeding, instead of running to its end. The
    /// iterator is made of errors alone, which the standard library cannot make a
    /// real `read_dir` yield.
    #[test]
    fn errors_count_toward_the_entries_read_bound() {
        let errors = (0..MAX_ENTRIES_READ_PER_DIRECTORY + 500)
            .map(|_| Err::<u8, _>(std::io::Error::other("injected")));
        let read = read_bounded(errors, MAX_ENTRIES_READ_PER_DIRECTORY);
        assert_eq!(read.unreadable, MAX_ENTRIES_READ_PER_DIRECTORY);
        assert!(read.items.is_empty());
        assert!(read.cut_off);
    }

    /// Successes and errors share the one bound, and the notes say both.
    #[test]
    fn successes_and_errors_share_the_entries_read_bound() {
        let limit = 10;
        let mixed = (0..limit + 5).map(|index| {
            if index % 2 == 0 {
                Ok(index)
            } else {
                Err(std::io::Error::other("injected"))
            }
        });
        let read = read_bounded(mixed, limit);
        assert_eq!(read.items, vec![0, 2, 4, 6, 8]);
        assert_eq!(read.unreadable, 5);
        assert!(read.cut_off);
        let notes = read.notes(Path::new("somewhere"));
        assert!(notes.contains("<5 entries could not be read>"), "{notes}");
        assert!(
            notes.contains(&format!(
                "<only the first {MAX_ENTRIES_READ_PER_DIRECTORY} entries were read>"
            )),
            "{notes}"
        );
    }

    /// Exactly the bound's worth of errors is not a cut-off.
    #[test]
    fn exactly_the_bound_of_errors_is_not_a_cut_off() {
        let errors = (0..MAX_ENTRIES_READ_PER_DIRECTORY)
            .map(|_| Err::<u8, _>(std::io::Error::other("injected")));
        let read = read_bounded(errors, MAX_ENTRIES_READ_PER_DIRECTORY);
        assert_eq!(read.unreadable, MAX_ENTRIES_READ_PER_DIRECTORY);
        assert!(!read.cut_off);
        assert!(
            read.notes(Path::new("somewhere"))
                .contains("could not be read")
        );
        assert!(
            !read
                .notes(Path::new("somewhere"))
                .contains("entries were read")
        );
    }

    fn failing_file_type(entry: &std::fs::DirEntry) -> std::io::Result<std::fs::FileType> {
        if entry.file_name().to_string_lossy().starts_with("bad") {
            Err(std::io::Error::other("injected kind failure"))
        } else {
            entry.file_type()
        }
    }

    fn failing_metadata(entry: &std::fs::DirEntry) -> std::io::Result<std::fs::Metadata> {
        if entry.file_name().to_string_lossy().starts_with("bad") {
            Err(std::io::Error::other("injected stat failure"))
        } else {
            entry.metadata()
        }
    }

    /// An entry whose kind cannot be read is a file for the caps: past the
    /// per-directory cap its rows are counted and not written, so a directory of
    /// failing entries cannot write a row per entry. The server binary still
    /// shows, failing or not.
    #[test]
    fn entries_whose_kind_cannot_be_read_count_toward_the_file_cap() {
        let root = tempfile::tempdir().unwrap();
        for index in 0..(MAX_FILES_PER_DIRECTORY + 7) {
            write(
                root.path(),
                &format!("bin/llamacpp/rocm-stable/bad{index:04}"),
                "x",
            );
        }
        write(root.path(), "bin/llamacpp/rocm-stable/llama-server", "bin");
        let tree = tree_with(root.path(), failing_file_type, std::fs::DirEntry::metadata);
        assert_eq!(
            tree.matches("  <cannot stat: injected kind failure>")
                .count(),
            MAX_FILES_PER_DIRECTORY,
            "{tree}"
        );
        assert!(
            tree.contains("rocm-stable  <7 more files not listed>"),
            "{tree}"
        );
        assert!(tree.contains("llama-server  file  3 bytes"), "{tree}");
        let server_failing = tree_with(
            root.path(),
            |entry| {
                if entry.file_name() == "llama-server" {
                    Err(std::io::Error::other("injected kind failure"))
                } else {
                    entry.file_type()
                }
            },
            std::fs::DirEntry::metadata,
        );
        assert!(
            server_failing.contains("llama-server  <cannot stat: injected kind failure>"),
            "{server_failing}"
        );
    }

    /// The same for a file whose metadata cannot be read once it is to be listed.
    #[test]
    fn files_whose_metadata_cannot_be_read_count_toward_the_file_cap() {
        let root = tempfile::tempdir().unwrap();
        for index in 0..(MAX_FILES_PER_DIRECTORY + 7) {
            write(
                root.path(),
                &format!("bin/llamacpp/rocm-stable/bad{index:04}"),
                "x",
            );
        }
        let tree = tree_with(root.path(), std::fs::DirEntry::file_type, failing_metadata);
        assert_eq!(
            tree.matches("  <cannot stat: injected stat failure>")
                .count(),
            MAX_FILES_PER_DIRECTORY,
            "{tree}"
        );
        assert!(
            tree.contains("rocm-stable  <7 more files not listed>"),
            "{tree}"
        );
    }

    /// Many entries named like the server binary are not unbounded: a directory
    /// lists [`MAX_ALWAYS_LISTED_PER_DIRECTORY`] of them outside the file cap, and
    /// the rest are ordinary files that the cap counts.
    #[test]
    fn always_listed_names_are_capped_per_directory() {
        let root = tempfile::tempdir().unwrap();
        let total = MAX_ALWAYS_LISTED_PER_DIRECTORY + MAX_FILES_PER_DIRECTORY + 10;
        for index in 0..total {
            write(
                root.path(),
                &format!("bin/llamacpp/rocm-stable/llama-server.{index:04}"),
                "x",
            );
        }
        let tree = llamacpp_tree(root.path());
        assert_eq!(
            tree.matches("llama-server.").count(),
            MAX_ALWAYS_LISTED_PER_DIRECTORY + MAX_FILES_PER_DIRECTORY,
            "{tree}"
        );
        assert!(
            tree.contains("rocm-stable  <10 more files not listed>"),
            "{tree}"
        );
    }

    /// The always-listed names of the whole tree are capped too: once the file cap
    /// of the tree is spent, the names past [`MAX_ALWAYS_LISTED_IN_TREE`] are
    /// counted and not written.
    #[test]
    fn always_listed_names_are_capped_across_the_tree() {
        let root = tempfile::tempdir().unwrap();
        // Eight directories of 40 libraries spend the tree's 300-file cap.
        for dir in 0..8 {
            for lib in 0..MAX_FILES_PER_DIRECTORY {
                write(
                    root.path(),
                    &format!("bin/llamacpp/a{dir}/lib{lib:04}.so"),
                    "x",
                );
            }
        }
        // Eleven directories of ten server-named files: the first ten directories
        // use the tree's 100, the eleventh finds them spent.
        let full_directories = MAX_ALWAYS_LISTED_IN_TREE / MAX_ALWAYS_LISTED_PER_DIRECTORY;
        for dir in 0..=full_directories {
            for index in 0..MAX_ALWAYS_LISTED_PER_DIRECTORY {
                write(
                    root.path(),
                    &format!("bin/llamacpp/z{dir:02}/llama-server.{index}"),
                    "x",
                );
            }
        }
        let tree = llamacpp_tree(root.path());
        assert_eq!(
            tree.matches("llama-server.").count(),
            MAX_ALWAYS_LISTED_IN_TREE,
            "{tree}"
        );
        assert_eq!(
            tree.matches(&format!(
                "z{full_directories:02}  <{MAX_ALWAYS_LISTED_PER_DIRECTORY} more files not listed>"
            ))
            .count(),
            1,
            "{tree}"
        );
    }

    /// Records past the cap are counted, not read, and the cut is in a row.
    #[test]
    fn records_past_the_cap_are_counted_not_read() {
        let root = tempfile::tempdir().unwrap();
        for index in 0..(MAX_RECORDS + 10) {
            write(
                root.path(),
                &format!(".rocm-cli-r{index:02}.json"),
                &format!("body-{index:02}"),
            );
        }
        let report = records(root.path());
        assert_eq!(report.matches("body-").count(), MAX_RECORDS, "{report}");
        let last_read = format!("body-{:02}", MAX_RECORDS - 1);
        let first_unread = format!("body-{MAX_RECORDS:02}");
        assert!(report.contains(&last_read), "{report}");
        assert!(!report.contains(&first_unread), "{report}");
        assert!(report.contains("<10 more records not read>"), "{report}");
    }

    /// Exactly the cap of records is not a cut-off.
    #[test]
    fn exactly_the_cap_of_records_says_nothing_about_a_cut_off() {
        let root = tempfile::tempdir().unwrap();
        for index in 0..MAX_RECORDS {
            write(root.path(), &format!(".rocm-cli-r{index:02}.json"), "x");
        }
        assert!(!records(root.path()).contains("not read"));
    }

    /// The runtime directory is listed under the same entries-read bound as the
    /// tree, and a cut says so.
    #[test]
    fn a_runtime_directory_with_more_entries_than_are_read_says_so() {
        let root = tempfile::tempdir().unwrap();
        for index in 0..=MAX_ENTRIES_READ_PER_DIRECTORY {
            write(root.path(), &format!("f{index:05}"), "");
        }
        let report = records(root.path());
        assert!(
            report.contains(&format!(
                "<only the first {MAX_ENTRIES_READ_PER_DIRECTORY} entries were read>"
            )),
            "{report}"
        );
    }

    /// The `rocm*` build directories are counted too: past the cap their version
    /// files are not read, and the row says how many were left out.
    #[test]
    fn version_files_past_the_cap_are_counted_not_read() {
        let root = tempfile::tempdir().unwrap();
        for index in 0..(MAX_VERSION_FILES + 5) {
            write(
                root.path(),
                &format!("bin/llamacpp/rocm{index:02}/version.txt"),
                &format!("build-{index:02}"),
            );
        }
        let report = files(root.path());
        assert_eq!(
            report.matches("build-").count(),
            MAX_VERSION_FILES,
            "{report}"
        );
        let first_unread = format!("build-{MAX_VERSION_FILES:02}");
        assert!(!report.contains(&first_unread), "{report}");
        assert!(report.contains("<5 more directories not read>"), "{report}");
    }

    /// `bin/llamacpp` is listed twice, for the `rocm*` build directories and for
    /// the tree, and a cut of its entries is announced by both.
    #[test]
    fn a_llamacpp_directory_with_more_entries_than_are_read_says_so_twice() {
        let root = tempfile::tempdir().unwrap();
        for index in 0..=MAX_ENTRIES_READ_PER_DIRECTORY {
            write(root.path(), &format!("bin/llamacpp/f{index:05}"), "");
        }
        let report = files(root.path());
        let cut = format!("<only the first {MAX_ENTRIES_READ_PER_DIRECTORY} entries were read>");
        assert_eq!(report.matches(&cut).count(), 2, "{report}");
    }

    #[test]
    fn a_missing_file_is_named_not_skipped() {
        let root = tempfile::tempdir().unwrap();
        let report = files(root.path());
        for name in ["backend_versions.json", "install-lemond.log"] {
            assert!(report.contains(name), "`{name}` not named:\n{report}");
        }
        assert!(report.contains("<cannot read:"), "{report}");
        assert!(report.contains("<cannot list:"), "{report}");
    }

    #[test]
    fn a_llamacpp_directory_with_no_rocm_build_says_so() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(root.path().join("bin/llamacpp/vulkan")).unwrap();
        let report = files(root.path());
        assert!(
            report.contains("rocm*/ ==") || report.contains("/rocm* =="),
            "{report}"
        );
        assert!(report.contains("<no such directory>"), "{report}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_listing_that_outlives_its_timeout_is_killed_and_reported() {
        let root = tempfile::tempdir().unwrap();
        stand_in_lemonade(root.path(), "#!/bin/sh\nexec sleep 30\n");
        let started = std::time::Instant::now();
        let report = lemonade_backends(root.path(), Duration::from_millis(200)).await;
        assert!(report.contains("did not finish within"), "{report}");
        assert!(started.elapsed() < Duration::from_secs(10), "not bounded");
    }

    #[test]
    fn a_rocm_build_directory_without_a_version_file_is_still_named() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(root.path().join("bin/llamacpp/rocm-nightly")).unwrap();
        let report = files(root.path());
        // Separators differ by platform, so the directory and the file are asserted apart.
        assert!(report.contains("rocm-nightly"), "{report}");
        assert!(report.contains("version.txt"), "{report}");
        assert!(report.contains("<cannot read:"), "{report}");
    }

    #[test]
    fn a_large_file_is_truncated_and_says_so() {
        let root = tempfile::tempdir().unwrap();
        let big = "x".repeat(usize::try_from(MAX_BYTES).unwrap() + 10);
        write(root.path(), "install-lemond.log", &big);
        let report = files(root.path());
        assert!(report.contains("<truncated at"), "{report}");
        assert!(report.len() < big.len() + 1024);
    }

    #[tokio::test]
    async fn a_missing_lemonade_binary_is_reported_and_the_files_still_follow() {
        let root = tempfile::tempdir().unwrap();
        write(root.path(), "install-lemond.log", "log body");
        let report = collect(root.path()).await;
        assert!(report.contains("backends` ("), "{report}");
        assert!(report.contains("status` ("), "{report}");
        assert!(report.contains("<failed to run:"), "{report}");
        assert!(report.contains("log body"), "{report}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn the_backends_listing_is_captured_with_its_exit_status() {
        let root = tempfile::tempdir().unwrap();
        stand_in_lemonade(
            root.path(),
            "#!/bin/sh\necho \"args: $*\"\necho warn >&2\nexit 3\n",
        );
        let report = lemonade_backends(root.path(), CLIENT_TIMEOUT).await;
        assert!(report.contains("args: backends"), "{report}");
        assert!(report.contains("warn"), "{report}");
        assert!(report.contains("result: exit status: 3"), "{report}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn the_status_is_run_with_no_target_and_its_output_and_exit_status_kept() {
        let root = tempfile::tempdir().unwrap();
        stand_in_lemonade(
            root.path(),
            "#!/bin/sh\necho \"args: [$*]\"\necho \"Server is running on port 4242\"\n",
        );
        let report = lemonade_status(root.path(), CLIENT_TIMEOUT).await;
        assert!(report.contains("lemonade status` ("), "{report}");
        // Neither `--host` nor `--port`: the point is to see which server the
        // client finds for itself, as the engine's listing does.
        assert!(report.contains("args: [status]"), "{report}");
        assert!(
            report.contains("Server is running on port 4242"),
            "{report}"
        );
        assert!(report.contains("result: exit status: 0"), "{report}");
    }

    /// What this pins is the order of the sections and what each client run is
    /// given. That the process section reads the host's process table is
    /// `the_host_process_table_lists_a_running_lemond`'s.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn the_collected_evidence_runs_backends_then_status_then_the_process_section_then_the_files()
     {
        let root = tempfile::tempdir().unwrap();
        stand_in_lemonade(root.path(), "#!/bin/sh\necho \"args: [$*]\"\n");
        let report = collect(root.path()).await;
        let listing = report.find("args: [backends]").expect(&report);
        let status = report.find("args: [status]").expect(&report);
        let processes = report.find("== lemond processes (").expect(&report);
        let files = report.find("install-lemond.log").expect(&report);
        assert!(
            listing < status && status < processes && processes < files,
            "{report}"
        );
    }

    /// The listing reads this host's own process table: a script named `lemond`
    /// is a process the kernel names `lemond` (it names a script's process after
    /// the script file), and the listing shows it with its state and command line.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_host_process_table_lists_a_running_lemond() {
        let root = tempfile::tempdir().unwrap();
        let script = root.path().join("lemond");
        // `read` is a builtin and waits on the pipe the test holds, so no other
        // process is left behind when the test ends.
        rocm_core::fake_executable::write_fake_executable(&script, "#!/bin/sh\nread _line\n")
            .unwrap();
        let mut child = std::process::Command::new(&script)
            .arg("tree-argument-of-the-test")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let row = format!("\npid {}: state ", child.id());
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let report = loop {
            let report = lemond_processes();
            if report.contains(&row) || std::time::Instant::now() > deadline {
                break report;
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        drop(child.stdin.take());
        let _ = child.wait();
        assert!(
            report.starts_with("== lemond processes (/proc) =="),
            "{report}"
        );
        assert!(report.contains(&row), "{report}");
        // The argument is not part of the script's path, so it is in the command
        // line only because the process was given it.
        assert!(report.contains(" tree-argument-of-the-test"), "{report}");
    }

    /// A process table with the entries `lemond_processes_in` reads: `comm` and
    /// `cmdline` per pid directory, as `/proc` lays them out.
    fn proc_entry(root: &Path, pid: &str, comm: &str, cmdline: Option<&str>) {
        write(root, &format!("{pid}/comm"), comm);
        if let Some(cmdline) = cmdline {
            write(root, &format!("{pid}/cmdline"), cmdline);
        }
    }

    /// The `status` file of an entry laid out by [`proc_entry`]: only the line the
    /// listing reads, in the shape the kernel writes it.
    fn proc_state(root: &Path, pid: &str, state: &str) {
        write(
            root,
            &format!("{pid}/status"),
            &format!("Name:\tlemond\nState:\t{state}\nPid:\t{pid}\n"),
        );
    }

    #[test]
    fn only_lemond_processes_are_listed_with_the_tree_each_was_started_on() {
        let proc = tempfile::tempdir().unwrap();
        let first_cmdline = format!(
            "{}\0",
            [
                "/opt/a/lemond",
                "/opt/a/runtime",
                "--host",
                "127.0.0.1",
                "--port",
                "13305"
            ]
            .join("\0")
        );
        proc_entry(proc.path(), "4101", "lemond\n", Some(&first_cmdline));
        proc_entry(
            proc.path(),
            "93",
            "lemond\n",
            Some("/opt/b/lemond\0/opt/b/runtime\0"),
        );
        proc_state(proc.path(), "4101", "S (sleeping)");
        proc_state(proc.path(), "93", "R (running)");
        proc_entry(proc.path(), "55", "bash\n", Some("bash\0-c\0lemond\0"));
        // Names that only start like it: the client, and a helper.
        proc_entry(proc.path(), "56", "lemonade\n", Some("lemonade\0status\0"));
        proc_entry(
            proc.path(),
            "57",
            "lemond-helper\n",
            Some("lemond-helper\0"),
        );
        // Not a pid, and not a process: `/proc` has such entries.
        write(proc.path(), "self/comm", "lemond\n");
        let report = lemond_processes_in(proc.path());
        assert!(
            report.contains("pid 93: state R (running); exe <cannot read: ")
                && report.contains("command line: /opt/b/lemond /opt/b/runtime"),
            "{report}"
        );
        assert!(
            report.contains("pid 4101: state S (sleeping); exe "),
            "{report}"
        );
        assert!(
            report.contains(
                "command line: /opt/a/lemond /opt/a/runtime --host 127.0.0.1 --port 13305"
            ),
            "{report}"
        );
        assert!(!report.contains("pid 55"), "{report}");
        assert!(!report.contains("<none>"), "{report}");
        // Two processes and nothing else: the `self` directory is not a pid, so it
        // is not a row (a name that failed to parse as a pid would show as one).
        assert_eq!(report.matches("\npid ").count(), 2, "{report}");
        // In pid order, not directory order.
        assert!(report.find("pid 93").unwrap() < report.find("pid 4101").unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn a_lemond_process_names_the_executable_it_runs() {
        let proc = tempfile::tempdir().unwrap();
        proc_entry(proc.path(), "7", "lemond\n", Some("lemond\0"));
        std::os::unix::fs::symlink("/opt/c/lemond", proc.path().join("7").join("exe")).unwrap();
        let report = lemond_processes_in(proc.path());
        assert!(
            report.contains("pid 7: state <cannot read: ")
                && report.contains("; exe /opt/c/lemond;"),
            "{report}"
        );
    }

    #[test]
    fn a_process_table_with_no_lemond_says_none_and_an_unreadable_one_says_why() {
        let proc = tempfile::tempdir().unwrap();
        proc_entry(proc.path(), "12", "sshd\n", Some("sshd\0"));
        assert!(
            lemond_processes_in(proc.path()).contains("<none>"),
            "a table with no lemond must say so"
        );
        let report = lemond_processes_in(&proc.path().join("missing"));
        assert!(report.contains("<cannot list: "), "{report}");
    }

    #[test]
    fn a_process_that_exited_and_was_not_reaped_shows_its_state() {
        let proc = tempfile::tempdir().unwrap();
        // What the kernel gives for a zombie: the name stays, the command line
        // reads as empty and there is no executable link.
        proc_entry(proc.path(), "4467", "lemond\n", Some(""));
        proc_state(proc.path(), "4467", "Z (zombie)");
        let report = lemond_processes_in(proc.path());
        assert!(
            report.contains("pid 4467: state Z (zombie); exe <cannot read: ")
                && report.contains("; command line: \n"),
            "{report}"
        );
    }

    #[test]
    fn a_status_file_with_no_state_line_is_said_so() {
        let proc = tempfile::tempdir().unwrap();
        proc_entry(proc.path(), "5", "lemond\n", Some("lemond\0"));
        write(proc.path(), "5/status", "Name:\tlemond\n");
        let report = lemond_processes_in(proc.path());
        assert!(report.contains("pid 5: state <no State line>;"), "{report}");
    }

    #[test]
    fn an_entry_whose_name_cannot_be_read_is_counted_not_dropped() {
        let proc = tempfile::tempdir().unwrap();
        // A process that exited mid-scan leaves a directory with no `comm`.
        std::fs::create_dir_all(proc.path().join("88")).unwrap();
        std::fs::create_dir_all(proc.path().join("89")).unwrap();
        proc_entry(proc.path(), "90", "sshd\n", Some("sshd\0"));
        let report = lemond_processes_in(proc.path());
        assert!(report.contains("<none>"), "{report}");
        assert!(
            report.contains("<2 process entries whose name could not be read"),
            "{report}"
        );
    }

    #[test]
    fn a_process_without_a_readable_command_line_is_still_named() {
        let proc = tempfile::tempdir().unwrap();
        proc_entry(proc.path(), "31", "lemond\n", None);
        let report = lemond_processes_in(proc.path());
        assert!(report.contains("pid 31: "), "{report}");
        assert!(report.contains("command line: <cannot read: "), "{report}");
    }

    #[test]
    fn lemond_processes_past_the_cap_are_counted_not_listed() {
        let proc = tempfile::tempdir().unwrap();
        for pid in 1..=(MAX_LEMOND_PROCESSES + 3) {
            proc_entry(proc.path(), &pid.to_string(), "lemond\n", Some("lemond\0"));
        }
        let report = lemond_processes_in(proc.path());
        assert_eq!(
            report.matches("\npid ").count(),
            MAX_LEMOND_PROCESSES,
            "{report}"
        );
        assert!(
            report.contains("<3 more lemond processes not listed>"),
            "{report}"
        );
        // The lowest pids are the ones kept.
        assert!(report.contains("\npid 1: "), "{report}");
        assert!(
            report.contains(&format!("\npid {MAX_LEMOND_PROCESSES}: ")),
            "{report}"
        );
        assert!(
            !report.contains(&format!("\npid {}: ", MAX_LEMOND_PROCESSES + 1)),
            "{report}"
        );
    }

    /// Five pids made in an order that no directory listing order (creation,
    /// reverse creation) already gives sorted, so only the sort can put them in
    /// numeric order, which text order does not give (`12000` sorts before `4101`
    /// as text).
    #[test]
    fn lemond_processes_are_listed_in_numeric_pid_order() {
        let proc = tempfile::tempdir().unwrap();
        for pid in ["4101", "93", "12000", "7", "250"] {
            proc_entry(proc.path(), pid, "lemond\n", Some("lemond\0"));
        }
        let report = lemond_processes_in(proc.path());
        let positions: Vec<usize> = ["7", "93", "250", "4101", "12000"]
            .iter()
            .map(|pid| report.find(&format!("\npid {pid}: ")).expect(&report))
            .collect();
        assert!(
            positions.windows(2).all(|pair| pair[0] < pair[1]),
            "{report}"
        );
    }

    /// The process table is held to the same bound as every other listing here:
    /// past it, the report says so, so a `lemond` among the entries left unread is
    /// not read as absent.
    #[test]
    fn a_process_table_with_more_entries_than_are_read_says_so() {
        let proc = tempfile::tempdir().unwrap();
        for index in 0..=MAX_ENTRIES_READ_PER_DIRECTORY {
            std::fs::create_dir_all(proc.path().join(format!("{}", 100_000 + index))).unwrap();
        }
        let report = lemond_processes_in(proc.path());
        assert!(
            report.contains(&format!(
                "<only the first {MAX_ENTRIES_READ_PER_DIRECTORY} entries were read>"
            )),
            "{report}"
        );
    }

    #[test]
    fn the_archive_lands_under_the_results_directory() {
        let results = tempfile::tempdir().unwrap();
        let outcome = archive("evidence body", results.path(), "runtime-33 - A scenario");
        assert_eq!(
            outcome,
            "archived to lemonade-runtime-evidence/runtime-33-a-scenario.txt"
        );
        let body = std::fs::read_to_string(
            results
                .path()
                .join("lemonade-runtime-evidence/runtime-33-a-scenario.txt"),
        )
        .unwrap();
        assert_eq!(body, "evidence body");
    }
}
