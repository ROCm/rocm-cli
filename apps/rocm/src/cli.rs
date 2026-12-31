// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The `rocm` command line definition: the top-level `Cli` and the root `Command`.
//! The verb enums nested under it are in `cli/subcommands.rs` and the clap value
//! enums behind its arguments in `cli_args.rs`.
//!
//! Declaration order, here and in `cli/subcommands.rs`, sets the order of the help
//! lists, so a reorder is a visible change. The dispatch over `Command` is in
//! `main.rs`.

pub(crate) use crate::cli_args::{DevicePolicyArg, InstallFormat, Provider, SandboxToolArg};
use crate::cli_args::{DiagnoseEngineArg, FrameworkArg};
use crate::{bootstrap, chat, remote};
use clap::{Parser, Subcommand};
use rocm_core::DEFAULT_LOCAL_HOST;
use std::path::PathBuf;

/// User-selectable serving engines, in the order shown in `--help` and shell
/// completions. Used as the clap `value_parser` for every user-facing argument
/// that names an engine to serve, install, open a shell in or set as a
/// preference (`serve --engine`, `engines install`/`shell`, and the
/// engine-setting `config` commands), so the possible values stay in sync
/// across those commands.
/// `diagnose --engine` is narrower on purpose: it takes `DiagnoseEngineArg`,
/// only the engines the diagnosis catalog tells apart.
pub(crate) const SUPPORTED_ENGINES: [&str; 3] = ["lemonade", "vllm", "aim"];

#[derive(Parser, Debug)]
#[command(
    name = "rocm",
    about = "ROCm AI Command Center CLI",
    long_about = "ROCm AI Command Center CLI: install ROCm, manage local inference engines, \
and run OpenAI-compatible model servers on AMD GPUs.\n\n\
Run `rocm` with no subcommand to open the interactive launcher (TUI). Use `rocm examine` \
to check that your GPU and ROCm install are ready, then `rocm serve <model>` to start a server.",
    version,
    // The `chat` example was dropped from this list when `chat` became
    // `[preview]`: promoting a command as a headline example while marking it
    // preview elsewhere contradicts itself. `engines list` keeps the six-step
    // narrative and is in scope.
    after_help = "EXAMPLES:\n  \
rocm examine                      Check GPU and ROCm install\n  \
rocm install sdk                  Install ROCm wheels in a managed environment\n  \
rocm engines list                 Show the local inference engines available\n  \
rocm model                        List models this machine can run\n  \
rocm serve qwen                   Start a local OpenAI-compatible server\n  \
rocm services list                Show running model servers\n\n\
Commands marked [preview] work but are outside the Tech Preview's supported\n\
scope: treat them as unfinished and do not depend on their behaviour yet.\n\n\
Run `rocm <command> --help` for details and examples on any command."
)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) command: Option<Command>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum Command {
    /// Check this computer's GPU, ROCm install, engines, and setup folders.
    ///
    /// By default it prints a short result that fits one screen: whether a GPU
    /// and a ROCm install were found, the driver state (with what is missing
    /// when the driver is not ready), and whether ROCm can use the GPU. Use
    /// --verbose for the full report (every host detail, the runtime state and
    /// the engine inventory) or --json for the machine-readable one.
    ///
    /// Both text reports end with a `Next step:` line naming the command to run
    /// next for this machine, for example `rocm diagnose` when the GPU is not
    /// visible yet (including a WSL host whose driver path is not ready) or
    /// `rocm install sdk` when it is and no matching SDK is installed. It is
    /// left out where no `rocm` command applies, such as a GPU with no Vulkan
    /// driver found, or one the probe could not confirm.
    ///
    /// A ROCm install counts whether or not the CLI set it up: one under
    /// `/opt/rocm`, and on Linux the ROCm Core package a distribution (Debian,
    /// Ubuntu, Fedora, RHEL) installs from its own packages, which the report
    /// names as installed from the distribution. The CLI leaves both alone and
    /// offers its own managed install beside them.
    ///
    /// The ROCm support sentence (the `rocm_support` line of the full report)
    /// is printed on every host, at one of five levels: ROCm/HIP-supported,
    /// Vulkan-only, Vulkan-unconfirmed, no GPU backend, or unknown. The three
    /// middle levels are decided by probing for
    /// a Vulkan driver rather than by the gfx table: a GPU that is recognized
    /// but has no ROCm build at all (`gfx90c`, the Vega iGPU in Renoir,
    /// Lucienne, Cezanne and Barcelo APUs) runs through Lemonade's Vulkan
    /// backend only if a driver is actually installed. Vulkan-unconfirmed means
    /// the probe could not reach an answer, which is not the same as finding
    /// none. Unknown covers both no GPU detected and a target this build's
    /// catalog does not recognize: those are detection gaps, not a verdict on
    /// the hardware, which is why an empty `compatible_therock_family` does not
    /// read as a failed probe.
    ///
    /// A script can test whether this machine is ready to run a model without
    /// reading the text: with --check the command exits with code 3 when it is
    /// not, after printing the report as usual, and --json carries the same
    /// answer in `summary.readiness` (`ready`, `state` and `next_step`). Ready
    /// means a GPU is visible and a ROCm runtime built for it is installed, or a
    /// GPU with no ROCm build has a Vulkan backend. Without --check the exit code
    /// stays 0 whatever was found; an examination that could not run exits 1.
    Examine {
        /// Emit the machine-readable Examination JSON (for diagnosis tooling).
        #[arg(long)]
        json: bool,
        /// Exit with code 3 when this machine is not ready to run a model.
        ///
        /// The report is printed first, in whichever form was asked for. Ready
        /// means the same as `summary.readiness.ready` in --json. Without this
        /// flag the exit code does not depend on what was found.
        #[arg(long)]
        check: bool,
        /// Print the full report instead of the short result.
        ///
        /// Every host detail, the runtime state and the engine inventory. Cannot
        /// be combined with --json, which is always the full report, or with
        /// --framework, which only the machine-readable form takes.
        #[arg(long, conflicts_with = "json")]
        verbose: bool,
        /// Which machine-learning framework to inspect (needs --json).
        ///
        /// The probe imports the framework to read its ROCm build and the GPU
        /// architectures it was compiled for, which costs an interpreter start.
        /// Left alone it tries PyTorch and falls back to llama.cpp; name one to
        /// go straight there, or `skip` to leave frameworks out entirely.
        ///
        /// Only the machine-readable form reports framework state, so naming a
        /// framework without --json is refused.
        // `conflicts_with = "verbose"` is not redundant with `requires = "json"`:
        // clap drops a requirement on an argument that conflicts with one that is
        // present, and `--verbose` conflicts with `--json`, so `--verbose
        // --framework X` would pass `requires` alone.
        // `examine_framework_needs_json` in this file runs that case.
        #[arg(
            long,
            value_enum,
            default_value_t = FrameworkArg::Auto,
            requires = "json",
            conflicts_with = "verbose"
        )]
        framework: FrameworkArg,
    },
    /// Check this machine against a closed catalog of known ROCm/PyTorch/llama.cpp failure modes.
    ///
    /// Matches this machine against a fixed catalog of known misconfigurations and
    /// ranks what it finds. Nothing has to have failed first: with no `--symptom`
    /// it examines the machine as it is. A diagnosis applies no fix and installs
    /// nothing; `rocm fix` is the step that changes the machine. It can only
    /// recognise catalogued failure modes: no match means "not recognised", not
    /// "nothing is wrong" - then it points you at where to report the symptom.
    ///
    /// Each cause is printed with an `id:` and an `apply with:` command. The
    /// leading `#1`, `#2` are ranking positions for reading order only; `rocm fix`
    /// takes the id, not the position. An established cause that leaves the GPU
    /// unreachable is listed first, and the closing line names the first cause.
    ///
    /// It reads the same ROCm install `rocm examine` reports, so a ROCm Core
    /// package a distribution installed from its own packages counts as
    /// installed here too.
    ///
    /// On Linux it also sizes an integrated GPU's share of system memory
    /// (`fix-25-apu-unified-memory`): `amdgpu.gttsize` counts MiB and
    /// `ttm.pages_limit` counts 4 KiB pages, so a page limit below
    /// `gttsize x 256` caps the aperture however large `gttsize` reads, and it
    /// is that smaller ceiling the report names. It also reads the amdkfd
    /// `SVM mapping failed` line out of the recent kernel log; only a bounded
    /// window of that log is read, so its absence is reported as such rather
    /// than as "this machine has never failed", and a log that could not be
    /// read at all (`kernel.dmesg_restrict=1`, the usual default, without
    /// `sudo`) is reported as unread rather than as clean. The driver's other
    /// SVM line, `already allocated by SVM`, is read too but scored lower and
    /// reported as the address collision it is rather than as a refused
    /// reservation. On a machine carrying a discrete AMD GPU as well as an
    /// integrated one the report says so: neither the kernel parameters nor
    /// the log lines are attributed to a device, so the complaint may have
    /// come from the discrete card.
    Diagnose {
        /// Raw error text from the user; sharpens keyword scoring. A few failure
        /// modes show only in such text (a vLLM out-of-memory error, for one).
        ///
        /// A shell reads this text before `rocm` does, so quotes, `$(...)`
        /// and a leading `-` in a pasted error can be changed, run, or taken
        /// as a flag. Use `--symptom-file` to hand over a paste untouched.
        ///
        /// Each match then says whether this text contributed to it
        /// (`symptom_matched` in --json).
        //
        // `symptom_source` groups the two symptom flags for `--engine`, which
        // needs a symptom from either. A plain `requires = "symptom"` also let
        // `--symptom-file` through, but only because clap waives a requirement
        // on an argument that conflicts with one present; the group says what
        // is meant. It does not change how the two flags refuse each other:
        // `--symptom-file`'s own `conflicts_with` still does that.
        #[arg(long, value_name = "TEXT", group = "symptom_source")]
        symptom: Option<String>,
        /// Read the error text from a file instead, or from standard input
        /// when PATH is `-`, so no shell quoting is needed. A file named `-`
        /// is passed as `./-`.
        ///
        /// The text that arrives is matched as `--symptom` would match it,
        /// with one trailing line break removed (shells and editors add one).
        /// A UTF-8 byte-order mark is dropped, and a file with a UTF-16
        /// byte-order mark, as Windows PowerShell's `>` writes, is decoded;
        /// anything else must be UTF-8. An unreadable file, input that is not
        /// text, or input larger than 16 MiB is a usage error (exit code 2).
        /// For example: `rocm diagnose --symptom-file error.txt`. In
        /// PowerShell, save the clipboard first
        /// (`Get-Clipboard -Raw > error.txt`): Windows PowerShell 5.1 pipes
        /// text to a program as ASCII, turning any other character into `?`.
        /// With nothing piped in, paste the text at the terminal and end it
        /// with Ctrl-D at the start of a line (Ctrl-Z then Enter on Windows).
        #[arg(
            long,
            value_name = "PATH",
            conflicts_with = "symptom",
            group = "symptom_source"
        )]
        symptom_file: Option<PathBuf>,
        /// The engine the symptom came from (`--symptom` or `--symptom-file`),
        /// so it can be matched as that engine's error without editing it.
        ///
        /// Some failure modes belong to one engine, and the error it prints
        /// (a PyTorch out-of-memory error, for one) is the same text any other
        /// program could print. Without this, such an entry matches only a
        /// line that names the engine itself. With it, the entries that read
        /// the engine stop looking for its name in the symptom: the
        /// out-of-memory entry takes every non-blank line as that engine's,
        /// and the GPU memory fault entry drops its requirement that the text
        /// name vLLM. The symptom is used exactly
        /// as given (from a file, as read: one trailing line break removed),
        /// and the JSON diagnosis records both under `provenance` (exactly,
        /// once the JSON is decoded: on the wire `--json` is ASCII, with any
        /// non-ASCII character written as a `\uXXXX` escape). The text
        /// report opens with a line naming the engine, and says the flag
        /// changed nothing where no entry on this OS reads that engine (native
        /// Windows has no vLLM entry).
        /// A `--report` never carries either: it names only the cause the
        /// diagnosis established. Only engines the catalog tells apart are
        /// accepted; writing `vllm` in the symptom text still works as before.
        #[arg(long, value_enum, value_name = "ENGINE", requires = "symptom_source")]
        engine: Option<DiagnoseEngineArg>,
        /// Show at most this many matches (default 5).
        #[arg(long, default_value_t = 5)]
        top: usize,
        /// Emit the machine-readable diagnosis JSON.
        #[arg(long)]
        json: bool,
        /// Diagnose a WSL distribution from the Windows host instead of this
        /// machine. Needs nothing installed inside the distribution. Pass the
        /// name only when more than one is installed.
        #[arg(long, value_name = "NAME", num_args = 0..=1, default_missing_value = "")]
        distro: Option<String>,
        /// Examine the PyTorch of this Python environment: an interpreter, or
        /// a folder holding one, as `bin/python` (`Scripts\python.exe` on
        /// Windows) or directly.
        ///
        /// Without it, the active managed runtime's interpreter is examined,
        /// or else the `python` on `PATH`; an activated environment of your
        /// own (`VIRTUAL_ENV`) is never read as a project environment, only
        /// named in a note with the command that checks it. Use it for an app
        /// that brings its own Python, such as a ComfyUI install. The report
        /// then opens with the interpreter it examined, its torch build and the
        /// HIP runtime library that torch loaded, and the framework checks read
        /// that torch: one built for another ROCm release than the system's, or
        /// a CPU-only, DirectML or CUDA torch beside an AMD GPU whose target
        /// ROCm builds for (and no NVIDIA GPU). Nothing in the environment is
        /// changed.
        /// Not combinable with `--distro`, which examines another machine, where
        /// this host's Python environment does not apply, or with `--report`:
        /// a report records which cause was established, not which environment
        /// it was read from.
        #[arg(long, value_name = "PATH", conflicts_with_all = ["distro", "report"])]
        python: Option<PathBuf>,
        /// Also answer whether a model would run on this machine, before
        /// downloading it.
        ///
        /// Takes a curated model name or alias (see `rocm model`), or a GGUF
        /// model: a local `.gguf` path, or `owner/repo:QUANT` on Hugging Face.
        /// A bare `owner/repo`, with no quantization, names the repository
        /// rather than one file and is answered for every quantization it
        /// publishes - one row each, smallest first, with the file's size and
        /// its verdict, a header read per file; the 12 smallest at most,
        /// and only as far as the two-minute budget reaches, with the rest
        /// listed as not estimated and the reason given rather than guessed.
        /// No weights are downloaded. A curated model is answered from its
        /// recipe and this host's GPU. A GGUF outside the catalog is estimated
        /// from its file header (for a remote file: one repository listing, a
        /// `HEAD` request for a file the listing does not size, then a few MB by
        /// range request, all within that same budget; no token is
        /// sent, so a gated or private repository cannot be read): weights plus
        /// KV cache at `--context-size` plus a compute buffer and a runtime
        /// reserve, against the dedicated VRAM of
        /// the GPU with the most of it - or, on an integrated GPU, against the
        /// shared memory pool its engine allocates from, which is a ceiling the
        /// operating system draws on too and is reported as such - labelled
        /// ESTIMATED rather than READY or
        /// BLOCKED. A device-visibility mask on a host whose GPUs differ in
        /// memory is flagged in the report, since which card it selects is not
        /// verified there. Any other model the
        /// catalog does not carry is reported as undetermined rather than
        /// blocked - `rocm serve` still accepts it, this just cannot say in
        /// advance whether it fits.
        ///
        /// For example: `rocm diagnose --model Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M
        /// --context-size 32768 --kv-cache-type q8_0`. `HF_ENDPOINT` points the
        /// header read at a Hugging Face mirror.
        ///
        /// A flag rather than a positional: `diagnose` takes no positional
        /// today, and one added now would be ambiguous against `--symptom`.
        #[arg(long, value_name = "MODEL")]
        model: Option<String>,
        /// Context size, in tokens, to estimate a GGUF model for (1 to
        /// 16777216; default 4096).
        ///
        /// The largest context that fits (never more than the context the model
        /// was trained for) is reported as well, but only when this machine's
        /// GPU memory could be read; without a reading, the memory the model
        /// needs is shown and nothing is compared, so no largest context is
        /// given. The comparison is against the total dedicated VRAM of the GPU
        /// with the most of it that ROCm can see - or, on an integrated GPU,
        /// against the shared memory pool its engine allocates from rather than
        /// the BIOS carve-out beside it - as for a curated model, and in
        /// neither case against
        /// what other processes have left free. Applies to a GGUF outside the
        /// catalog (a curated model's memory minimum is fixed, and says so);
        /// `rocm serve` has no context-size option, but on an integrated GPU
        /// it sizes the window itself, which may differ from this.
        #[arg(
            long,
            value_name = "TOKENS",
            requires = "model",
            value_parser = clap::value_parser!(u64).range(1..=rocm_core::gguf_fit::MAX_CONTEXT_SIZE)
        )]
        context_size: Option<u64>,
        /// KV cache element type to estimate for (default f16).
        ///
        /// A quantized cache is smaller. In llama.cpp a quantized V cache needs
        /// flash attention (q8_0 and q4_0 here quantize both K and V), and the
        /// estimate assumes flash attention is on. Applies to a GGUF outside the
        /// catalog.
        #[arg(long, value_enum, value_name = "TYPE", requires = "model")]
        kv_cache_type: Option<crate::diagnose_model::KvCacheTypeArg>,
        /// Show the report this machine would contribute, and send nothing.
        ///
        /// Nothing leaves the machine: this prints the exact content so it can
        /// be read before any of it is shared. Hardware that is not on AMD's
        /// published compatibility matrix produces no report at all.
        ///
        /// `--model` is not consulted with `--report`: a report carries no model
        /// verdict, so nothing is looked up for it and nothing is fetched. A
        /// note on stderr says that `--model` (and `--context-size` and
        /// `--kv-cache-type`, if given) were ignored.
        ///
        /// Not combinable with `--distro`: a report describes this machine, and
        /// a WSL distribution reached remotely is not fully examined (see
        /// `--distro`'s own help), so it cannot back the disclosure guard's
        /// architecture check. Not combinable with `--python` either: a report
        /// is shared, and one that read a project's own environment would
        /// describe that environment rather than the machine's runtime.
        #[arg(long, conflicts_with = "distro")]
        report: bool,
        /// Also offer a prefilled mail, so the report can be sent.
        ///
        /// Still sends nothing. This opens a mail to ROCmCLI@amd.com with the
        /// same content `--report` printed, already filled in; it leaves your
        /// machine only when you send it yourself. On a machine with no
        /// desktop, or one reached over SSH, the link is printed instead of
        /// opened. The mail goes from your own mail account, so it carries
        /// your address; the report itself names no user, host, or file path.
        ///
        /// Requires `--report`, so the content is always shown before the
        /// mail is offered. Not combinable with `--json`, which is for
        /// scripts, and a script is not a person who can read and send a mail.
        #[arg(long, requires = "report", conflicts_with = "json")]
        send: bool,
    },
    /// Apply a known fix by id (see `rocm diagnose`); run with no id to list fixes.
    ///
    /// Takes the `id:` that `rocm diagnose` reports against a cause - not the
    /// `#1`/`#2` ranking position, which belongs to one report and is not a name.
    /// With no id it lists the whole catalog.
    ///
    /// Every fix carries a marker saying what happens on the machine in front of
    /// you: AUTO means this command carries the change out; NEEDS-ARG means it
    /// will, once told what to act on; PRINT-ONLY means it prints the steps for
    /// you to run yourself (typically because they need sudo or a reboot); and
    /// DIAGNOSE-ONLY means no reliable fix exists, so running it names the
    /// problem and changes nothing (`info-20-gpu-no-rocm-support` is the entry
    /// marked that way today: a GPU ROCm has no runtime build for is a fact
    /// about the hardware, not something to put right).
    /// Use `--dry-run` to see a fix's plan without changing anything.
    ///
    /// A fix whose command fails exits 4 and says why on stderr. A command that
    /// does not finish within its time limit is stopped and also exits 4; the
    /// change may then be partial, so the message names how to check it and the
    /// `rocm fix` command to re-run. On Windows, `fix-2-unset-override`,
    /// `fix-6-path` and `fix-9-igpu-dgpu --device-index N` read the current
    /// value of the variable they change before planning; when that read
    /// fails they stop before changing anything, with exit 4. Under
    /// `--dry-run` they stop the same way and show no plan; the catalog entry
    /// printed first is the fix's generic description, not a preview of the
    /// change on this machine.
    Fix {
        /// Fix id, e.g. fix-4-render-group. Omit to list available fixes.
        fix_id: Option<String>,
        /// Skip the interactive confirmation (use after approving the plan).
        /// Without it, a fix that changes files or settings asks `[y/N]`
        /// (default: no); when stdin or stdout is not a terminal (a script, a
        /// pipe) it prints the plan and refuses with exit 5, changing nothing.
        /// Answering no also exits 5.
        /// Fixes that only print steps never ask.
        #[arg(long)]
        yes: bool,
        /// Show the plan without changing anything. On Windows, a dry run of a
        /// fix that reads the current value of the variable it would change
        /// stops with exit 4 and shows no plan when that read fails; the
        /// catalog entry printed first is the fix's generic description, not a
        /// preview of the change on this machine.
        #[arg(long = "dry-run")]
        dry_run: bool,
        /// For fix-9-igpu-dgpu: the discrete GPU index to pin.
        #[arg(long)]
        device_index: Option<i64>,
        /// Emit the catalog as JSON for tooling. Only valid without a fix id.
        ///
        /// It also names each exit code and says what it means. Exit 2 is
        /// both an unknown fix id (a stderr line starting `Unknown fix-id:`)
        /// and a malformed command line (a stderr line starting `error:`);
        /// read the message to tell them apart.
        #[arg(long)]
        json: bool,
    },
    /// Print the rocm-cli version and the SDK and driver it would use.
    ///
    /// Prints the rocm-cli version, release tag or branch, and commit hash,
    /// plus the ROCm SDK and GPU driver this machine would use.
    ///
    /// A release tag `vX.Y.Z` is shown as `X.Y.Z (tag vX.Y.Z, commit <hash>)`. A
    /// build from `main` is shown as `0.0.0-dev (branch main, commit <hash>)`. A
    /// nightly is shown as `X.(Y+1).0-nightly.<date> (branch main, commit <hash>)`.
    ///
    /// With no managed runtime active, the ROCm SDK line also names a ROCm Core
    /// SDK installed from a Linux distribution's own packages, as `installed
    /// from the distribution`.
    Version,
    /// Generate a shell completion script for the given shell.
    Completions {
        /// Shell to generate completions for.
        #[arg(value_enum)]
        shell: clap_complete::Shell,
    },
    #[command(hide = true)]
    Bootstrap {
        #[command(subcommand)]
        command: Option<bootstrap::BootstrapCommand>,
    },
    /// Manage first-time setup state.
    Setup {
        #[command(subcommand)]
        command: Option<SetupCommand>,
    },
    #[command(name = "__engine-serve-http", hide = true)]
    EngineServeHttp {
        engine: String,
        service_id: String,
        model_ref: String,
        #[arg(long, default_value = DEFAULT_LOCAL_HOST)]
        host: String,
        #[arg(long, default_value_t = rocm_core::DEFAULT_LOCAL_PORT)]
        port: u16,
        #[arg(long, default_value = "gpu_required")]
        device_policy: String,
        #[arg(long)]
        gpu: Option<String>,
        #[arg(long, conflicts_with = "env_id")]
        runtime_id: Option<String>,
        #[arg(long, conflicts_with = "runtime_id")]
        env_id: Option<String>,
        #[arg(long)]
        state_path: PathBuf,
        #[arg(long)]
        log_path: Option<PathBuf>,
        #[arg(long)]
        engine_recipe_json: Option<String>,
    },
    #[command(name = "__engine-stdio", hide = true)]
    EngineStdio { engine: String },
    #[command(name = "mcp-call", hide = true)]
    McpCall {
        name: String,
        #[arg(long)]
        arguments_json: Option<String>,
        #[arg(long, conflicts_with = "arguments_json")]
        arguments_file: Option<PathBuf>,
        #[arg(long)]
        allow_mutation: bool,
    },
    /// [preview] Chat with a configured assistant provider.
    ///
    /// In a terminal with no --prompt, opens the interactive chat (switch providers
    /// there with /provider; --provider, --model, and --tools don't apply, and a
    /// --provider is noted on stderr before the chat opens). With --prompt, or a
    /// prompt piped on standard input, sends that one prompt and prints the reply
    /// without terminal escape sequences. With --provider local and no ready
    /// server that answers the prompt, it exits non-zero with the reason on
    /// stderr, naming any other ready server and the --model that uses it. With
    /// --provider local, --tools always uses the built-in assistant and ignores
    /// --model. With --tools, an assistant-chosen value a Windows shell reads as
    /// syntax (', &, %) is refused, not offered to paste, unless it came from your
    /// own request (`install therock into <folder>`).
    /// Use `rocm config enable-provider` and `rocm config set-provider-key` first to
    /// configure a remote provider. The `local` provider talks to a model that `rocm serve`
    /// runs on this machine: without --model it uses only the built-in assistant model
    /// (Qwen3-4B-Instruct-2507-GGUF on Lemonade), and any other served model needs
    /// --model. On Linux/WSL the interactive chat shares the dashboard's telemetry daemon the way
    /// `rocm dash` does, and, like it, prints why that daemon was failing after it
    /// closes, including when it is ended with Ctrl-C, SIGINT or SIGTERM.
    #[command(after_help = "EXAMPLES:\n  \
rocm chat --prompt \"Explain ROCm in one sentence\"\n  \
rocm chat --provider local --model qwen --prompt \"Hello\"\n  \
echo \"Summarize this\" | rocm chat --provider anthropic")]
    Chat {
        /// Assistant provider to use.
        #[arg(long)]
        provider: Option<Provider>,
        /// Model name to request from the provider, such as qwen.
        #[arg(long)]
        model: Option<String>,
        /// Prompt to send. If omitted, a terminal opens the interactive chat and
        /// piped input is read from standard input.
        #[arg(long)]
        prompt: Option<String>,
        /// Sampling temperature to send with the request (>= 0.0). Higher is more random.
        // `allow_negative_numbers` on the numeric value flags below (`--temperature`,
        // `--top-p`, `--max-tokens`) lets their space form (e.g. `--temperature -1`) reach
        // the value parser for a clear range error, instead of clap rejecting the token as
        // an unexpected argument. clap only treats a `-…` token as a number when the whole
        // remainder parses as one, so a missing value (`--temperature --top-p 0.5`) or a
        // malformed token (`--temperature -0.5abc`) still errors at parse time.
        #[arg(long, allow_negative_numbers = true, value_parser = chat::parse_non_negative_temperature)]
        temperature: Option<f32>,
        /// Nucleus sampling probability to send with the request (0.0-1.0).
        #[arg(long = "top-p", allow_negative_numbers = true, value_parser = chat::parse_unit_interval)]
        top_p: Option<f32>,
        /// Maximum number of tokens to generate in the response.
        #[arg(long = "max-tokens", allow_negative_numbers = true, value_parser = chat::parse_positive_u32)]
        max_tokens: Option<u32>,
        #[arg(
            long,
            help = "Allow an OpenAI-compatible provider to request ROCm tool calls."
        )]
        tools: bool,
        /// Use the offline chat mock when launching the interactive dash chat.
        #[arg(long, hide = true)]
        chat_mock: bool,
    },
    /// Install ROCm, drivers, or related local AI components.
    Install {
        #[command(subcommand)]
        target: InstallTarget,
    },
    /// Check for a newer ROCm package and optionally install it.
    ///
    /// Without --apply or --dry-run, only reports whether an update is available.
    /// The check, which --dry-run runs first, prepares no Python and changes no
    /// installed runtime, but on a ROCm 10 or newer wheel runtime it can
    /// download the managed `uv`.
    /// Pass --dry-run to preview what --apply would do, --apply to install it, and
    /// add --activate to make the new install the default afterward.
    #[command(after_help = "EXAMPLES:\n  \
rocm update\n  \
rocm update --dry-run\n  \
rocm update --apply --activate\n  \
rocm update --apply --dry-run\n  \
rocm update --json")]
    Update {
        /// Install the selected update instead of only checking.
        #[arg(long)]
        apply: bool,
        /// Runtime key to update.
        #[arg(long)]
        runtime: Option<String>,
        /// Use the updated ROCm install as the default after installing it.
        #[arg(long)]
        activate: bool,
        /// Show what would happen without installing a runtime; on a ROCm 10 or newer wheel runtime it can still download `uv`.
        #[arg(long)]
        dry_run: bool,
        /// Accepted for consistency with other mutating commands; applying never prompts.
        #[arg(long)]
        yes: bool,
        /// Print the check result as JSON instead of text.
        #[arg(long, conflicts_with_all = ["apply", "dry_run"])]
        json: bool,
        /// Bound the version-check network calls to this many seconds each.
        #[arg(long, requires = "json", conflicts_with = "apply", value_parser = clap::value_parser!(u64).range(1..))]
        timeout_secs: Option<u64>,
    },
    /// List, choose, add, or remove ROCm runtimes.
    Runtimes {
        #[command(subcommand)]
        command: Option<RuntimesCommand>,
    },
    /// Show what ROCm CLI is storing on disk, and free space it no longer needs.
    Storage {
        #[command(subcommand)]
        command: Option<StorageCommand>,
    },
    /// List, install, or open shells for local model engines.
    Engines {
        #[command(subcommand)]
        command: EnginesCommand,
    },
    /// Show recommended local models and what this machine can run.
    ///
    /// The default list is the curated recommendations, narrowed to the models this
    /// machine's GPU memory can hold and saying so; where that memory could not be read
    /// it is not narrowed, and says that instead. On an integrated GPU the figure is the
    /// pool it shares with the operating system, named as such rather than as VRAM, and
    /// a shared pool that cannot be read counts as unmeasured. The AMD Inference Microservices
    /// (AIM) catalog of pre-built Docker images is not part of it: use --verbose to see
    /// every AIM image with the GPU families it supports, how many GPUs it needs, and
    /// whether it requires a Hugging Face token. Serve one with
    /// `rocm serve <model> --engine aim` (needs a reachable Docker daemon).
    #[command(
        alias = "models",
        after_help = "EXAMPLES:\n  \
rocm model\n  \
rocm model --verbose"
    )]
    Model {
        /// Show detailed recipe diagnostics.
        #[arg(long)]
        verbose: bool,
    },
    /// Start a local OpenAI-compatible model server.
    ///
    /// Picks an engine and ROCm runtime automatically unless overridden. An
    /// Anthropic `/v1/messages` endpoint is published beside the OpenAI
    /// one (see `rocm services list`). By default the
    /// server runs as a managed background service. For a fresh launch in a terminal it
    /// first prints the service id and how to follow its log; while it starts, the status line
    /// follows what the engine is doing (download, load, or the latest log line) until
    /// the server is ready or that wait fails. A ready server then prints a deployment
    /// summary (status, endpoint, model, smoke-test metrics, the backend device the
    /// engine reports, and, where the engine reports it, the ROCm version of that
    /// backend). The device line is read back from the running server, so it
    /// is omitted until the engine can say; `rocm services list` shows it once known.
    /// The summary's `backend ROCm` row is read from the service's record and shown
    /// by `rocm services list` as its `backend ROCm:` line; after a fallback it
    /// names Lemonade's own pinned version, which can differ from the active
    /// runtime's (`rocm runtimes list` shows which runtime is active).
    /// A wait that fails
    /// while the server is still running names `rocm logs` and `rocm services stop`
    /// instead of a finished "not ready" summary. Use --verbose to stream engine
    /// logs in this terminal instead. When streaming, press Ctrl-D to detach and leave the
    /// server running, or Ctrl-C to stop it. If that stop answers that it could not confirm
    /// the server exited, it says so on stderr and exits with an error; if the stop itself
    /// fails, it says why on stderr, signals the server process directly and exits 0,
    /// noting on stderr if that signal fails too. A server that dies on its own instead exits non-zero,
    /// quotes the end of its log and is marked `failed`. Inspect or stop servers later with `rocm services`.
    ///
    /// Under --device gpu_required (the default) this command refuses on a host with no
    /// usable AMD GPU. Reusing an already-running managed server is the one exception: it
    /// launches nothing, so it is allowed through. The exception applies only when the
    /// server would actually be reused: same engine and model, matching recipe settings,
    /// a key already present if --require-api-key is asked for, and a device policy at
    /// least as strong as this one. A live server for a different engine, or for a model
    /// whose name does not overlap, does not soften the refusal, and nothing is prepared
    /// before it. A same-model server this run turns out not to be able to reuse does not
    /// soften it either, but engine preparation has already run by the time that is known.
    /// Model names are matched leniently, so a live server whose name overlaps the one you
    /// asked for (`qwen` for a running `qwen3-8b-instruct`) does let engine preparation run
    /// before the refusal.
    /// With an explicit --gpu the index is still validated after the exception, so a
    /// pinned GPU that is not visible is refused even when a reusable server exists.
    ///
    /// When a vLLM server THIS command launched fails to become ready and its engine log
    /// shows an out-of-memory failure, the deployment summary adds a note naming
    /// --gpu-memory-utilization and --gpu, warning that lowering the reservation will not
    /// help if the model does not fit, and printing a `rocm diagnose --symptom` command
    /// for your own failing line -- or, when that line carries an apostrophe or terminal
    /// control bytes and so cannot be rendered as one intact single-quoted argument, for a
    /// canonical vLLM out-of-memory symptom instead, so the printed command is always
    /// runnable and always reports a cause. That note belongs to the interactive summary only: a
    /// piped or redirected run prints the plain machine-readable form, which carries no
    /// post-launch notes (it still prints the pre-launch planning ones), and --verbose
    /// streams the traceback itself. It is never shown for a healthy or
    /// still-loading server, for a failure whose log shows no out-of-memory signature, or for
    /// a run that reused an already-running server rather than launching one; read that
    /// server's own log with `rocm services logs <service-id>`.
    ///
    /// A failure whose log shows a fatal engine error instead (the engine core giving up,
    /// or a GPU fault; the log lines are listed in docs/vllm.md) gets a different note in
    /// the same place: it quotes that line, says the server cannot recover, and the summary
    /// reads `failed to start` rather than `not ready yet`. The memory note wins when the
    /// log carries both, and the conditions above (the interactive summary, a launch this
    /// command made, a server that failed to become ready) apply to it too.
    #[command(after_help = "EXAMPLES:\n  \
rocm serve qwen\n  \
rocm serve qwen --engine vllm --port 8000\n  \
rocm serve qwen --verbose --device gpu_required")]
    Serve {
        /// Model name, alias, or local model file path.
        model: String,
        /// Engine to use.
        #[arg(long, value_parser = SUPPORTED_ENGINES)]
        engine: Option<String>,
        /// Device policy.
        #[arg(long)]
        device: Option<DevicePolicyArg>,
        /// GPU device to serve on: `auto` (default; first free GPU) or a single
        /// index like `1`. An index the machine does not have is refused, and
        /// the error lists the indices that exist. If the GPUs cannot be listed,
        /// the index is used with a warning that it was not checked. If a
        /// visibility mask cannot be applied (`HIP_VISIBLE_DEVICES` cannot be
        /// read as ordinals, or no GPU list was available to apply it to), an
        /// index at or past the GPU count is still refused, and a lower one is
        /// used with a warning that the mask was not checked.
        #[arg(long, value_name = "INDEX|auto")]
        gpu: Option<String>,
        /// ROCm runtime key to use for this server.
        #[arg(long, conflicts_with = "env_id")]
        runtime_id: Option<String>,
        /// Engine environment id to use for this server.
        #[arg(long, conflicts_with = "runtime_id")]
        env_id: Option<String>,
        /// Host address to bind.
        #[arg(long, default_value = DEFAULT_LOCAL_HOST)]
        host: String,
        /// TCP port to bind. Omit it to choose an available port automatically,
        /// starting at 11435, on the default 127.0.0.1 host. Any other --host
        /// requires an explicit --port: proactive collision detection is claimed
        /// only for local 127.0.0.1 serving. Where several runs share one
        /// network, set ROCM_CLI_SERVE_PORT_RANGE=FIRST-LAST to make the
        /// automatic choice scan that window instead of 11435-11535.
        // `allow_hyphen_values` so a negative value such as `-1` reaches
        // `parse_serve_port` and gets the domain error naming the valid range,
        // instead of clap rejecting it as an unknown flag. Mirrors the same
        // choice made for `--gpu-memory-utilization` below.
        #[arg(long, value_parser = crate::serve_port::parse_serve_port, allow_hyphen_values = true)]
        port: Option<u16>,
        /// Attach to the server in this terminal and stream its logs (Ctrl-D to
        /// detach and leave it running, Ctrl-C to stop). Same as --verbose.
        #[arg(long, conflicts_with = "managed")]
        foreground: bool,
        /// Keep the server managed by ROCm CLI.
        #[arg(long)]
        managed: bool,
        /// Keep waiting until the server answers requests or its engine gives up
        /// (vLLM and AIM after 5 minutes by default, raised with
        /// `ROCM_CLI_VLLM_READY_TIMEOUT_SECS` / `ROCM_CLI_AIM_READY_TIMEOUT_SECS`;
        /// a vLLM engine that logs a fatal error while starting gives up within
        /// seconds of that line, tears down its server and records the
        /// failure instead; this wait checks that the server is still
        /// running on every poll, so it notices on its next poll rather than
        /// up to a further readiness pass. It names that line, except for a
        /// server an earlier `rocm serve` launched, which it names no cause
        /// for),
        /// with no CLI-side stall limit or deadline. Without it, a terminal gives up when
        /// startup progress stalls or after 30 minutes, and piped output (or a redirected stderr) returns
        /// `starting` after 45 seconds. Also waits on a matching server that is already starting. If the server exits
        /// first, a crash fails with a pointer to the logs, while a stop from elsewhere reports it was stopped before
        /// it became ready and names no logs. Cannot be combined with --foreground or --verbose, which stay attached.
        #[arg(long, conflicts_with_all = ["foreground", "verbose"])]
        wait: bool,
        /// Stream every engine log line in this terminal instead of a deployment summary.
        #[arg(long, conflicts_with = "managed")]
        verbose: bool,
        /// Skip the post-startup inference smoke test (time-to-first-token, tokens/sec).
        ///
        /// When the smoke test runs and cannot complete, the summary says so
        /// and does not report the service as ready; ROCm CLI does not stop the server.
        #[arg(long)]
        no_smoke_test: bool,
        /// Allow binding to a non-local address.
        #[arg(long)]
        allow_public_bind: bool,
        /// Require an API key even on a loopback bind.
        ///
        /// Loopback serving is credential-free because only this machine can
        /// reach it. That stops being true when something else republishes the
        /// port - a tailnet publish, a reverse proxy, a container port map - at
        /// which point the bind address no longer describes who can call it.
        /// Pass this to keep the endpoint authenticated anyway. `rocm remote`
        /// sets it on every session it starts.
        #[arg(long)]
        require_api_key: bool,
        /// vLLM tool-call parser to enable OpenAI tool calling for this model
        /// (e.g. `hermes`, `llama3_json`, `mistral`). Overrides any catalog default
        /// and implies `--enable-auto-tool-choice`. Applies to vLLM only.
        #[arg(long, value_name = "NAME")]
        tool_call_parser: Option<String>,
        /// Fraction of each GPU's TOTAL VRAM that vLLM may claim for weights and
        /// KV cache (`0.0 < value <= 1.0`). Omitted by default, so vLLM applies
        /// its own default, except on a GPU that shares system memory (an APU),
        /// where 0.3 is used and the serve output says so (not on a host with more
        /// than one usable GPU, nor when `HIP_VISIBLE_DEVICES` or
        /// `ROCR_VISIBLE_DEVICES` is set; a host whose usable GPUs cannot be read
        /// counts as having one, so the default still applies there). Lower it when
        /// a small model should not reserve most of a large card. Applies to vLLM
        /// only.
        // Taken as a string with `allow_hyphen_values` rather than a clap `f64` so a
        // negative fraction reaches `parse_gpu_memory_utilization` and gets the domain
        // error naming the valid range, instead of clap rejecting `-0.2` as an unknown
        // flag. The cost is that a missing value swallows the next argument
        // (`--gpu-memory-utilization --verbose`), which then fails loudly on parse.
        #[arg(long, value_name = "FRACTION", allow_hyphen_values = true)]
        gpu_memory_utilization: Option<String>,
        /// Default sampling temperature for generation (>= 0.0).
        // `allow_negative_numbers` on the numeric value flags below (`--temperature`,
        // `--top-p`, `--max-tokens`) lets their space form (e.g. `--temperature -1`) reach
        // the value parser for a clear range error, instead of clap rejecting the token as
        // an unexpected argument. clap only treats a `-…` token as a number when the whole
        // remainder parses as one, so a missing value (`--temperature --top-p 0.5`) or a
        // malformed token (`--temperature -0.5abc`) still errors at parse time.
        #[arg(long, allow_negative_numbers = true, value_parser = chat::parse_non_negative_temperature)]
        temperature: Option<f32>,
        /// Default nucleus sampling probability for generation (0.0-1.0).
        #[arg(long = "top-p", allow_negative_numbers = true, value_parser = chat::parse_unit_interval)]
        top_p: Option<f32>,
        /// Default maximum number of tokens to generate per response.
        #[arg(long = "max-tokens", allow_negative_numbers = true, value_parser = chat::parse_positive_u32)]
        max_tokens: Option<u32>,
        /// API key that clients must present to a public (non-loopback) endpoint.
        /// When binding a public interface and this is omitted, a strong key is
        /// generated automatically. Prefer the `ROCM_SERVE_API_KEY` environment
        /// variable over this flag so the secret does not appear in shell history
        /// or the process table. Ignored for a loopback bind unless
        /// `--require-api-key` is also passed, which makes a loopback endpoint
        /// authenticated too.
        #[arg(long)]
        api_key: Option<String>,
        /// Extra environment variable for the engine's container (repeatable).
        /// Engine-specific; currently only `--engine aim` reads these (e.g.
        /// `AIM_PROFILE_ID=...`) and other engines ignore it. `KEY=VALUE` is
        /// recorded with the service, so for a secret such as `HF_TOKEN` pass a
        /// bare `KEY` instead: it is forwarded from your environment and never
        /// stored. A gated AIM image (one that needs a Hugging Face token) is
        /// refused up front unless `HF_TOKEN` is passed this way.
        #[arg(long = "engine-env", value_name = "KEY[=VALUE]")]
        engine_env: Vec<String>,
    },
    /// [preview] Install, start, stop, or inspect ComfyUI.
    #[command(alias = "comfy")]
    Comfyui {
        #[command(subcommand)]
        command: Option<ComfyuiCommand>,
    },
    /// Show or control local model servers.
    Services {
        #[command(subcommand)]
        command: Option<ServicesCommand>,
    },
    /// [preview] Work with GPU machines on your tailnet.
    Remote {
        #[command(subcommand)]
        command: remote::RemoteCommand,
    },
    /// [preview] Manage optional background checks and review requests.
    Automations {
        #[command(subcommand)]
        command: Option<AutomationsCommand>,
    },
    /// Show or change saved ROCm CLI settings.
    Config {
        #[command(subcommand)]
        command: ConfigCommand,
    },
    /// Browse and search recent ROCm CLI logs.
    #[command(after_help = "EXAMPLES:\n  \
rocm logs\n  \
rocm logs --service <service-id>\n  \
rocm logs --service <service-id> --follow\n  \
rocm logs --search error timeout")]
    Logs {
        /// Show logs for a managed service id.
        #[arg(long)]
        service: Option<String>,
        /// Keep printing new output for --service until the server stops (Ctrl-C ends the
        /// follow and leaves the server running). Use it to watch a model download.
        #[arg(long, short = 'f', requires = "service")]
        follow: bool,
        /// Search recent logs for one or more words.
        #[arg(long, num_args = 1.., value_name = "QUERY")]
        search: Vec<String>,
        /// Optional free-text search query.
        #[arg(value_name = "QUERY")]
        query: Vec<String>,
    },
    /// Run the background supervisor that runs enabled automation watchers.
    ///
    /// The daemon runs enabled automation watchers, and only while at least one
    /// is enabled (all are off by default). Every 5s it checks which enabled
    /// watchers are due. While running it:
    ///   - runs the TheRock update check every 6h when the `therock-update`
    ///     watcher is in `contained` mode, as an ordinary `rocm update` child
    ///     process (no sandbox)
    ///   - health-checks managed local model servers when the `server-recover`
    ///     watcher is enabled and, in `contained` mode, restarts one that
    ///     needs recovery; in `observe` mode it only records that, and in
    ///     `propose` mode it queues a restart request for your review
    ///   - reads the GPU roughly every 60s when the `gpu-metrics` or
    ///     `gpu-thermal-protect` watcher is enabled: `gpu-metrics` records the
    ///     readings, and `gpu-thermal-protect` watches GPU temperature and
    ///     memory pressure and, outside `observe` mode, queues a request to
    ///     stop a served model for your review
    ///   - opens no webhook listener: that exists only when `rocmd run` is
    ///     started directly with `--local-webhook-port`, which `rocm daemon`
    ///     does not pass. The `driver-upgrade` and `cache-warm` watchers react
    ///     only to webhook events, so they do not run under `rocm daemon`
    ///
    /// The dashboard does not need it: `rocm dash` has its own embedded daemon.
    ///
    /// It is started on demand by `rocm automations enable`, and by
    /// `rocm serve --managed` when an automation watcher is enabled, so you
    /// rarely need to launch it yourself. It exits on its own once no watcher
    /// is enabled: `rocm automations disable <watcher>` for each enabled one
    /// stops it. Run it directly only when you want to observe its behavior in
    /// the foreground, e.g. for debugging.
    #[command(verbatim_doc_comment)]
    Daemon {
        /// Print a one-shot snapshot of automation/watcher status, then exit without starting the supervisor loop.
        #[arg(long)]
        status: bool,
    },
    /// Launch the unified telemetry dashboard (TUI) with an embedded daemon.
    ///
    /// On Linux/WSL, discovers loaded models from local Lemonade at 127.0.0.1:13305
    /// by default. Configure dashboard.daemon.enable_lemonade, lemonade_host, and
    /// lemonade_port in config.json. External models have no Services stop/restart
    /// controls; discovery is read-only and quitting leaves external servers running.
    ///
    /// On Linux/WSL, open dashboards share one telemetry daemon; when the dashboard
    /// running it closes, one still open takes it over. If the daemon was
    /// failing when the dashboard closed, the reason is printed after it closes,
    /// whether it was quit or ended with Ctrl-C, SIGINT or SIGTERM, unless
    /// another dashboard's daemon is serving by then. A crash of the dashboard's
    /// own supervision of its telemetry daemon is reported even then when the
    /// dashboard is quit; on Ctrl-C or a signal it is only written to the log
    /// files under the data directory's logs folder, as it happens.
    Dash {
        /// Replay a recorded session NDJSON instead of connecting to a live daemon.
        #[arg(long, value_name = "FILE")]
        replay: Option<PathBuf>,
        /// Show a deterministic synthetic demo session (no GPU or daemon needed).
        #[arg(long, conflicts_with = "replay")]
        demo: bool,
        /// Use the offline mock chat backend (no live LLM).
        #[arg(long, hide = true)]
        chat_mock: bool,
    },
    /// Smoke-test a local endpoint (not an official ROCm benchmark).
    ///
    /// Saturates a local OpenAI-compatible endpoint and reports rough
    /// client-side throughput. This is a local smoke-test, NOT an official
    /// ROCm/AMD benchmark.
    Bench {
        #[command(subcommand)]
        command: BenchCommand,
    },
    /// Remove ROCm CLI-managed files from this computer.
    ///
    /// Removes the config, data, and cache directories and the installed
    /// binaries, including the running rocm.exe on Windows, and the fish
    /// completion script the Linux installer wrote for them (a rocm.fish it
    /// did not write is left in place, and one it cannot remove is only a
    /// warning). It also undoes the PATH change the installer made (its marked
    /// shell-profile block, or the user PATH entry it recorded adding on
    /// Windows), unless other programs share the install folder.
    ///
    /// The review shows how much space each entry holds, except on a run without
    /// `--dry-run` that passes `--yes` or has no terminal (which is refused
    /// without `--yes`): nobody is deciding on the sizes there, so it is not
    /// measured. It says that removal is permanent on every real run that
    /// removes something.
    #[command(after_help = crate::uninstall::UNINSTALL_AFTER_HELP)]
    Uninstall {
        /// Do not ask for interactive confirmation. Without it, the command
        /// asks `[y/N]` (default: no) in an interactive terminal; outside one,
        /// when there is something to remove, it prints the plan and refuses
        /// with exit 1, removing nothing, and ends with a `Try:` line that is
        /// the same command with --yes added. Run it in the same environment:
        /// it repeats the flags, not variables such as HOME set before the
        /// command. Answering no removes nothing and exits with code 5, the
        /// status `rocm fix` also uses when a confirmation is declined.
        #[arg(long)]
        yes: bool,
        /// Show what would be removed without deleting anything.
        #[arg(long)]
        dry_run: bool,
        /// Keep installed rocm-cli binaries, the installer's PATH change, and the
        /// fish completions it wrote.
        #[arg(long)]
        keep_binaries: bool,
        /// Keep saved settings.
        #[arg(long)]
        keep_config: bool,
        /// Keep app data such as logs, services, engines, and the uv package cache
        /// (often the largest directory rocm-cli manages).
        #[arg(long)]
        keep_data: bool,
        /// Keep caches under the cache directory. Does not cover the uv package cache,
        /// which lives under the data directory; use --keep-data for that.
        #[arg(long)]
        keep_cache: bool,
        /// Allow removing development binaries inside the current build tree.
        #[arg(long)]
        force_dev_binaries: bool,
        /// Not an option; accepted only to say so. Without it clap answers a
        /// mistyped `--force` (a likely guess for skipping the confirmation)
        /// with `--force-dev-binaries`, which removes development binaries.
        #[arg(long, hide = true, num_args = 0..=1, default_missing_value = "")]
        force: Option<String>,
    },
}

mod subcommands;

pub(crate) use subcommands::{
    AutomationsCommand, BenchCommand, ComfyuiCommand, ConfigCommand, EnginesCommand, InstallTarget,
    RuntimesCommand, ServicesCommand, SetupCommand, StorageCommand,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uninstall_plan::UninstallOptions;
    use crate::{cli_command, device_policy_name, engine_inventory, uninstall::reject_force};
    use clap::{CommandFactory, Parser};
    use rocm_engine_protocol::DevicePolicy;

    #[test]
    fn cli_command_definition_is_valid() {
        Cli::command().debug_assert();
    }

    /// The `--gpu-memory-utilization` help says what `rocm serve` applies on a GPU
    /// that shares system memory. A doc comment cannot be built from a constant,
    /// so the figure in it is tied to the one the serve transform uses here.
    #[test]
    fn the_memory_flag_help_names_the_fraction_rocm_serve_applies() {
        let command = Cli::command();
        let serve = command
            .find_subcommand("serve")
            .expect("`rocm serve` is a subcommand");
        let help = serve
            .get_arguments()
            .find(|arg| arg.get_id() == "gpu_memory_utilization")
            .and_then(|arg| arg.get_long_help().or_else(|| arg.get_help()))
            .expect("the flag has help")
            .to_string();
        let applied = format!(
            "where {} is used",
            rocm_core::VLLM_SHARED_MEMORY_GPU_MEMORY_UTILIZATION
        );
        assert!(help.contains(&applied), "{help}");
    }

    /// The serve wizard in the dashboard lists "automatic" followed by the
    /// engines `rocm serve --engine` accepts. The dashboard cannot depend on
    /// `rocm-core`, so it spells the list itself; this pins it to
    /// `SUPPORTED_ENGINES`, and the literals are asserted too so changing both
    /// sides together is caught.
    #[test]
    fn dash_engine_list_is_automatic_then_the_clis_supported_engines() {
        use rocm_dash_tui::ui::serve_wizard::{ENGINE_AUTO, ENGINES};
        assert_eq!(ENGINES[ENGINE_AUTO], "automatic");
        assert_eq!(&ENGINES[ENGINE_AUTO + 1..], SUPPORTED_ENGINES.as_slice());
        assert_eq!(ENGINES, ["automatic", "lemonade", "vllm", "aim"]);
        assert_eq!(SUPPORTED_ENGINES, ["lemonade", "vllm", "aim"]);
    }

    /// `cli_version_string` is `ROCM_CLI_VERSION`, the one string
    /// `format_cli_version` in `build-support/version.rs` embeds, clap's `-V`/`--version` is
    /// that same string, and `cli_version_number` leads it. This does not run
    /// the binary: `@id:examine-version` compares the printed `rocm version`
    /// and `-V`/`--version` lines. Tag, `main`, and unknown shapes are the
    /// `format_cli_version_*` tests in `build-support/version.rs`; this checks only the shape
    /// of the ref this checkout resolved, which is never a release tag in CI.
    #[test]
    fn version_surfaces_share_one_build_script_string() {
        let full = crate::cli_version_string();
        let number = crate::cli_version_number();
        let reference = env!("ROCM_CLI_VERSION_REF");
        let hash = env!("ROCM_CLI_GIT_HASH");
        assert_eq!(full, env!("ROCM_CLI_VERSION"));
        assert_eq!(
            cli_command().get_version(),
            Some(full.as_str()),
            "-V/--version must print the same string as `rocm version`"
        );
        let kind = if reference == "unknown" {
            "ref"
        } else if reference.strip_prefix('v') == Some(number.as_str()) {
            "tag"
        } else {
            "branch"
        };
        assert_eq!(
            full,
            format!("{number} ({kind} {reference}, commit {hash})")
        );
        // A resolved ref whose text is not `v` plus the leading version is not
        // a release tag. `main`, a feature branch, and a name such as `vllm`
        // all land here, and none of them may report the workspace package
        // version.
        if reference != "unknown" && reference.strip_prefix('v') != Some(number.as_str()) {
            // A build made with `ROCM_CLI_NIGHTLY_DATE` leads with the nightly
            // version instead; the build script exports it for this check.
            let expected = option_env!("ROCM_CLI_VERSION_NIGHTLY").unwrap_or("0.0.0-dev");
            assert_eq!(number, expected, "{full}");
            assert_ne!(number, env!("CARGO_PKG_VERSION"));
        }
        if reference == "unknown" {
            assert_eq!(number, env!("CARGO_PKG_VERSION"));
        }
    }

    /// EAI-7362: the top-level `rocm --help` command list must be alphabetical,
    /// including clap's implicit `help` entry (it must sort into place, not be
    /// pinned last).
    ///
    /// Renders the real help text (not just the command model) so the assertion
    /// covers what clap actually prints.
    #[test]
    fn top_level_help_lists_commands_alphabetically() {
        let help = cli_command().render_long_help().to_string();

        let commands_section = help
            .split_once("Commands:")
            .expect("help output has a Commands section")
            .1;

        // Each command entry starts at a fixed two-space indent; wrapped
        // description lines are indented further, so a non-space third column
        // uniquely identifies a command row. Stop at the blank line that ends
        // the section.
        let names: Vec<String> = commands_section
            .lines()
            .skip_while(|line| line.trim().is_empty())
            .take_while(|line| !line.trim().is_empty())
            .filter(|line| line.starts_with("  ") && !line.starts_with("   "))
            .filter_map(|line| line.split_whitespace().next())
            .map(str::to_owned)
            .collect();

        assert!(
            names.iter().any(|name| name == "help"),
            "expected the implicit `help` entry to appear in the list, got {names:?}"
        );
        assert!(
            names.len() > 1,
            "expected several visible subcommands, got {names:?}"
        );

        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(
            names, sorted,
            "top-level `rocm --help` commands are not alphabetized"
        );
    }

    #[test]
    fn every_framework_choice_reaches_the_library() {
        // The defect this flag fixes was not a missing enum -- the library had
        // all four variants -- but that no caller could select one. Pin the
        // mapping so a renamed variant cannot silently fall back to the default.
        use rocm_core::FrameworkProbe;
        assert_eq!(
            FrameworkProbe::from(FrameworkArg::Auto),
            FrameworkProbe::Auto
        );
        assert_eq!(
            FrameworkProbe::from(FrameworkArg::Pytorch),
            FrameworkProbe::PyTorch
        );
        assert_eq!(
            FrameworkProbe::from(FrameworkArg::LlamaCpp),
            FrameworkProbe::LlamaCpp
        );
        assert_eq!(
            FrameworkProbe::from(FrameworkArg::Skip),
            FrameworkProbe::Skip
        );
    }

    #[test]
    fn dash_help_scopes_lemonade_discovery_to_linux_and_wsl() {
        // The embedded daemon that does the discovery is Unix-only, so the help
        // must not promise it on every platform. README.md says the same.
        let help = Cli::command()
            .find_subcommand_mut("dash")
            .expect("dash subcommand")
            .render_long_help()
            .to_string();
        let flat = help.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            flat.contains("On Linux/WSL, discovers loaded models from local Lemonade"),
            "{help}"
        );
        // This pins the wording only. Scenario
        // `@id:dash-lemonade-external-protocol-discovery` proves the claim: the
        // external server receives no request beyond reads after the dashboard
        // quits.
        assert!(
            flat.contains("quitting leaves external servers running"),
            "{help}"
        );
    }

    // Secondary pin of the help wording. Scenario
    // `@id:automations-daemon-help-scopes-each-watcher` (automations-14) is the
    // end-to-end check that runs `rocm daemon --help` through the compiled
    // binary; this test keeps the wording from drifting at unit level. The
    // behavior is proven in `rocmd`:
    // `event_collector_emits_schedule_tick_for_due_update` (only the
    // `therock-update` watcher is tick-driven),
    // `therock_update_contained_mode_runs_read_only_check_without_queueing` (the
    // check runs in `contained` mode), and `daemon_run_argv()` in
    // `engine_runtime_select.rs` (what `rocm daemon` runs is `rocmd run
    // --automations-enabled`, with no `--local-webhook-port`, so no webhook
    // listener),
    // `contained_recovery_survives_a_failed_restart_and_backs_off` (`contained`
    // restarts) and `server_recover_propose_mode_queues_restart_proposal`
    // (`propose` queues a request), and
    // `gpu_thermal_protect_contained_still_queues_reviewed_stop`
    // (`gpu-thermal-protect` asks before stopping a served model). No test
    // covers `server-recover`'s `observe` branch; that clause is read from
    // `handle_server_recover_event_with_record`.
    #[test]
    fn daemon_help_scopes_each_watcher_to_what_the_daemon_runs() {
        let help = Cli::command()
            .find_subcommand_mut("daemon")
            .expect("daemon subcommand")
            .render_long_help()
            .to_string();
        let flat = help.split_whitespace().collect::<Vec<_>>().join(" ");
        for claim in [
            "every 6h when the `therock-update` watcher is in `contained` mode",
            "as an ordinary `rocm update` child process (no sandbox)",
            "in `contained` mode, restarts one that needs recovery",
            "in `observe` mode it only records that",
            "queues a restart request for your review",
            "`gpu-metrics` records the readings",
            "queues a request to stop a served model for your review",
            "The `driver-upgrade` and `cache-warm` watchers react only to webhook events, so they do not run under `rocm daemon`",
        ] {
            assert!(flat.contains(claim), "missing {claim:?} in:\n{help}");
        }
        assert!(
            !flat.contains("auto-recovers"),
            "server-recover restarts only in contained mode:\n{help}"
        );
    }

    /// `--verbose` selects the full report and `--json` is always the full
    /// report, so asking for both is refused rather than one flag being
    /// ignored; each alone, and neither, parse.
    #[test]
    fn examine_verbose_and_json_are_alternatives() {
        let parse = |args: &[&str]| {
            let mut argv = vec!["rocm", "examine"];
            argv.extend_from_slice(args);
            Cli::try_parse_from(argv)
        };

        for (args, expected_verbose, expected_json) in [
            (&[][..], false, false),
            (&["--verbose"][..], true, false),
            (&["--json"][..], false, true),
        ] {
            let cli = parse(args).expect("a single choice parses");
            let Some(Command::Examine { verbose, json, .. }) = cli.command else {
                panic!("expected the examine command for {args:?}");
            };
            assert_eq!(
                (verbose, json),
                (expected_verbose, expected_json),
                "{args:?}"
            );
        }

        let error = parse(&["--verbose", "--json"]).expect_err("both is refused");
        let message = error.to_string();
        assert!(
            message.contains("--verbose") && message.contains("--json"),
            "the refusal names both flags: {message}"
        );
    }

    /// Only the machine-readable report probes a framework, so naming one
    /// without `--json` is refused rather than ignored. Leaving the flag off
    /// still parses on every report, which is the part clap could get wrong:
    /// `--framework` has a default, and a default must not count as the user
    /// naming a framework.
    #[test]
    fn examine_framework_needs_json() {
        let parse = |args: &[&str]| {
            let mut argv = vec!["rocm", "examine"];
            argv.extend_from_slice(args);
            Cli::try_parse_from(argv)
        };
        let framework_of = |args: &[&str]| {
            let Some(Command::Examine { framework, .. }) = parse(args).expect("parses").command
            else {
                panic!("expected the examine command for {args:?}");
            };
            framework
        };

        for args in [&[][..], &["--verbose"][..], &["--json"][..]] {
            assert_eq!(framework_of(args), FrameworkArg::Auto, "{args:?}");
        }
        assert_eq!(
            framework_of(&["--json", "--framework", "skip"]),
            FrameworkArg::Skip
        );
        assert_eq!(
            framework_of(&["--framework", "pytorch", "--json"]),
            FrameworkArg::Pytorch
        );

        // `--framework auto` names the default value, and still counts as naming a
        // framework: the refusal is keyed on the flag being given, not on its value.
        for args in [
            &["--framework", "skip"][..],
            &["--framework=llama-cpp"][..],
            &["--framework", "auto"][..],
            &["--check", "--framework", "skip"][..],
        ] {
            let error = parse(args).expect_err("a framework without --json is refused");
            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::MissingRequiredArgument,
                "{args:?}"
            );
            assert_eq!(error.exit_code(), 2, "{args:?}");
            assert!(
                error.to_string().contains("--json"),
                "the refusal names the flag to add for {args:?}: {error}"
            );
        }

        // With `--verbose` the missing `--json` is not what clap reports, because
        // `--verbose` conflicts with it, so the refusal is the conflict.
        for args in [
            &["--framework", "pytorch", "--verbose"][..],
            &["--verbose", "--framework", "skip"][..],
        ] {
            let error = parse(args).expect_err("a framework with --verbose is refused");
            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::ArgumentConflict,
                "{args:?}"
            );
            assert_eq!(error.exit_code(), 2, "{args:?}");
            let message = error.to_string();
            assert!(
                message.contains("--framework") && message.contains("--verbose"),
                "the refusal names both flags for {args:?}: {message}"
            );
        }
    }

    // Pins the help wording only. The refusal it describes is proven by
    // `examine_framework_needs_json` and by scenario `examine-120`.
    #[test]
    fn examine_help_says_framework_needs_json() {
        let help = Cli::command()
            .find_subcommand_mut("examine")
            .expect("examine subcommand")
            .render_long_help()
            .to_string();
        let flat = help.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            flat.contains("(needs --json)") && !flat.contains("affects --json only"),
            "{help}"
        );
    }

    /// `--check` changes only the exit code, so it goes with every report form
    /// and is off unless asked for.
    #[test]
    fn examine_check_combines_with_every_report_form() {
        for (args, expected_check) in [
            (&[][..], false),
            (&["--check"][..], true),
            (&["--check", "--json"][..], true),
            (&["--check", "--verbose"][..], true),
        ] {
            let mut argv = vec!["rocm", "examine"];
            argv.extend_from_slice(args);
            let cli = Cli::try_parse_from(argv).expect("--check parses with any report form");
            let Some(Command::Examine { check, .. }) = cli.command else {
                panic!("expected the examine command for {args:?}");
            };
            assert_eq!(check, expected_check, "{args:?}");
        }
    }

    #[test]
    fn the_framework_choice_is_offered_on_the_command_line() {
        // Guards the actual regression: the variants existed in the library and
        // were unreachable from here. A user must be able to see and pass them.
        let help = Cli::command()
            .find_subcommand_mut("examine")
            .expect("examine subcommand")
            .render_long_help()
            .to_string();
        for choice in ["auto", "pytorch", "llama-cpp", "skip"] {
            assert!(
                help.contains(choice),
                "`{choice}` must be offered by `rocm examine --help`:\n{help}"
            );
        }
    }

    #[test]
    fn install_sdk_help_describes_the_gate_as_replacing_the_active_default() {
        // `rocm install sdk --help` is the most-read description of the `--yes`
        // gate, and it is the one surface a "reword every site" pass can miss —
        // this branch's own history has it being missed once and corrected in a
        // follow-up. So the assertions read the `yes` argument's own help text
        // rather than the whole rendered page: the sibling
        // `--approve-replacing-active-default` doc independently satisfies a
        // page-wide "active default" match, which would keep a reverted `--yes`
        // doc green.
        //
        // The effect is a displacement, not a deletion: in the default managed
        // install root `runtime_key` embeds the resolved version, so an upgrade
        // or downgrade lands in its own install root and the previous install
        // stays on disk — only the active default moves. Claiming an overwrite
        // here would promise a deletion that does not happen and contradict the
        // prompt and the README.
        let mut command = Cli::command();
        let sdk = command
            .find_subcommand_mut("install")
            .expect("install subcommand")
            .find_subcommand_mut("sdk")
            .expect("install sdk subcommand");
        let yes = sdk
            .get_arguments()
            .find(|arg| arg.get_id() == "yes")
            .expect("`install sdk` must offer --yes");
        let yes_help = yes
            .get_long_help()
            .or_else(|| yes.get_help())
            .expect("--yes must be documented")
            .to_string();

        assert!(
            yes_help.contains("active default"),
            "`--yes` must document itself as approving a replacement of the \
             active default:\n{yes_help}"
        );
        assert!(
            !yes_help.to_lowercase().contains("overwrit"),
            "`--yes` must not claim an overwrite; an upgrade or downgrade leaves \
             the previous install on disk:\n{yes_help}"
        );
    }

    #[test]
    fn install_sdk_help_separates_the_two_consents_yes_carries() {
        // `--yes` approves two unrelated things: replacing the active default
        // runtime, and running `sudo` for required system packages. The whole
        // point of the narrow flag is that a caller with no terminal can grant
        // the first without the second, so the help has to say so — a reader who
        // believes it is a synonym for `--yes` will reach for `--yes` from a
        // script and get a sudo prompt nothing can answer.
        let help = Cli::command()
            .find_subcommand_mut("install")
            .expect("install subcommand")
            .find_subcommand_mut("sdk")
            .expect("install sdk subcommand")
            .render_long_help()
            .to_string();
        assert!(
            help.contains("--approve-replacing-active-default"),
            "`rocm install sdk --help` must document the narrow consent flag:\n{help}"
        );
        // Whitespace collapsed: help wraps to the terminal, and the sentence can
        // straddle the break.
        let flowed = help.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            flowed.contains("does not approve system-package installs"),
            "`rocm install sdk --help` must say the narrow flag excludes \
             system-package installs:\n{help}"
        );
    }

    #[test]
    fn yes_help_says_what_happens_without_it_outside_a_terminal() {
        // Wording pin: the sentences are only worth having while they are true,
        // and the behavior itself is proven elsewhere —
        //   uninstall              uninstall-04; uninstall-16 runs its `Try:` line;
        //                          `uninstall_refusal_advice_parses_and_clears_the_refusal`
        //                          (the line is the argv with --yes, no environment)
        //   runtimes uninstall     runtime-lifecycle-04
        //   storage remove-*       storage-01, `removal_requires_yes_when_there_is_no_terminal_to_prompt`
        //   services stop, restart service-stop-12 to -16 (the question, the default answer and
        //                          the refusal without a terminal, each with the record checked);
        //                          `without_a_terminal_a_stop_or_restart_is_refused_with_the_command_that_clears_it`,
        //                          `a_no_at_the_prompt_runs_nothing_and_leaves_the_record_as_it_was`
        //   fix                    diagnose-08 (no terminal), diagnose-142 (stdin a terminal, output piped),
        //                          `non_interactive_shell_refuses_instead_of_proceeding`
        //   install driver         driver-install-02
        //   engines install        `system_package_install_action` unit tests
        //   runtimes activate and rollback   runtime-lifecycle-11 and -14
        //                          (--restart-services without --yes), -17 (--yes without it)
        // Each entry is read from the `--yes` argument's own help, not the whole
        // page, so a sibling flag cannot satisfy it.
        // The trailing comma keeps `exit 1` from matching `exit 10`. Everything
        // refuses with 1 except `fix`, whose exit 5 covers that refusal as well.
        // A typed no ends with exit 5 for `fix` and for the commands whose help
        // says so (uninstall-13 to -15, runtime-lifecycle-37, storage-05 and storage-07 prove it).
        const REFUSES: &[&str] = &[
            "(default: no)",
            "refuses with exit 1,",
            "Answering no removes nothing and exits with code 5,",
        ];
        // `rocm services stop` and `restart` ask the same question, but a no
        // there prints `nothing was stopped` (or `restarted`) and exits 0
        // (`run_approved_service_action_with` in `services_cmd.rs`), so their help
        // makes no exit-5 claim until they end a no like the commands above.
        const REFUSES_ONLY: &[&str] = &["(default: no)", "refuses with exit 1,"];
        const NEVER_ASKS: &[&str] = &["never asks for confirmation"];
        const NEVER_PROMPTS: &[&str] = &["never prompts"];
        let cases: &[(&[&str], &[&str])] = &[
            (
                &["uninstall"],
                &[
                    "(default: no)",
                    "refuses with exit 1,",
                    "Answering no removes nothing and exits with code 5,",
                    "ends with a `Try:` line",
                    "Run it in the same environment",
                ],
            ),
            (&["runtimes", "uninstall"], REFUSES),
            (&["storage", "remove-old-installs"], REFUSES),
            (&["storage", "remove-downloads"], REFUSES),
            (&["services", "stop"], REFUSES_ONLY),
            (&["services", "restart"], REFUSES_ONLY),
            (
                &["fix"],
                &["(default: no)", "refuses with exit 5,", "also exits 5"],
            ),
            (&["install", "driver"], NEVER_ASKS),
            (
                &["engines", "install"],
                &[
                    "never asks for confirmation",
                    // The least obvious sentence: no `--yes` still installs.
                    "installs a missing package anyway",
                    // Only OpenMPI's failure is an error; libatomic/libnuma warn.
                    "only warns",
                ],
            ),
            (&["runtimes", "activate"], NEVER_PROMPTS),
            (&["runtimes", "rollback"], NEVER_PROMPTS),
        ];
        for (path, expected) in cases {
            let mut command = Cli::command();
            let mut subcommand = &mut command;
            for name in *path {
                subcommand = subcommand.find_subcommand_mut(name).unwrap_or_else(|| {
                    panic!("no `{name}` subcommand on `rocm {}`", path.join(" "))
                });
            }
            let yes = subcommand
                .get_arguments()
                .find(|arg| arg.get_id() == "yes")
                .unwrap_or_else(|| panic!("`rocm {}` must offer --yes", path.join(" ")));
            let yes_help = yes
                .get_long_help()
                .or_else(|| yes.get_help())
                .unwrap_or_else(|| panic!("`rocm {} --yes` must be documented", path.join(" ")))
                .to_string();
            for phrase in *expected {
                assert!(
                    yes_help.contains(phrase),
                    "`rocm {} --yes` help must contain `{phrase}`:\n{yes_help}",
                    path.join(" ")
                );
            }
        }
    }

    #[test]
    fn out_of_scope_commands_are_marked_preview_in_help() {
        let help = Cli::command().render_long_help().to_string();
        for command in ["chat", "comfyui", "automations"] {
            let line = help
                .lines()
                .find(|line| line.trim_start().starts_with(command))
                .unwrap_or_else(|| panic!("`{command}` missing from help:\n{help}"));
            assert!(
                line.contains("[preview]"),
                "`{command}` is outside the Tech Preview scope and must say so:\n{line}"
            );
        }
    }

    #[test]
    fn runtimes_help_uses_the_runtime_noun_throughout() {
        // `comfyui install`'s selection errors steer the user to `rocm runtimes`
        // and say "ROCm runtime". The help for the command they land on must use
        // the same noun — including its own about line, which `rocm runtimes
        // --help` prints above the subcommand list and which the rename missed
        // while every subcommand below it already said "runtime". The approval
        // modal raised by a mutating `rocm runtimes …` from chat says the same
        // noun too, but clap doesn't render that title — see
        // `tool_policy::tests::runtimes_activate_approval_modal_uses_the_runtime_noun`.
        let help = Cli::command()
            .find_subcommand_mut("runtimes")
            .expect("runtimes subcommand")
            .render_long_help()
            .to_string();
        // Whitespace collapsed: help wraps to the terminal, and a phrase can
        // straddle the break.
        let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            help.contains("ROCm runtimes"),
            "`rocm runtimes --help` should describe itself with the `runtime` noun:\n{help}"
        );
        assert!(
            !help.contains("ROCm install"),
            "`rocm runtimes --help` must not reintroduce the `ROCm install` noun:\n{help}"
        );
    }

    #[test]
    fn the_preview_marker_is_explained_and_not_contradicted() {
        let help = Cli::command().render_long_help().to_string();
        // A marker nobody can interpret is no better than no marker.
        assert!(
            help.contains("Commands marked [preview]"),
            "the marker must be explained in the help footer:\n{help}"
        );
        // A command cannot be promoted as a headline example while being marked
        // unfinished — that is the contradiction this pairing exists to prevent.
        let examples = help
            .split_once("EXAMPLES:")
            .map(|(_, rest)| rest)
            .unwrap_or_default();
        for command in ["chat", "comfyui", "automations"] {
            assert!(
                !examples.contains(&format!("rocm {command}")),
                "`{command}` is marked preview, so it must not headline the examples:\n{examples}"
            );
        }
    }

    fn repo_root() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .expect("apps/rocm sits two levels below the repo root")
            .to_path_buf()
    }

    /// The command word and the description of each `rocm ...` row of the
    /// README's Quick reference table. The bare launcher row (`rocm`) names no
    /// command and is skipped.
    fn quick_reference_rows(readme: &str) -> Vec<(String, String)> {
        let (_, after) = readme
            .split_once("\n## Quick reference\n")
            .expect("README.md has a `## Quick reference` section");
        let table = after.split_once("\n## ").map_or(after, |(table, _)| table);
        table
            .lines()
            .filter_map(|line| {
                let row = line.strip_prefix("| `rocm")?;
                let (command, description) = row.split_once("` | ")?;
                let name = command.split_whitespace().next()?;
                Some((
                    name.to_owned(),
                    description.trim_end_matches(" |").to_owned(),
                ))
            })
            .collect()
    }

    #[test]
    fn readme_quick_reference_lists_every_visible_command_with_the_help_preview_marking() {
        use std::collections::{BTreeMap, BTreeSet};

        let readme =
            std::fs::read_to_string(repo_root().join("README.md")).expect("read README.md");
        let rows = quick_reference_rows(&readme);

        let root = Cli::command();
        let visible: BTreeMap<String, bool> = root
            .get_subcommands()
            .filter(|sub| !sub.is_hide_set() && sub.get_name() != "help")
            .map(|sub| {
                let preview = sub
                    .get_about()
                    .is_some_and(|about| about.to_string().starts_with("[preview]"));
                (sub.get_name().to_owned(), preview)
            })
            .collect();

        let listed: BTreeSet<&str> = rows.iter().map(|(name, _)| name.as_str()).collect();
        let missing: Vec<&str> = visible
            .keys()
            .map(String::as_str)
            .filter(|name| !listed.contains(name))
            .collect();
        assert!(
            missing.is_empty(),
            "README.md's Quick reference must list every command `rocm --help` shows; missing: {missing:?}"
        );
        let unknown: Vec<&str> = listed
            .iter()
            .copied()
            .filter(|name| !visible.contains_key(*name))
            .collect();
        assert!(
            unknown.is_empty(),
            "README.md's Quick reference names commands `rocm --help` does not show: {unknown:?}"
        );

        for (name, description) in &rows {
            let help_says_preview = visible[name.as_str()];
            assert_eq!(
                description.starts_with("[preview]"),
                help_says_preview,
                "the Quick reference row for `rocm {name}` must start with `[preview]` exactly when `rocm --help` marks the command [preview]: {description}"
            );
        }
    }

    #[test]
    fn chat_mock_is_accepted_but_not_listed_in_help() {
        for name in ["chat", "dash"] {
            let mut root = Cli::command();
            let help = root
                .find_subcommand_mut(name)
                .unwrap_or_else(|| panic!("no `{name}` subcommand"))
                .render_long_help()
                .to_string();
            assert!(
                !help.contains("--chat-mock"),
                "`rocm {name} --help` must not list --chat-mock:\n{help}"
            );
            Cli::try_parse_from(["rocm", name, "--chat-mock"]).unwrap_or_else(|error| {
                panic!("`rocm {name} --chat-mock` must still parse: {error}")
            });
        }
    }

    #[test]
    fn bench_load_rejects_zero_and_unbounded_numeric_arguments() {
        for args in [
            [
                "rocm",
                "bench",
                "load",
                "--endpoint",
                "http://localhost:8000",
                "--concurrency",
                "0",
            ]
            .as_slice(),
            [
                "rocm",
                "bench",
                "load",
                "--endpoint",
                "http://localhost:8000",
                "--isl",
                "32769",
            ]
            .as_slice(),
            [
                "rocm",
                "bench",
                "load",
                "--endpoint",
                "http://localhost:8000",
                "--osl",
                "32769",
            ]
            .as_slice(),
            [
                "rocm",
                "bench",
                "load",
                "--endpoint",
                "http://localhost:8000",
                "--requests",
                "10001",
            ]
            .as_slice(),
        ] {
            assert!(
                Cli::try_parse_from(args).is_err(),
                "accepted invalid args: {args:?}"
            );
        }
    }

    fn serve_possible_values(arg_id: &str) -> Vec<String> {
        let cli = Cli::command();
        let serve = cli
            .find_subcommand("serve")
            .expect("serve subcommand exists");
        serve
            .get_arguments()
            .find(|arg| arg.get_id().as_str() == arg_id)
            .unwrap_or_else(|| panic!("serve has no `{arg_id}` argument"))
            .get_possible_values()
            .iter()
            .map(|value| value.get_name().to_owned())
            .collect()
    }

    fn serve_arg_help(arg_id: &str) -> String {
        let mut cli = Cli::command();
        let serve = cli
            .find_subcommand_mut("serve")
            .expect("serve subcommand exists");
        let arg = serve
            .get_arguments()
            .find(|arg| arg.get_id().as_str() == arg_id)
            .unwrap_or_else(|| panic!("serve has no `{arg_id}` argument"));
        arg.get_long_help()
            .map(ToString::to_string)
            .or_else(|| arg.get_help().map(ToString::to_string))
            .unwrap_or_default()
    }

    // Both `--engine` and `--device` restrict their input to a fixed set via a
    // clap `value_parser`/`ValueEnum`, so invalid input is rejected as a usage
    // error (exit code 2) with the accepted choices listed. Values are advertised
    // in `--help` and shell completion structurally (not a hand-written doc
    // string), with one deliberate exception: `--device cpu_only` is
    // `#[value(hide = true)]` — still accepted so its exit-1 rejection message
    // survives, but kept out of help and completion. The sync tests below keep the
    // advertised lists honest; `serve_device_help_lists_match_device_policy_names`
    // compares against the full `DevicePolicy` set (hidden entries included, via
    // `get_possible_values`), so a dropped or renamed variant still fails.
    #[test]
    fn serve_engine_help_lists_match_engine_inventory() {
        let mut listed = serve_possible_values("engine");
        let mut expected: Vec<String> = engine_inventory()
            .iter()
            .map(|(name, _)| (*name).to_owned())
            .collect();
        listed.sort();
        expected.sort();
        assert_eq!(
            listed, expected,
            "serve --engine possible-values must stay in sync with engine_inventory()"
        );
    }

    #[test]
    fn serve_device_help_lists_match_device_policy_names() {
        let mut listed = serve_possible_values("device");
        let mut expected: Vec<String> = [
            DevicePolicy::GpuRequired,
            DevicePolicy::GpuPreferred,
            DevicePolicy::CpuOnly,
        ]
        .iter()
        .map(|policy| device_policy_name(policy).to_owned())
        .collect();
        listed.sort();
        expected.sort();
        assert_eq!(
            listed, expected,
            "serve --device possible-values must stay in sync with DevicePolicy names"
        );
    }

    #[test]
    fn serve_rejects_unknown_device_policy_as_usage_error() {
        // An invalid `--device` must fail clap's value validation (a usage error,
        // exit code 2) rather than parsing as a free-form string and failing later
        // in application logic (exit code 1). This keeps `--device` consistent with
        // every other enum-style argument and lists the valid choices in the error.
        let error = parse_serve(&["--device", "bogus"]).expect_err("invalid device rejected");
        assert_eq!(error.kind(), clap::error::ErrorKind::InvalidValue);
    }

    #[test]
    fn serve_accepts_device_policy_values_and_aliases() {
        for (value, expected) in [
            ("gpu_required", DevicePolicyArg::GpuRequired),
            ("gpu_preferred", DevicePolicyArg::GpuPreferred),
            ("cpu_only", DevicePolicyArg::CpuOnly),
            // Historical aliases stay accepted for backward compatibility.
            ("auto", DevicePolicyArg::GpuRequired),
            ("gpu", DevicePolicyArg::GpuRequired),
            ("cpu", DevicePolicyArg::CpuOnly),
        ] {
            let cli = parse_serve(&["--device", value]).expect("device value parses");
            match cli.command {
                Some(Command::Serve { device, .. }) => {
                    assert_eq!(device, Some(expected), "device value `{value}`");
                }
                other => panic!("expected Serve, got {other:?}"),
            }
        }
    }

    fn parse_runtimes(args: &[&str]) -> Result<Cli, clap::Error> {
        let mut argv = vec!["rocm", "runtimes"];
        argv.extend_from_slice(args);
        Cli::try_parse_from(argv)
    }

    /// The two restart flags as `activate` and `rollback` parsed them.
    fn runtimes_restart_flags(args: &[&str]) -> (bool, bool) {
        match parse_runtimes(args).expect("flags parse").command {
            Some(Command::Runtimes {
                command:
                    Some(
                        RuntimesCommand::Activate {
                            restart_services,
                            yes,
                            ..
                        }
                        | RuntimesCommand::Rollback {
                            restart_services,
                            yes,
                        },
                    ),
            }) => (restart_services, yes),
            other => panic!("expected runtimes activate or rollback, got {other:?}"),
        }
    }

    /// `rocm diagnose --model` tells the user that `rocm serve` has no
    /// context-size, KV cache type or GPU layer count option
    /// (`SERVE_OPTIONS_NOTE` and `SERVE_CONTEXT_NOTE` in `gguf_fit.rs`). This
    /// fails when `rocm serve` gains one of them, so the notes are updated with it.
    ///
    /// It can only see the option. Parsing an argv says nothing about what
    /// `rocm serve` hands the engine, which is how the notes came to claim it
    /// passed no context size at all long after the Lemonade route began
    /// computing one for an integrated GPU. That half is guarded where the
    /// window is computed, by
    /// `the_serve_notes_do_not_deny_the_window_this_module_passes` in
    /// `engines/lemonade/src/context_size.rs`.
    #[test]
    fn serve_takes_no_estimate_options_yet() {
        let serve = |extra: &[&str]| {
            let mut argv = vec!["rocm", "serve", "o/r:Q4_K_M"];
            argv.extend_from_slice(extra);
            Cli::try_parse_from(argv)
        };
        assert!(serve(&[]).is_ok(), "the model alone parses");
        for option in [
            &["--context-size", "4096"][..],
            &["--ctx-size", "4096"][..],
            &["--kv-cache-type", "q8_0"][..],
            &["--n-gpu-layers", "20"][..],
        ] {
            assert!(serve(option).is_err(), "rocm serve now takes {option:?}");
        }
    }

    fn parse_diagnose(args: &[&str]) -> Result<Cli, clap::Error> {
        let mut argv = vec!["rocm", "diagnose"];
        argv.extend_from_slice(args);
        Cli::try_parse_from(argv)
    }

    // `--python` points the framework checks at a project environment on this
    // machine; `--distro` examines another machine, where it could not apply,
    // and `--report` describes the torch the engines load.
    #[test]
    fn diagnose_python_takes_a_path_and_refuses_distro() {
        match parse_diagnose(&["--python", "venv/bin/python"]) {
            Ok(Cli {
                command: Some(Command::Diagnose { python, .. }),
                ..
            }) => assert_eq!(python, Some(PathBuf::from("venv/bin/python"))),
            other => panic!("expected diagnose, got {other:?}"),
        }
        for other in [&["--distro", "Ubuntu"][..], &["--report"][..]] {
            let mut args = vec!["--python", "venv"];
            args.extend_from_slice(other);
            let error = parse_diagnose(&args).expect_err("--python takes neither");
            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::ArgumentConflict,
                "{other:?}"
            );
        }
    }

    // `--symptom-file` exists because a pasted error does not survive the shell
    // as an argument: one starting with `-` is not even accepted as
    // `--symptom`'s value. The file form takes `-` (stdin) and any path, and
    // the two sources cannot both be given.
    #[test]
    fn diagnose_takes_the_symptom_from_a_file_or_stdin_but_not_with_symptom() {
        assert!(
            parse_diagnose(&["--symptom", "-x HIP error"]).is_err(),
            "a leading minus is read as a flag, which is what --symptom-file avoids"
        );
        for path in ["-", "error.txt"] {
            match parse_diagnose(&["--symptom-file", path]) {
                Ok(Cli {
                    command:
                        Some(Command::Diagnose {
                            symptom,
                            symptom_file,
                            ..
                        }),
                    ..
                }) => {
                    assert_eq!(symptom, None);
                    assert_eq!(symptom_file, Some(PathBuf::from(path)));
                }
                other => panic!("expected diagnose for {path:?}, got {other:?}"),
            }
        }
        let error = parse_diagnose(&["--symptom", "oom", "--symptom-file", "-"])
            .expect_err("--symptom and --symptom-file are exclusive");
        assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    // `--engine` names where a symptom came from (ROCMAI-955). It takes only
    // the engines the catalog tells apart, so an engine `serve` knows but the
    // catalog does not is a usage error rather than a value silently ignored,
    // and without a symptom it would describe nothing. The symptom may come
    // from either `--symptom` or `--symptom-file`.
    #[test]
    fn diagnose_engine_takes_the_engines_the_catalog_tells_apart() {
        let cli = parse_diagnose(&["--symptom", "torch.OutOfMemoryError", "--engine", "vllm"])
            .expect("vllm parses");
        match cli.command {
            Some(Command::Diagnose {
                engine, symptom, ..
            }) => {
                assert_eq!(
                    engine.map(rocm_core::SymptomEngine::from),
                    Some(rocm_core::SymptomEngine::Vllm)
                );
                assert_eq!(symptom.as_deref(), Some("torch.OutOfMemoryError"));
            }
            other => panic!("expected diagnose, got {other:?}"),
        }
        for unknown in ["lemonade", "aim", "llama.cpp", "VLLM-ish"] {
            let error = parse_diagnose(&["--symptom", "x", "--engine", unknown])
                .expect_err("an engine the catalog does not tell apart must not parse");
            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::InvalidValue,
                "{unknown}"
            );
            assert!(error.to_string().contains("vllm"), "{error}");
        }
        for path in ["-", "error.txt"] {
            match parse_diagnose(&["--symptom-file", path, "--engine", "vllm"]) {
                Ok(Cli {
                    command:
                        Some(Command::Diagnose {
                            engine,
                            symptom_file,
                            ..
                        }),
                    ..
                }) => {
                    assert_eq!(engine, Some(DiagnoseEngineArg::Vllm));
                    assert_eq!(symptom_file, Some(PathBuf::from(path)));
                }
                other => panic!("--symptom-file {path} --engine vllm must parse, got {other:?}"),
            }
        }
        let error = parse_diagnose(&["--engine", "vllm"])
            .expect_err("an engine with no symptom describes nothing");
        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::MissingRequiredArgument
        );
    }

    // The context options describe the model being asked about, so without
    // `--model` they would be accepted and silently do nothing.
    #[test]
    fn diagnose_context_options_are_refused_without_a_model() {
        for args in [
            &["--context-size", "8192"][..],
            &["--kv-cache-type", "q8_0"][..],
        ] {
            let error = parse_diagnose(args).expect_err("an option with nothing to apply to");
            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::MissingRequiredArgument,
                "{args:?}"
            );
            assert!(error.to_string().contains("--model"), "{args:?}: {error}");
        }
    }

    #[test]
    fn diagnose_context_options_reach_the_request_and_bad_values_are_refused() {
        let cli = parse_diagnose(&[
            "--model",
            "o/r:Q4_K_M",
            "--context-size",
            "32768",
            "--kv-cache-type",
            "q4_0",
        ])
        .expect("a model with both options parses");
        match cli.command {
            Some(Command::Diagnose {
                context_size,
                kv_cache_type,
                ..
            }) => {
                assert_eq!(context_size, Some(32768));
                assert_eq!(
                    kv_cache_type.map(rocm_core::gguf_fit::KvCacheType::from),
                    Some(rocm_core::gguf_fit::KvCacheType::Q4_0)
                );
            }
            other => panic!("expected diagnose, got {other:?}"),
        }
        // The smallest size accepted, beside the 0 refused below.
        assert!(parse_diagnose(&["--model", "o/r:Q4_K_M", "--context-size", "1"]).is_ok());
        for bad in [
            &["--context-size", "0"][..],
            &["--context-size", "-1"][..],
            &["--context-size", "lots"][..],
            &["--context-size", "18446744073709551615"][..],
            &["--context-size", "16777217"][..],
            &["--kv-cache-type", "q5_0"][..],
        ] {
            let mut args = vec!["--model", "o/r:Q4_K_M"];
            args.extend_from_slice(bad);
            assert!(parse_diagnose(&args).is_err(), "{bad:?} must not parse");
        }
    }

    // The largest context size the flag takes is the one the estimate is made for,
    // not a number of its own: a figure past it would print an absurd memory
    // need, so clap refuses it before anything is estimated.
    #[test]
    fn the_largest_context_size_accepted_is_the_largest_the_estimate_makes() {
        let largest = rocm_core::gguf_fit::MAX_CONTEXT_SIZE.to_string();
        let cli = parse_diagnose(&["--model", "o/r:Q4_K_M", "--context-size", &largest])
            .expect("the cap itself parses");
        match cli.command {
            Some(Command::Diagnose { context_size, .. }) => {
                assert_eq!(context_size, Some(rocm_core::gguf_fit::MAX_CONTEXT_SIZE));
            }
            other => panic!("expected diagnose, got {other:?}"),
        }
        let over = (rocm_core::gguf_fit::MAX_CONTEXT_SIZE + 1).to_string();
        assert!(parse_diagnose(&["--model", "o/r:Q4_K_M", "--context-size", &over]).is_err());
    }

    // How many quantizations of one repository `rocm diagnose --model` reads is
    // `MAX_PROBED_QUANTIZATIONS` in `gguf_source.rs`, and `--model`'s help is
    // where a user reads it before running the command. A doc comment cannot
    // interpolate a constant, so nothing but this ties the sentence to the cap
    // it describes. Mutation: change the constant and this fails on the stale
    // sentence, which is the one surface a bump would otherwise leave behind.
    #[test]
    fn the_model_help_states_the_cap_on_quantizations_read_in_one_command() {
        let mut command = Cli::command();
        let model = command
            .find_subcommand_mut("diagnose")
            .expect("diagnose subcommand")
            .get_arguments()
            .find(|arg| arg.get_id() == "model")
            .expect("`rocm diagnose` must offer --model");
        let model_help = model
            .get_long_help()
            .or_else(|| model.get_help())
            .expect("--model must be documented")
            .to_string();
        let flat = model_help.split_whitespace().collect::<Vec<_>>().join(" ");
        let cap = format!(
            "the {} smallest at most",
            rocm_core::gguf_source::MAX_PROBED_QUANTIZATIONS
        );
        assert!(
            flat.contains(&cap),
            "`rocm diagnose --help` must state the cap the command actually \
             applies (`{cap}`):\n{model_help}"
        );
    }

    // The other bound on a repository read, and the other figure the same help
    // sentence states: `TOTAL_BUDGET` in `gguf_source.rs`. A doc comment cannot
    // interpolate a constant, so nothing but this ties the words to the budget
    // they describe. Mutation: change `TOTAL_BUDGET` and this fails on the
    // stale sentence.
    #[test]
    fn the_model_help_states_the_budget_the_repository_read_shares() {
        // The help spells the figure as a word, so the number that word stands
        // for is written out here; taking it from `TOTAL_BUDGET` would make the
        // `assert_eq!` below compare the constant with itself. `PHRASE` is that
        // same figure as the word, so when `TOTAL_BUDGET` changes, change both
        // here and the help sentence: nothing derives one from the other.
        const SPELLED_MINUTES: u64 = 2;
        const PHRASE: &str = "two-minute budget";
        assert_eq!(
            rocm_core::gguf_source::TOTAL_BUDGET.as_secs(),
            SPELLED_MINUTES * 60,
            "`rocm diagnose --help` says `{PHRASE}`; TOTAL_BUDGET no longer agrees"
        );
        let mut command = Cli::command();
        let model = command
            .find_subcommand_mut("diagnose")
            .expect("diagnose subcommand")
            .get_arguments()
            .find(|arg| arg.get_id() == "model")
            .expect("`rocm diagnose` must offer --model");
        let model_help = model
            .get_long_help()
            .or_else(|| model.get_help())
            .expect("--model must be documented")
            .to_string();
        let flat = model_help.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            flat.contains(PHRASE),
            "`rocm diagnose --help` must state the budget the command actually \
             applies (`{PHRASE}`):\n{model_help}"
        );
    }

    // `--yes` approves a restart, so on its own it asks for something that was
    // never requested. Mutation: removing `requires = "restart_services"` from
    // either subcommand's `yes` makes that subcommand's argv parse and fails
    // the loop on it.
    #[test]
    fn runtimes_activate_and_rollback_refuse_yes_without_restart_services() {
        for args in [&["activate", "x", "--yes"][..], &["rollback", "--yes"][..]] {
            let error = parse_runtimes(args)
                .expect_err("a bare --yes has nothing to approve and must not parse");
            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::MissingRequiredArgument,
                "expected a missing-argument refusal for {args:?}"
            );
            assert!(
                error.to_string().contains("restart-services"),
                "the refusal must name the flag that is missing for {args:?}:\n{error}"
            );
        }
    }

    // Mutation: making `--restart-services` conflict with `--yes`, or dropping
    // the `yes` field from either variant, fails the pair assertions.
    #[test]
    fn runtimes_restart_flags_parse_together_and_alone() {
        for prefix in [&["activate", "x"][..], &["rollback"][..]] {
            let mut together = prefix.to_vec();
            together.extend(["--restart-services", "--yes"]);
            assert_eq!(
                runtimes_restart_flags(&together),
                (true, true),
                "{together:?}"
            );

            let mut alone = prefix.to_vec();
            alone.push("--restart-services");
            assert_eq!(runtimes_restart_flags(&alone), (true, false), "{alone:?}");

            assert_eq!(runtimes_restart_flags(prefix), (false, false), "{prefix:?}");
        }
    }

    #[test]
    fn runtimes_activate_parses_the_runtime_it_was_given() {
        let cli = parse_runtimes(&["activate", "release-pip-x", "--restart-services", "--yes"])
            .expect("activate parses");
        match cli.command {
            Some(Command::Runtimes {
                command: Some(RuntimesCommand::Activate { runtime, .. }),
            }) => assert_eq!(runtime, "release-pip-x"),
            other => panic!("expected runtimes activate, got {other:?}"),
        }
    }

    /// `--json` belongs to `list` alone: bare `rocm runtimes` stays the text
    /// listing, so a script has to name the subcommand to get JSON.
    #[test]
    fn runtimes_json_is_a_list_flag() {
        for (args, json) in [(&["list", "--json"][..], true), (&["list"][..], false)] {
            match parse_runtimes(args).expect("runtimes list parses").command {
                Some(Command::Runtimes {
                    command: Some(RuntimesCommand::List { json: parsed }),
                }) => assert_eq!(parsed, json, "{args:?}"),
                other => panic!("expected runtimes list, got {other:?}"),
            }
        }
        assert!(
            parse_runtimes(&["--json"]).is_err(),
            "`rocm runtimes --json` must be rejected, not read as `list --json`"
        );
    }

    fn parse_serve(args: &[&str]) -> Result<Cli, clap::Error> {
        let mut argv = vec!["rocm", "serve", "qwen"];
        argv.extend_from_slice(args);
        Cli::try_parse_from(argv)
    }

    #[test]
    fn serve_wait_parses_and_conflicts_with_attached_modes() {
        let cli = parse_serve(&["--wait"]).expect("--wait parses");
        assert!(matches!(
            cli.command,
            Some(Command::Serve { wait: true, .. })
        ));
        let cli = parse_serve(&[]).expect("default parses");
        assert!(matches!(
            cli.command,
            Some(Command::Serve { wait: false, .. })
        ));
        assert!(parse_serve(&["--wait", "--verbose"]).is_err());
        assert!(parse_serve(&["--wait", "--foreground"]).is_err());
    }

    #[test]
    fn serve_parses_verbose_and_no_smoke_test_flags() {
        let cli = parse_serve(&["--verbose", "--no-smoke-test"]).expect("flags parse");
        match cli.command {
            Some(Command::Serve {
                verbose,
                no_smoke_test,
                foreground,
                managed,
                ..
            }) => {
                assert!(verbose, "--verbose should set verbose");
                assert!(no_smoke_test, "--no-smoke-test should set no_smoke_test");
                assert!(!foreground);
                assert!(!managed);
            }
            other => panic!("expected Serve, got {other:?}"),
        }
    }

    #[test]
    fn serve_without_port_flag_requests_automatic_selection() {
        let cli = parse_serve(&[]).expect("bare serve parses");
        match cli.command {
            Some(Command::Serve { port, host, .. }) => {
                assert_eq!(port, None, "omitted --port must stay unresolved");
                assert_eq!(host, DEFAULT_LOCAL_HOST);
                assert!(crate::serve_port::PortRequest::from_flag(port).is_auto());
            }
            other => panic!("expected Serve, got {other:?}"),
        }
    }

    #[test]
    fn serve_with_explicit_port_keeps_it_concrete() {
        let cli = parse_serve(&["--port", "8000"]).expect("explicit port parses");
        match cli.command {
            Some(Command::Serve { port, .. }) => {
                assert_eq!(port, Some(8000));
                assert_eq!(
                    crate::serve_port::PortRequest::from_flag(port),
                    crate::serve_port::PortRequest::Explicit(8000)
                );
            }
            other => panic!("expected Serve, got {other:?}"),
        }
    }

    #[test]
    fn serve_rejects_a_zero_or_out_of_range_port() {
        for bad in ["0", "65536", "-1", "auto"] {
            let error = parse_serve(&["--port", bad]).expect_err("must be rejected");
            assert!(
                error.to_string().contains("between 1 and 65535"),
                "unexpected error for --port {bad}: {error}"
            );
        }
    }

    #[test]
    fn hidden_engine_serve_command_keeps_a_concrete_default_port() {
        // Only the user-facing verb gained automatic selection; the direct engine
        // entry point still requires (and defaults to) a concrete port.
        let cli = Cli::try_parse_from([
            "rocm",
            "__engine-serve-http",
            "lemonade",
            "svc-1",
            "qwen",
            "--state-path",
            "state.json",
        ])
        .expect("hidden engine command parses");
        match cli.command {
            Some(Command::EngineServeHttp { port, host, .. }) => {
                assert_eq!(port, rocm_core::DEFAULT_LOCAL_PORT);
                assert_eq!(host, DEFAULT_LOCAL_HOST);
            }
            other => panic!("expected EngineServeHttp, got {other:?}"),
        }
    }

    #[test]
    fn serve_port_help_documents_omission_and_the_custom_host_rule() {
        let help = serve_arg_help("port");
        assert!(help.contains("11435"), "{help}");
        assert!(help.contains("automatically"), "{help}");
        assert!(help.contains("127.0.0.1"), "{help}");
        assert!(help.contains("explicit --port"), "{help}");
        assert!(
            help.contains(crate::serve_port::AUTO_PORT_RANGE_ENV),
            "the help must name the variable that moves the scan: {help}"
        );
    }

    #[test]
    fn serve_verbose_conflicts_with_managed() {
        // `--verbose` streams logs in the foreground; a backgrounded managed
        // server has no foreground stream to attach to, so the two are mutually
        // exclusive (point users at `rocm logs` for a managed server instead).
        let error = parse_serve(&["--verbose", "--managed"]).expect_err("conflict rejected");
        assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn serve_defaults_have_all_flags_off() {
        let cli = parse_serve(&[]).expect("bare serve parses");
        match cli.command {
            Some(Command::Serve {
                verbose,
                no_smoke_test,
                foreground,
                managed,
                ..
            }) => {
                assert!(!verbose && !no_smoke_test && !foreground && !managed);
            }
            other => panic!("expected Serve, got {other:?}"),
        }
    }

    #[test]
    fn serve_parses_generation_flags() {
        let cli = parse_serve(&[
            "--temperature",
            "0.5",
            "--top-p",
            "0.25",
            "--max-tokens",
            "128",
        ])
        .expect("generation flags parse");
        match cli.command {
            Some(Command::Serve {
                temperature,
                top_p,
                max_tokens,
                ..
            }) => {
                assert_eq!(temperature, Some(0.5));
                assert_eq!(top_p, Some(0.25));
                assert_eq!(max_tokens, Some(128));
            }
            other => panic!("expected Serve, got {other:?}"),
        }
    }

    #[test]
    fn serve_rejects_out_of_range_sampling() {
        // top-p is a probability; temperature must be non-negative. Both are
        // validated at the CLI boundary so a bad value never reaches the engine.
        assert_eq!(
            parse_serve(&["--top-p=1.5"])
                .expect_err("top-p above 1.0 is rejected")
                .kind(),
            clap::error::ErrorKind::ValueValidation
        );
        assert_eq!(
            parse_serve(&["--temperature=-0.1"])
                .expect_err("negative temperature is rejected")
                .kind(),
            clap::error::ErrorKind::ValueValidation
        );
        assert_eq!(
            parse_serve(&["--max-tokens=0"])
                .expect_err("zero max-tokens is rejected")
                .kind(),
            clap::error::ErrorKind::ValueValidation
        );
    }

    #[test]
    fn serve_negative_sampling_space_form_reaches_range_validator() {
        // The space form (`--temperature -1`) must reach the value parser and
        // report a value error, not be rejected by clap as an unexpected argument.
        // This is the classic negative-number-as-flag gotcha; `allow_negative_numbers`
        // makes both forms validate identically. `--max-tokens` shares the gotcha even
        // though it is a positive integer: the ambiguity is at the tokenizer, before the
        // value parser runs, so the space form must reach `parse_positive_u32` too.
        for args in [
            &["--temperature", "-1"][..],
            &["--temperature=-1"][..],
            &["--top-p", "-0.5"][..],
            &["--top-p=-0.5"][..],
            &["--max-tokens", "-1"][..],
            &["--max-tokens=-1"][..],
        ] {
            assert_eq!(
                parse_serve(args)
                    .expect_err("negative sampling value is rejected")
                    .kind(),
                clap::error::ErrorKind::ValueValidation,
                "expected range validation for {args:?}"
            );
        }
    }

    #[test]
    fn chat_negative_sampling_space_form_reaches_range_validator() {
        // Mirrors `serve_negative_sampling_space_form_reaches_range_validator`: the
        // same numeric value flags carry `allow_negative_numbers` on `chat`, so the
        // space form reaches the value parser instead of clap's unexpected-argument path.
        for args in [
            &["--temperature", "-1"][..],
            &["--temperature=-1"][..],
            &["--top-p", "-0.5"][..],
            &["--top-p=-0.5"][..],
            &["--max-tokens", "-1"][..],
            &["--max-tokens=-1"][..],
        ] {
            let mut argv = vec!["rocm", "chat", "--prompt", "hi"];
            argv.extend_from_slice(args);
            assert_eq!(
                Cli::try_parse_from(argv)
                    .expect_err("negative sampling value is rejected")
                    .kind(),
                clap::error::ErrorKind::ValueValidation,
                "expected range validation for {args:?}"
            );
        }
    }

    #[test]
    fn chat_parses_generation_flags() {
        let cli = Cli::try_parse_from([
            "rocm",
            "chat",
            "--prompt",
            "hello",
            "--temperature",
            "0.5",
            "--top-p",
            "0.25",
            "--max-tokens",
            "64",
        ])
        .expect("chat generation flags parse");
        match cli.command {
            Some(Command::Chat {
                temperature,
                top_p,
                max_tokens,
                ..
            }) => {
                assert_eq!(temperature, Some(0.5));
                assert_eq!(top_p, Some(0.25));
                assert_eq!(max_tokens, Some(64));
            }
            other => panic!("expected Chat, got {other:?}"),
        }
    }

    #[test]
    fn chat_rejects_zero_max_tokens() {
        let error = Cli::try_parse_from(["rocm", "chat", "--prompt", "hello", "--max-tokens", "0"])
            .expect_err("zero max-tokens is rejected");
        assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
    }

    /// `logging::is_enabled_for` decides that `rocm uninstall` skips the client
    /// log from the parsed command, so a flag in front of the command, or an
    /// alias for it, cannot start the logger again and make a dry run list a
    /// `logs` folder it had just made. The e2e scenario `uninstall-06` proves the
    /// behaviour; this pins the decision. `Cli` has no global flag today, so the
    /// flags are put in front of the same `Command` in a parser of its own, and
    /// the last part fails when `Cli` gains one, so this is extended with it.
    #[test]
    fn a_global_flag_before_the_command_does_not_change_the_logger_decision() {
        #[derive(Parser, Debug)]
        struct WithGlobalFlags {
            #[arg(long, global = true)]
            remote: Option<String>,
            #[arg(long, global = true)]
            verbose: bool,
            #[command(subcommand)]
            command: Option<Command>,
        }
        let decide = |args: &[&str]| {
            let argv = std::iter::once("rocm").chain(args.iter().copied());
            let cli = WithGlobalFlags::try_parse_from(argv).expect("parses");
            crate::logging::is_enabled_for(cli.command.as_ref(), &[])
        };
        for flags in [
            &[][..],
            &["--remote", "host"][..],
            &["--verbose"][..],
            &["--verbose", "--remote", "host"][..],
        ] {
            let with_flags = |command: &[&str]| decide(&[flags, command].concat());
            assert!(!with_flags(&["uninstall"]), "{flags:?} uninstall");
            assert!(!with_flags(&["uninstall", "--dry-run"]), "{flags:?}");
            assert!(with_flags(&["examine"]), "{flags:?} examine");
            assert!(
                with_flags(&["runtimes", "uninstall", "x"]),
                "{flags:?} runtimes uninstall"
            );
            assert!(with_flags(&[]), "{flags:?} alone");
        }

        // The real `Cli`: no top-level flag but clap's own, which end the run
        // before a command exists, and `--yes`, which only the plain-language
        // router in `main` reads and the parser refuses; none of them reaches
        // a command, so the logger starts for them as it always did.
        let own_flags: Vec<_> = Cli::command()
            .get_arguments()
            .map(|arg| arg.get_id().as_str().to_owned())
            .filter(|id| !matches!(id.as_str(), "help" | "version"))
            .collect();
        assert!(
            own_flags.is_empty(),
            "`Cli` gained the top-level flag(s) {own_flags:?}: put them in front of \
             `uninstall` in this test"
        );
        for flag in ["--help", "--version", "--yes"] {
            let cli = Cli::try_parse_from(["rocm", flag, "uninstall"]).ok();
            assert!(
                crate::logging::is_enabled_for(
                    cli.as_ref().and_then(|cli| cli.command.as_ref()),
                    &[flag.to_owned(), "uninstall".to_owned()],
                ),
                "{flag} uninstall"
            );
        }
    }

    /// `--force` is a likely guess for "skip the confirmation", and without a
    /// declared `--force` clap answers it, and every near miss of it, with
    /// `--force-dev-binaries`, which removes the binaries of a development build.
    /// The scenario `uninstall-mistyped-force-is-not-answered-with-a-destructive-flag`
    /// proves the real binary's output; this pins the parse behind it.
    #[test]
    fn a_mistyped_force_never_reaches_the_dev_binaries_flag() {
        // `--force` itself parses, so the handler can say what to use instead.
        let cli = Cli::try_parse_from(["rocm", "uninstall", "--force"]).unwrap();
        let Some(Command::Uninstall {
            force,
            force_dev_binaries,
            ..
        }) = cli.command
        else {
            panic!("not an uninstall command");
        };
        assert!(force.is_some() && !force_dev_binaries);
        let refusal = reject_force(force.is_some(), &UninstallOptions::default())
            .unwrap_err()
            .to_string();
        assert!(refusal.contains("`--force` is not an option"), "{refusal}");
        assert!(refusal.contains("--yes"), "{refusal}");
        assert!(!refusal.contains("force-dev-binaries"), "{refusal}");
        // Its last line is the command meant, which
        // `uninstall_force_advice_parses_and_clears_the_refusal` runs.
        assert_eq!(
            rocm_core::recovery_hint::try_command(&refusal),
            Some("rocm uninstall --yes"),
            "{refusal}"
        );
        assert!(reject_force(false, &UninstallOptions::default()).is_ok());
        // `--force=x` is the same mistake, and gets the same answer rather than
        // a usage line that lists every flag.
        let cli = Cli::try_parse_from(["rocm", "uninstall", "--force=x"]).unwrap();
        let Some(Command::Uninstall { force, .. }) = cli.command else {
            panic!("not an uninstall command");
        };
        assert!(reject_force(force.is_some(), &UninstallOptions::default()).is_err());

        // Near misses and the forms clap suggests from elsewhere in the command
        // line never offer the destructive flag.
        for args in [
            vec!["uninstall", "--forc"],
            vec!["uninstall", "--forcee"],
            vec!["uninstall", "--keep-binaries", "--forc"],
            vec!["uninstall", "-f"],
            vec!["--force", "uninstall"],
        ] {
            let error = cli_command()
                .try_get_matches_from(std::iter::once("rocm").chain(args.iter().copied()))
                .unwrap_err();
            let rendered = error.render().to_string();
            assert!(
                !rendered.contains("force-dev-binaries"),
                "{args:?} was answered with the destructive flag:\n{rendered}"
            );
            assert_eq!(error.exit_code(), 2, "{args:?}");
        }

        // The guard depends on clap offering the hidden `--force` as the
        // suggestion for a near miss: its candidates are every declared long
        // name, hidden or not. If a clap upgrade stopped suggesting hidden
        // arguments, `--forc` would be answered with `--force-dev-binaries`
        // again, so the near misses must name `--force` and not the
        // destructive flag. The two checks together are independent of
        // clap's wording around the suggestion.
        for args in [
            vec!["uninstall", "--forc"],
            vec!["uninstall", "--keep-binaries", "--forc"],
        ] {
            let rendered = cli_command()
                .try_get_matches_from(std::iter::once("rocm").chain(args.iter().copied()))
                .unwrap_err()
                .render()
                .to_string();
            assert!(
                rendered.contains("--force") && !rendered.contains("force-dev-binaries"),
                "{args:?} must be steered to the declared `--force`, not the destructive flag:\n{rendered}"
            );
        }

        // The whole flag misspelled is still met with the flag it was meant to be.
        let error = cli_command()
            .try_get_matches_from(["rocm", "uninstall", "--force-dev-binary"])
            .unwrap_err()
            .render()
            .to_string();
        assert!(error.contains("--force-dev-binaries"), "{error}");

        // It stays out of the help.
        let mut command = cli_command();
        let help = command
            .find_subcommand_mut("uninstall")
            .unwrap()
            .render_long_help()
            .to_string();
        let flowed = help.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(!flowed.contains("Not an option"), "{help}");
    }

    /// The help leads with the safe preview, then the real run, as the tip a
    /// person reads before running a command that deletes things.
    #[test]
    fn uninstall_help_shows_a_dry_run_before_the_real_run() {
        let mut command = cli_command();
        let help = command
            .find_subcommand_mut("uninstall")
            .expect("uninstall subcommand")
            .render_long_help()
            .to_string();
        let examples = help.split_once("EXAMPLES:").map_or_else(
            || panic!("`rocm uninstall --help` has no examples:\n{help}"),
            |(_, rest)| rest,
        );
        let rows: Vec<&str> = examples
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .collect();
        assert_eq!(
            rows.first().copied(),
            Some("rocm uninstall --dry-run"),
            "{examples}"
        );
        assert!(rows.contains(&"rocm uninstall"), "{examples}");
    }

    /// Every system folder `rocm uninstall --help` names is one the uninstall
    /// really refuses as a system location. The list is abbreviated (`...`).
    /// Each platform's names are checked on that platform's lane.
    #[test]
    fn uninstall_help_names_only_folders_it_refuses() {
        let mut command = cli_command();
        let help = command
            .find_subcommand_mut("uninstall")
            .expect("uninstall subcommand")
            .render_long_help()
            .to_string();
        // Whitespace collapsed, not just newlines: help wraps to the terminal, and the
        // hanging indent of a continuation line would otherwise sit inside the list.
        let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
        let list = help
            .split_once("system location (")
            .and_then(|(_, rest)| rest.split_once(')'))
            .map_or_else(
                || panic!("no system-location list in:\n{help}"),
                |(list, _)| list,
            );
        let names: Vec<&str> = list
            .split([',', ';'])
            .map(str::trim)
            .filter(|name| !name.is_empty() && *name != "...")
            .collect();
        assert!(
            names.contains(&"/usr") && names.contains(&"Windows"),
            "{list}"
        );
        for name in names {
            let path = if name.starts_with('/') {
                if !cfg!(unix) {
                    continue;
                }
                std::path::PathBuf::from(name)
            } else {
                if !cfg!(windows) {
                    continue;
                }
                std::path::PathBuf::from(format!("{}/{name}", rocm_core::windows_system_drive()))
            };
            assert_eq!(
                rocm_core::uninstall_root_verdict(&path, None, &[]),
                rocm_core::UninstallRootVerdict::Refused(rocm_core::ProtectedLocation::System),
                "--help names {name} as a system location"
            );
        }
    }

    #[test]
    fn update_rejects_zero_timeout_secs() {
        let error = Cli::try_parse_from(["rocm", "update", "--json", "--timeout-secs", "0"])
            .expect_err("zero timeout-secs is rejected");
        assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
    }

    /// `--any-age` and an explicit `--older-than-hours` would be two answers to
    /// one question; clap has to reject the pair rather than silently pick one.
    #[test]
    fn services_prune_rejects_any_age_with_an_explicit_age() {
        let error = Cli::try_parse_from([
            "rocm",
            "services",
            "prune",
            "--any-age",
            "--older-than-hours",
            "5",
        ])
        .expect_err("the two age arguments must conflict");
        let rendered = error.to_string();
        assert!(
            rendered.contains("--any-age") && rendered.contains("--older-than-hours"),
            "the conflict must name both arguments:\n{rendered}"
        );
    }

    #[test]
    fn update_dry_run_does_not_require_apply() {
        Cli::try_parse_from(["rocm", "update", "--dry-run"])
            .expect("update --dry-run should parse without --apply");
        Cli::try_parse_from(["rocm", "update", "--apply", "--dry-run"])
            .expect("update --apply --dry-run should still parse");
        Cli::try_parse_from(["rocm", "update", "--dry-run", "--runtime", "rocm-6.2"])
            .expect("update --dry-run --runtime should parse without --apply");
        Cli::try_parse_from(["rocm", "update", "--dry-run", "--activate"])
            .expect("update --dry-run --activate should parse without --apply");
    }

    #[test]
    fn update_dry_run_conflicts_with_json() {
        Cli::try_parse_from(["rocm", "update", "--dry-run", "--json"]).expect_err(
            "update --dry-run --json should be rejected instead of silently dropping --json",
        );
    }

    #[test]
    fn install_sdk_accepts_family_override() {
        Cli::try_parse_from([
            "rocm",
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--prefix",
            "D:\\ROCm\\therock_venvs",
            "--family",
            "gfx110X-all",
        ])
        .expect("install sdk should accept a TheRock family override");
    }

    #[test]
    fn install_sdk_devel_flag_defaults_off_and_wires_through_when_passed() {
        let cli = Cli::try_parse_from(["rocm", "install", "sdk"])
            .expect("install sdk should parse with no flags");
        match cli.command {
            Some(Command::Install {
                target: InstallTarget::Sdk { devel, .. },
            }) => assert!(!devel, "--devel should default to false"),
            other => panic!("expected an install sdk target, got {other:?}"),
        }

        let cli = Cli::try_parse_from(["rocm", "install", "sdk", "--devel"])
            .expect("install sdk should accept --devel");
        match cli.command {
            Some(Command::Install {
                target: InstallTarget::Sdk { devel, .. },
            }) => assert!(devel, "--devel should set the flag to true"),
            other => panic!("expected an install sdk target, got {other:?}"),
        }
    }

    /// The channel a parsed `install sdk` carries, or the clap error.
    fn install_sdk_channel(args: &[&str]) -> Result<crate::therock::TheRockChannel, clap::Error> {
        let argv = ["rocm", "install", "sdk"]
            .into_iter()
            .chain(args.iter().copied());
        match Cli::try_parse_from(argv)?.command {
            Some(Command::Install {
                target: InstallTarget::Sdk { channel, .. },
            }) => Ok(channel),
            other => panic!("expected an install sdk target, got {other:?}"),
        }
    }

    /// The channel a parsed `runtimes adopt` carries, or the clap error.
    fn adopt_channel(args: &[&str]) -> Result<Option<crate::therock::TheRockChannel>, clap::Error> {
        let argv = ["rocm", "runtimes", "adopt", "--python", "python3"]
            .into_iter()
            .chain(args.iter().copied());
        match Cli::try_parse_from(argv)?.command {
            Some(Command::Runtimes {
                command: Some(RuntimesCommand::Adopt { channel, .. }),
            }) => Ok(channel),
            other => panic!("expected a runtimes adopt command, got {other:?}"),
        }
    }

    /// A channel that is not one is a usage error that names every channel the
    /// install path knows, the way `--format` already refuses a bad format, so a
    /// script can tell a typo (exit 2) from an install that failed (exit 1). The
    /// names listed are the install path's own variants, so a channel added there
    /// is listed here without touching either flag.
    #[test]
    fn an_unknown_sdk_channel_is_a_usage_error_that_lists_the_channels() {
        use clap::ValueEnum;
        let error = install_sdk_channel(&["--channel", "bogus"])
            .expect_err("a channel that is not one must be refused by the parser");
        assert_eq!(error.kind(), clap::error::ErrorKind::InvalidValue);
        assert_eq!(error.exit_code(), 2, "a usage error exits 2, not 1");
        let rendered = error.to_string();
        assert!(rendered.contains("bogus"), "{rendered}");
        for channel in crate::therock::TheRockChannel::value_variants() {
            assert!(
                rendered.contains(channel.as_str()),
                "the refusal must list `{}`:\n{rendered}",
                channel.as_str()
            );
        }

        let error = adopt_channel(&["--channel", "bogus"])
            .expect_err("adopt must refuse an unknown channel before probing anything");
        assert_eq!(error.kind(), clap::error::ErrorKind::InvalidValue);
        assert_eq!(error.exit_code(), 2);
    }

    /// Every channel is accepted as typed, in any letter case (the install path
    /// has always lowercased what it was given), and an install with no
    /// `--channel` reads the release channel. For adopt, no flag stays no flag so
    /// the runtime id can still name the channel.
    #[test]
    fn sdk_channels_parse_in_any_case_and_default_to_release() {
        use crate::therock::TheRockChannel;
        use clap::ValueEnum;
        for channel in TheRockChannel::value_variants() {
            let name = channel.as_str();
            for spelling in [name.to_owned(), name.to_uppercase()] {
                assert_eq!(
                    install_sdk_channel(&["--channel", &spelling]).expect("parses"),
                    *channel
                );
                assert_eq!(
                    adopt_channel(&["--channel", &spelling]).expect("parses"),
                    Some(*channel)
                );
            }
        }
        assert_eq!(
            install_sdk_channel(&[]).expect("parses"),
            TheRockChannel::Release
        );
        assert_eq!(adopt_channel(&[]).expect("parses"), None);
    }

    #[test]
    fn install_sdk_verbose_flag_defaults_off_and_wires_through_when_passed() {
        for (args, expected) in [
            (vec!["rocm", "install", "sdk"], false),
            (vec!["rocm", "install", "sdk", "--verbose"], true),
            // A preview prints the whole plan either way, so the pair is accepted.
            (
                vec!["rocm", "install", "sdk", "--dry-run", "--verbose"],
                true,
            ),
        ] {
            let cli = Cli::try_parse_from(&args).expect("install sdk should parse");
            match cli.command {
                Some(Command::Install {
                    target: InstallTarget::Sdk { verbose, .. },
                }) => assert_eq!(verbose, expected, "{args:?}"),
                other => panic!("expected an install sdk target, got {other:?}"),
            }
        }
    }

    #[test]
    fn t5_bench_load_clap_parse_smoke() {
        // T5: verify BenchCommand::Load parses correctly including comma-separated concurrency.
        let cli = Cli::try_parse_from([
            "rocm",
            "bench",
            "load",
            "--endpoint",
            "http://x",
            "--concurrency",
            "1,8,32,64",
        ])
        .expect("rocm bench load should parse");
        match cli.command {
            Some(Command::Bench {
                command: BenchCommand::Load { concurrency, .. },
            }) => {
                assert_eq!(concurrency, vec![1u32, 8, 32, 64]);
            }
            other => panic!("expected Bench/Load, got {other:?}"),
        }
    }

    /// ROCMAI-541: the log-remediation lines printed next to a crash told users
    /// to run `rocm logs <service_id>`, which has never selected a service —
    /// `rocm logs` takes `--service`, and its positional argument is a
    /// free-text search query, so the recommended command ran and quietly
    /// searched for the id. Nothing caught it because no test ever parsed the
    /// commands the output recommends.
    ///
    /// Both surviving spellings are genuine and both are kept: `rocm services
    /// logs <id>` is the services-cluster form and `rocm logs --service <id>`
    /// the top-level one. What has to hold is that whichever a message names
    /// actually parses as a way to read that service's log.
    #[test]
    fn the_log_commands_the_crash_messages_name_actually_parse() {
        // Parsing is not the property under test — the buggy spelling parsed
        // too. What has to hold is that the id reaches the field that actually
        // selects a service, so each form is asserted on its *resolved* value.
        for argv in [
            ["rocm", "services", "logs", "svc-1"].as_slice(),
            ["rocm", "services", "logs", "svc-1", "--follow"].as_slice(),
        ] {
            let parsed = Cli::try_parse_from(argv)
                .unwrap_or_else(|error| panic!("`{}` must parse: {error}", argv.join(" ")));
            match parsed.command {
                Some(Command::Services {
                    command: Some(ServicesCommand::Logs { service_id, .. }),
                }) => assert_eq!(
                    service_id,
                    "svc-1",
                    "`{}` must select svc-1",
                    argv.join(" ")
                ),
                other => panic!("`{}` must be services/logs, got {other:?}", argv.join(" ")),
            }
        }
        for argv in [
            ["rocm", "logs", "--service", "svc-1"].as_slice(),
            ["rocm", "logs", "--service", "svc-1", "--follow"].as_slice(),
        ] {
            let parsed = Cli::try_parse_from(argv)
                .unwrap_or_else(|error| panic!("`{}` must parse: {error}", argv.join(" ")));
            match parsed.command {
                Some(Command::Logs { service, .. }) => assert_eq!(
                    service.as_deref(),
                    Some("svc-1"),
                    "`{}` must select svc-1",
                    argv.join(" ")
                ),
                other => panic!("`{}` must be logs, got {other:?}", argv.join(" ")),
            }
        }

        // The form the bug used. It parses, which is precisely why the defect
        // was silent: it selects no service, so it cannot be recommended as a
        // way to read one's log.
        let parsed = Cli::try_parse_from(["rocm", "logs", "svc-1"])
            .expect("the positional form parses as a search query");
        assert!(
            matches!(parsed.command, Some(Command::Logs { service: None, .. })),
            "the positional form selects no service: {:?}",
            parsed.command
        );
    }

    /// ROCMAI-543: the clap doc comments are the largest single surface of
    /// user-facing text this fix rewrote, and nothing exercised them — no test
    /// renders `--help` at all. Walking the whole command tree, rather than
    /// only the top-level `--help`, is what makes this cover the edits that
    /// were actually made: every one of them sits on a nested subcommand's
    /// field or variant (`rocm runtime install --family`, `rocm services
    /// prune --older-than-hours`, `rocm runtime rollback`'s `after_help`,
    /// ...), none of which the top-level help renders. Asserting on the
    /// rendered help rather than on individual strings means a future option
    /// added anywhere in the tree is covered the day it lands.
    #[test]
    fn every_help_text_in_the_command_tree_is_ascii() {
        fn assert_ascii_help(cmd: &mut clap::Command, path: &str) {
            // Both renderings: `-h` and `--help` draw from different fields
            // (`about` vs `long_about`, and clap truncates the short form at
            // the first paragraph), so a non-ASCII character in a later
            // paragraph is only visible in the long form.
            for rendered in [cmd.render_help(), cmd.render_long_help()] {
                let rendered = rendered.to_string();
                assert!(
                    rendered.is_ascii(),
                    "`{path} --help` must be ASCII-only; non-ASCII punctuation renders as \
                     mojibake on a Windows console using the OEM code page (ROCMAI-543): \
                     {rendered}"
                );
            }
            // Collect first: `find_subcommand_mut` needs a mutable borrow that
            // cannot overlap the iterator borrowing `cmd`.
            let names: Vec<String> = cmd
                .get_subcommands()
                .map(|sub| sub.get_name().to_owned())
                .collect();
            for name in names {
                let child_path = format!("{path} {name}");
                let child = cmd
                    .find_subcommand_mut(&name)
                    .expect("subcommand name was just enumerated from this command");
                assert_ascii_help(child, &child_path);
            }
        }

        assert_ascii_help(&mut Cli::command(), "rocm");
    }

    /// Help is wrapped to the terminal (clap's `wrap_help`, enabled in the root
    /// `Cargo.toml`), but an example is a command to copy: a row that wrapped
    /// would continue at the example block's own indent and read as another
    /// example. So the EXAMPLES block of every command renders the same in an
    /// 80-column terminal as in a 200-column one, meaning every row fits 80.
    #[test]
    fn examples_in_every_help_text_fit_an_80_column_terminal() {
        fn examples_at(cmd: &clap::Command, width: usize) -> Option<String> {
            let help = cmd.clone().term_width(width).render_long_help().to_string();
            let block: Vec<&str> = help
                .lines()
                .skip_while(|line| !matches!(line.trim_end(), "EXAMPLES:" | "Examples:"))
                .take_while(|line| !line.trim().is_empty())
                .collect();
            (!block.is_empty()).then(|| block.join("\n"))
        }
        fn check(cmd: &clap::Command, path: &str, checked: &mut usize) {
            let wide = examples_at(cmd, 200);
            if wide.is_some() {
                *checked += 1;
            }
            assert_eq!(
                examples_at(cmd, 80),
                wide,
                "an example row of `{path} --help` does not fit 80 columns and wraps"
            );
            for sub in cmd.get_subcommands() {
                check(sub, &format!("{path} {}", sub.get_name()), checked);
            }
        }

        // Without clap's `wrap_help` the width is ignored and both renderings are
        // equal, so the comparison below could not fail; this is what keeps the test
        // meaningful if the feature is ever dropped.
        let root = Cli::command();
        let render = |width: usize| {
            root.clone()
                .term_width(width)
                .render_long_help()
                .to_string()
        };
        assert_ne!(
            render(80),
            render(200),
            "help does not change with the terminal width: `wrap_help` is off"
        );

        let mut checked = 0;
        check(&root, "rocm", &mut checked);
        // Guards against an extraction that finds nothing and so compares nothing.
        assert!(checked > 1, "found EXAMPLES in {checked} command(s)");
    }

    /// Sibling of `every_help_text_in_the_command_tree_is_ascii`, for the same
    /// reason one level down: clap renders a doc comment verbatim, with no
    /// markdown processing anywhere in its pipeline, so `**every**` written in
    /// a doc comment reaches the user's terminal as literal asterisks. That had
    /// already happened on `Examine`, where the ASCII test could not see it
    /// because `*` and `_` are ASCII.
    ///
    /// Only `**` and `__` are rejected, and only those: they have no honest
    /// use in plain help text. A single `*` does (`gfx110*`, a glob in an
    /// example), and backticks are the repo's deliberate house style for
    /// quoting commands in help, so neither is banned here.
    ///
    /// The hidden `__engine-*` subcommands are a real `__` in rendered help —
    /// their own usage lines print their names — so each command's internal
    /// names are removed before the search rather than the check being
    /// dropped. The list is read off the command tree, not hard-coded, so a
    /// new hidden command does not make this fail spuriously.
    #[test]
    fn no_help_text_in_the_command_tree_contains_markdown_emphasis() {
        fn assert_no_markdown_emphasis(cmd: &mut clap::Command, path: &str) {
            let mut internal: Vec<String> = cmd
                .get_subcommands()
                .map(|sub| sub.get_name().to_owned())
                .filter(|name| name.starts_with("__"))
                .collect();
            if cmd.get_name().starts_with("__") {
                internal.push(cmd.get_name().to_owned());
            }

            // Both renderings, for the same reason as the ASCII test: `-h`
            // truncates at the first paragraph, so emphasis in a later one is
            // only visible in the long form.
            for rendered in [cmd.render_help(), cmd.render_long_help()] {
                let mut rendered = rendered.to_string();
                for name in &internal {
                    rendered = rendered.replace(name.as_str(), "");
                }
                for marker in ["**", "__"] {
                    assert!(
                        !rendered.contains(marker),
                        "`{path} --help` must not contain markdown emphasis (`{marker}`); \
                         clap renders doc comments verbatim, so the user sees the markup \
                         itself: {rendered}"
                    );
                }
            }
            // Collect first: `find_subcommand_mut` needs a mutable borrow that
            // cannot overlap the iterator borrowing `cmd`.
            let names: Vec<String> = cmd
                .get_subcommands()
                .map(|sub| sub.get_name().to_owned())
                .collect();
            for name in names {
                let child_path = format!("{path} {name}");
                let child = cmd
                    .find_subcommand_mut(&name)
                    .expect("subcommand name was just enumerated from this command");
                assert_no_markdown_emphasis(child, &child_path);
            }
        }

        assert_no_markdown_emphasis(&mut Cli::command(), "rocm");
    }
}
