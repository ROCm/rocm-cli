// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Simulated hosts: a directory that stands in for `/` when the CLI asks what
//! hardware it is running on.
//!
//! An `e2e-test-hooks` build of `rocm` reads its hardware probes — the KFD
//! topology, `/dev/kfd`, `/dev/dxg`, `/sys/class/drm`, `/sys/module/amdgpu`,
//! `/proc/version`, `/etc/os-release` and the WSL plumbing under `/usr/lib/wsl`
//! — under `$ROCM_CLI_TEST_HOST_ROOT` instead of `/` (see
//! `rocm_core::host_path`). [`SimulatedHost::plant`] writes such a directory, so
//! a scenario can describe the machine it needs (eight Instinct GPUs, a WSL2
//! distribution with ROCm passthrough, a box with no GPU) and get the same
//! answer on a GitHub-hosted runner, a GPU box, or a developer's WSL2 laptop.
//!
//! The probes that run programs instead of reading files are covered by
//! controlling `PATH`. [`SimulatedHost::plant`] returns a `PATH` made of two
//! directories: the `fake-host-tool` binary linked under the name of every
//! tool the simulated machine has (it answers from the canned outputs this
//! module writes under [`TOOL_OUTPUT_DIR`]), and a filtered view of the real
//! `PATH` with every name in [`HOST_TOOLS`] removed. So the real machine's
//! `lspci`, `rocminfo` or Windows interop can never answer for the simulated
//! one, and a tool the simulated machine lacks is genuinely absent rather than
//! present-but-failing.
//!
//! The layout follows what the kernel really exposes — notably,
//! `gfx_target_version` is a line inside each KFD node's `properties` file, not
//! a file of its own. Reproducing a layout the kernel does not have would let
//! the product pass here and fail on hardware.

use std::fmt::Write as _;
use std::io;
use std::path::{Path, PathBuf};

/// Directory under the root holding the canned tool outputs, which
/// `src/bin/fake-host-tool.rs` answers from.
pub const TOOL_OUTPUT_DIR: &str = ".fake-tools";

/// The environment variable that points the CLI at a simulated root.
///
/// Must match `rocm_core::hardware_root::TEST_HOST_ROOT_ENV`, which
/// `the_root_variable_is_the_one_the_cli_reads` checks. (`rocm-core` is only a
/// dev-dependency of this crate, so the library cannot re-export it.)
pub const TEST_HOST_ROOT_ENV: &str = "ROCM_CLI_TEST_HOST_ROOT";

/// The programs the CLI runs to learn about the machine's GPU, driver and
/// kernel.
///
/// None of them is reachable from a simulated machine's `PATH` except
/// through the stand-in, and only when the simulated machine has it. The
/// programs that describe the user and the package manager (`id`, `stat`,
/// `dpkg`, `rpm`) are not on this list and still answer for the runner; see
/// "Simulated and real GPU hardware" in `tests/e2e-cucumber/README.md`.
pub const HOST_TOOLS: &[&str] = &[
    "uname",
    "lsmod",
    "modinfo",
    "ldconfig",
    "lspci",
    "rocminfo",
    "rocm_agent_enumerator",
    "amd-smi",
    // OpenMPI's launcher: vLLM's dependency check wants it on PATH.
    "mpirun",
    // WSL interop: how a WSL2 distribution asks the Windows host about its
    // display adapter. On a real WSL2 machine these reach the real host.
    "powershell.exe",
    "powershell",
    "pwsh.exe",
    "cmd.exe",
    // Secure Boot state and the kernel log, which the diagnose catalog reads.
    "mokutil",
    "journalctl",
    "dmesg",
];

/// Tools whose canned answer is stored under the tool's bare name.
///
/// That answer is given whatever arguments the tool is run with.
/// `powershell.exe` is the only one: the CLI passes it a whole inventory
/// script, which no file can be named after. Every other tool answers only the
/// exact command line that was planted.
pub const ARGV_INDEPENDENT_TOOLS: &[&str] = &["powershell.exe"];

/// The canned-output file names `fake-host-tool` tries for `tool args...`.
///
/// In order: the exact command line, then — only for an
/// [`ARGV_INDEPENDENT_TOOLS`] entry — the bare tool name. The first entry is the
/// one a missing-answer message names.
#[must_use]
pub fn canned_output_names(tool: &str, args: &[String]) -> Vec<String> {
    let exact = std::iter::once(tool)
        .chain(args.iter().map(String::as_str))
        .collect::<Vec<_>>()
        .join(" ");
    let mut names = vec![exact];
    if !args.is_empty() && ARGV_INDEPENDENT_TOOLS.contains(&tool) {
        names.push(tool.to_owned());
    }
    names
}

/// `fake-host-tool`'s answer for `tool args...` from the canned outputs in
/// `outputs`.
///
/// The answer is the first of [`canned_output_names`] that was planted, or,
/// when none was, the message a shell gives for a missing command, naming the
/// whole command line. The stand-in prints the first on stdout and exits 0, or
/// the second on stderr and exits 127.
///
/// # Errors
///
/// The missing-command message, when nothing was planted for this command line.
pub fn canned_answer(outputs: &Path, tool: &str, args: &[String]) -> Result<Vec<u8>, String> {
    let names = canned_output_names(tool, args);
    names
        .iter()
        .find_map(|name| std::fs::read(outputs.join(name)).ok())
        .ok_or_else(|| {
            format!(
                "{tool}: command not found (fake-host-tool: the simulated machine has no canned \
                 answer for `{}`; plant one in simulated_host.rs if the CLI now runs it)",
                names[0]
            )
        })
}

/// One AMD GPU, as the PCI bus and the kernel's KFD topology describe it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimulatedGpu {
    /// KFD's packed `gfx_target_version` (major·10000 + minor·100 + stepping):
    /// `90402` is gfx942.
    pub gfx_target_version: u32,
    /// PCI device id, e.g. `0x74a1` for MI300X.
    pub device_id: u16,
    /// The `lspci -nn` class, e.g. `Processing accelerators [1200]`.
    pub pci_class: &'static str,
    /// The `lspci` marketing name between the vendor and the `[vendor:device]`.
    pub pci_name: &'static str,
    /// The adapter name the Windows host reports for it, which the CLI reads
    /// a gfx target from on WSL.
    pub windows_name: &'static str,
    /// KFD's `location_id`: the kernel's `(bus << 8) | devfn`.
    pub location_id: u32,
}

impl SimulatedGpu {
    /// An AMD Instinct MI300X on PCI bus `bus` (gfx942, a data-center part).
    #[must_use]
    pub const fn mi300x(bus: u8) -> Self {
        Self {
            gfx_target_version: 90402,
            device_id: 0x74a1,
            pci_class: "Processing accelerators [1200]",
            pci_name: "Aqua Vanjaram [Instinct MI300X]",
            windows_name: "AMD Instinct MI300X",
            location_id: (bus as u32) << 8,
        }
    }

    /// The integrated GPU of a Strix Halo APU (gfx1151).
    #[must_use]
    pub const fn strix_halo() -> Self {
        Self {
            gfx_target_version: 110_501,
            device_id: 0x1586,
            pci_class: "Display controller [0380]",
            pci_name: "Strix Halo [Radeon Graphics / Radeon 8050S / 8060S Graphics]",
            windows_name: "AMD Radeon(TM) 8060S Graphics",
            location_id: 0xc5 << 8,
        }
    }

    /// The gfx target the CLI should derive from this GPU, e.g. `gfx942`.
    ///
    /// Minor and stepping are single hex digits, as in the product's
    /// `gfx_target_from_gc_version`: KFD's `90010` is `gfx90a`, not `gfx9010`.
    #[must_use]
    pub fn gfx_target(&self) -> String {
        let v = self.gfx_target_version;
        format!("gfx{}{:x}{:x}", v / 10_000, (v / 100) % 100, v % 100)
    }

    /// The PCI address `lspci -D` prints for this GPU, e.g. `0000:11:00.0`.
    #[must_use]
    pub fn pci_address(&self) -> String {
        let bus = (self.location_id >> 8) & 0xff;
        let device = (self.location_id >> 3) & 0x1f;
        let function = self.location_id & 0x7;
        format!("0000:{bus:02x}:{device:02x}.{function}")
    }
}

/// How the GPUs reach the Linux distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    /// Native Linux with the amdgpu driver loaded (planted as the DKMS module's
    /// `/sys/module/amdgpu/version`): `/dev/kfd`, a KFD topology, DRM cards.
    BareMetal,
    /// A WSL2 distribution reaching the GPU through `/dev/dxg` and the Windows
    /// host driver, with ROCDXG (the library and its linker-cache entry)
    /// installed, without which ROCm cannot reach the device.
    Wsl2,
}

/// A machine to simulate.
///
/// Built only through the constructors below, so a machine's platform and its
/// GPUs always agree (a WSL2 machine's Windows-side answers are those of the
/// Strix Halo it carries).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimulatedHost {
    platform: Platform,
    gpus: Vec<SimulatedGpu>,
}

/// A WSL2 kernel string; the CLI recognises WSL by `microsoft-standard-WSL2`.
const WSL2_KERNEL: &str = "6.6.87.2-microsoft-standard-WSL2";
/// A stock Ubuntu kernel.
const BARE_METAL_KERNEL: &str = "6.8.0-60-generic";

impl SimulatedHost {
    /// Native Linux with `count` MI300X accelerators.
    #[must_use]
    pub fn instinct_mi300x(count: u8) -> Self {
        // The buses of a real eight-GPU MI300X host, in KFD node order.
        const BUSES: [u8; 8] = [0x11, 0x2f, 0x46, 0x5d, 0x8b, 0xaa, 0xc2, 0xda];
        assert!(
            (1..=8).contains(&count),
            "an MI300X host has one to eight GPUs, not {count}"
        );
        Self {
            platform: Platform::BareMetal,
            gpus: BUSES[..usize::from(count)]
                .iter()
                .map(|bus| SimulatedGpu::mi300x(*bus))
                .collect(),
        }
    }

    /// Native Linux with no AMD GPU at all.
    #[must_use]
    pub const fn bare_metal_without_gpu() -> Self {
        Self {
            platform: Platform::BareMetal,
            gpus: Vec::new(),
        }
    }

    /// A WSL2 distribution on a Strix Halo machine, with ROCm passthrough ready.
    #[must_use]
    pub fn wsl2_strix_halo() -> Self {
        Self {
            platform: Platform::Wsl2,
            gpus: vec![SimulatedGpu::strix_halo()],
        }
    }

    /// How the GPUs reach the distribution.
    #[must_use]
    pub const fn platform(&self) -> Platform {
        self.platform
    }

    /// The GPUs, in KFD node order.
    #[must_use]
    pub fn gpus(&self) -> &[SimulatedGpu] {
        &self.gpus
    }

    /// The gfx target of the first GPU, which is what the CLI reports as the
    /// host's target.
    #[must_use]
    pub fn gfx_target(&self) -> Option<String> {
        self.gpus.first().map(SimulatedGpu::gfx_target)
    }

    /// Write the simulated machine under `root`, and return the `PATH` its
    /// commands must run with: `tool` (the built `fake-host-tool`) linked under
    /// the name of every tool this machine has, then `real_path` with every
    /// [`HOST_TOOLS`] name filtered out (see the module docs).
    ///
    /// # Errors
    ///
    /// Any filesystem error while writing the tree.
    pub fn plant(
        &self,
        root: &Path,
        tool: &Path,
        real_path: &std::ffi::OsStr,
    ) -> io::Result<Vec<PathBuf>> {
        let wsl = self.platform == Platform::Wsl2;
        let kernel = if wsl { WSL2_KERNEL } else { BARE_METAL_KERNEL };

        write(
            root,
            "etc/os-release",
            "PRETTY_NAME=\"Ubuntu 24.04.2 LTS\"\nNAME=\"Ubuntu\"\nVERSION_ID=\"24.04\"\n\
             VERSION_CODENAME=noble\nID=ubuntu\nID_LIKE=debian\n",
        )?;
        write(
            root,
            "proc/version",
            &format!("Linux version {kernel} (buildd@simulated) (gcc 13.3.0) #1 SMP\n"),
        )?;
        write(
            root,
            "proc/cmdline",
            &format!("BOOT_IMAGE=/boot/vmlinuz-{kernel} root=/dev/sda1 ro quiet\n"),
        )?;
        write(
            root,
            "proc/cpuinfo",
            "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD EPYC 9654 96-Core Processor\n",
        )?;
        write(root, "proc/meminfo", "MemTotal:       131072000 kB\n")?;

        let tools = root.join(TOOL_OUTPUT_DIR);
        std::fs::create_dir_all(&tools)?;
        std::fs::write(tools.join("uname"), "Linux\n")?;
        std::fs::write(tools.join("uname -s"), "Linux\n")?;
        std::fs::write(tools.join("uname -r"), format!("{kernel}\n"))?;
        std::fs::write(tools.join("uname -v"), "#1 SMP PREEMPT_DYNAMIC\n")?;
        std::fs::write(tools.join("uname -m"), "x86_64\n")?;
        std::fs::write(tools.join("ldconfig -p"), self.ldconfig_cache())?;
        std::fs::write(tools.join("lspci -nn -D"), self.lspci())?;
        std::fs::write(tools.join("mpirun"), "mpirun (Open MPI) 4.1.6\n")?;

        match self.platform {
            Platform::BareMetal => self.plant_bare_metal(root)?,
            Platform::Wsl2 => plant_wsl2(root, &self.gpus)?,
        }
        let stand_ins = link_stand_ins(&tools, tool)?;
        let filtered = filter_real_path(&tools.join("host-path"), real_path)?;
        Ok(vec![stand_ins, filtered])
    }

    fn plant_bare_metal(&self, root: &Path) -> io::Result<()> {
        let mut modules = String::new();
        // The KFD topology exists only where amdgpu brought kfd up, so a machine
        // without a GPU has none: the CLI reads `/sys/class/kfd/kfd` alone as the
        // driver being present. Where it exists, node 0 is always the CPU and
        // reports a `gfx_target_version` of 0.
        if !self.gpus.is_empty() {
            write(
                root,
                "sys/class/kfd/kfd/topology/nodes/0/properties",
                "cpu_cores_count 96\nsimd_count 0\nmem_banks_count 1\ngfx_target_version 0\n\
                 vendor_id 0\ndevice_id 0\nlocation_id 0\ndomain 0\ndrm_render_minor 0\n",
            )?;
            write(root, "sys/class/kfd/kfd/topology/nodes/0/gpu_id", "0\n")?;
            write(root, "dev/kfd", "")?;
            write(root, "sys/module/amdgpu/version", "6.12.12\n")?;
            modules.push_str("amdgpu 19943424 0 - Live 0x0000000000000000\n");
        }
        for (index, gpu) in self.gpus.iter().enumerate() {
            let node = index + 1;
            let render_minor = 128 + index;
            write(
                root,
                &format!("sys/class/kfd/kfd/topology/nodes/{node}/properties"),
                &format!(
                    "cpu_cores_count 0\nsimd_count 1216\nmem_banks_count 1\n\
                     gfx_target_version {}\nvendor_id 4098\ndevice_id {}\nlocation_id {}\n\
                     domain 0\ndrm_render_minor {render_minor}\n",
                    gpu.gfx_target_version, gpu.device_id, gpu.location_id
                ),
            )?;
            write(
                root,
                &format!("sys/class/kfd/kfd/topology/nodes/{node}/gpu_id"),
                &format!("{}\n", 10_000 + node),
            )?;
            let card = format!("sys/class/drm/card{index}/device");
            write(root, &format!("{card}/vendor"), "0x1002\n")?;
            write(
                root,
                &format!("{card}/device"),
                &format!("0x{:04x}\n", gpu.device_id),
            )?;
            write(root, &format!("dev/dri/card{index}"), "")?;
            write(root, &format!("dev/dri/renderD{render_minor}"), "")?;
        }
        write(root, "proc/modules", &modules)
    }

    /// `ldconfig -p`: the system libraries a prepared machine has, plus ROCDXG
    /// on a WSL2 host whose passthrough is ready.
    fn ldconfig_cache(&self) -> String {
        // Every simulated machine is a prepared one: the system libraries vLLM
        // and PyTorch's ROCm wheels need (OpenMPI, libatomic, libnuma) are
        // installed, as the CLI's own dependency checks would have left them.
        let mut libraries = vec![
            ("libc.so.6", "/lib/x86_64-linux-gnu/libc.so.6"),
            ("libmpi.so.40", "/usr/lib/x86_64-linux-gnu/libmpi.so.40"),
            ("libatomic.so.1", "/lib/x86_64-linux-gnu/libatomic.so.1"),
            ("libnuma.so.1", "/lib/x86_64-linux-gnu/libnuma.so.1"),
        ];
        if self.platform == Platform::Wsl2 {
            libraries.push(("librocdxg.so", "/opt/rocm/lib/librocdxg.so"));
        }
        // The header counts the entries listed below it, as the real one does.
        let mut text = format!(
            "{} libs found in cache `/etc/ld.so.cache'\n",
            libraries.len()
        );
        for (soname, path) in libraries {
            let _ = writeln!(text, "\t{soname} (libc6,x86-64) => {path}");
        }
        text
    }

    /// `lspci -nn -D`: every GPU the PCI bus carries, as the stand-in prints
    /// it. WSL2 has no PCI view of the GPU at all — the device is reached
    /// through `/dev/dxg`.
    #[must_use]
    pub fn lspci(&self) -> String {
        if self.platform == Platform::Wsl2 {
            return String::new();
        }
        let mut text = String::from(
            "0000:00:00.0 Host bridge [0600]: Advanced Micro Devices, Inc. [AMD] Device [1022:14a4]\n",
        );
        for gpu in &self.gpus {
            let _ = writeln!(
                text,
                "{} {}: Advanced Micro Devices, Inc. [AMD/ATI] {} [1002:{:04x}]",
                gpu.pci_address(),
                gpu.pci_class,
                gpu.pci_name,
                gpu.device_id
            );
        }
        text
    }
}

fn plant_wsl2(root: &Path, gpus: &[SimulatedGpu]) -> io::Result<()> {
    write(
        root,
        &format!("{TOOL_OUTPUT_DIR}/powershell.exe"),
        &windows_gpu_inventory(gpus),
    )?;
    write(root, "dev/dxg", "")?;
    write(root, "usr/lib/wsl/lib/libdxcore.so", "")?;
    write(root, "proc/modules", "")?;
    write(root, "opt/rocm/lib/librocdxg.so", "")?;
    write(root, "opt/rocm/share/rocdxg/dids.conf", "")
}

/// What the CLI's video-controller inventory query prints on the Windows host
/// for `gpus`: one tab-separated `GPU` line per AMD display adapter, with the
/// simulated GPU's own name and PCI device id.
fn windows_gpu_inventory(gpus: &[SimulatedGpu]) -> String {
    let mut text = String::new();
    for gpu in gpus {
        let _ = writeln!(
            text,
            "GPU\t{}\t32.0.21025.10016\t\
             PCI\\VEN_1002&DEV_{:04X}&SUBSYS_1F111043&REV_C1\\4&1A2B3C4D&0&0041",
            gpu.windows_name, gpu.device_id
        );
    }
    text
}

/// Write `contents` to `root/relative`, creating parent directories.
fn write(root: &Path, relative: &str, contents: &str) -> io::Result<()> {
    let path = root.join(relative);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, contents)
}

/// Link `tool` into `<tools>/bin` under the name of every [`HOST_TOOLS`] entry
/// that has canned output under `tools` — the tools this machine has.
fn link_stand_ins(tools: &Path, tool: &Path) -> io::Result<PathBuf> {
    let bin = tools.join("bin");
    std::fs::create_dir_all(&bin)?;
    let mut present: Vec<String> = std::fs::read_dir(tools)?
        .flatten()
        .filter(|entry| entry.path().is_file())
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            let program = name.split(' ').next()?.to_owned();
            HOST_TOOLS.contains(&program.as_str()).then_some(program)
        })
        .collect();
    present.sort();
    present.dedup();
    for name in present {
        link(tool, &bin.join(name))?;
    }
    Ok(bin)
}

/// Fill `dir` with links to every executable reachable through `real_path`
/// (the first of each name, as a `PATH` lookup would find it) except the
/// [`HOST_TOOLS`]. WSL's `/mnt/<drive>` entries are left out entirely: they lead
/// to the real Windows host, which no simulated machine can reach.
fn filter_real_path(dir: &Path, real_path: &std::ffi::OsStr) -> io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let mut seen = std::collections::HashSet::new();
    for entry_dir in std::env::split_paths(real_path) {
        if !keep_path_dir(&entry_dir) {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&entry_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if HOST_TOOLS.contains(&name.as_str()) || !is_executable(&entry.path()) {
                continue;
            }
            if seen.insert(name.clone()) {
                link(&entry.path(), &dir.join(&name))?;
            }
        }
    }
    Ok(dir.to_path_buf())
}

/// Whether a real `PATH` entry may serve a simulated machine: only an absolute
/// directory (a relative one would resolve against wherever the CLI runs), and
/// never one under WSL's `/mnt`, whose drives lead to the real Windows host.
fn keep_path_dir(dir: &Path) -> bool {
    dir.is_absolute() && !dir.starts_with("/mnt")
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::metadata(path)
        .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

fn link(target: &Path, link: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link)
    }
    // A simulated host is a Linux host; elsewhere a copy keeps the build
    // honest without pretending the scenario can run there.
    #[cfg(not(unix))]
    {
        std::fs::copy(target, link).map(|_| ())
    }
}

/// The KFD topology nodes directory, relative to a root.
const KFD_NODES: &str = "sys/class/kfd/kfd/topology/nodes";

/// The `key value` pairs of a KFD node's `properties` file.
fn kfd_properties(node: &Path) -> Option<Vec<(String, String)>> {
    let text = std::fs::read_to_string(node.join("properties")).ok()?;
    Some(
        text.lines()
            .filter_map(|line| {
                let (key, value) = line.split_once(' ')?;
                Some((key.to_owned(), value.trim().to_owned()))
            })
            .collect(),
    )
}

fn property<'a>(properties: &'a [(String, String)], key: &str) -> Option<&'a str> {
    properties
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

/// Whether a KFD property is a non-zero number, read the way the CLI reads it
/// (as an integer), so a `00` or padded value is not mistaken for a GPU.
fn is_nonzero(value: Option<&str>) -> bool {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .is_some_and(|v| v != 0)
}

/// Every way the bare-metal layout under `simulated` departs from the real
/// kernel's under `real` (normally `/`), as human-readable lines; empty when
/// they agree.
///
/// A simulated machine is only worth trusting while it is laid out the way the
/// kernel lays out the real one. If a kernel moves a property, a scenario on the
/// simulated machine keeps passing while the product fails on hardware — the
/// exact shape of the bug where `gfx_target_version` was read from a file no
/// kernel has. This is the check that notices: run on a real GPU host, it holds
/// the planted layout against the live `/dev` and `/sys` — the device nodes and
/// module directory, which KFD properties each GPU node states, its `gpu_id`
/// and render node, the CPU node's target, and the DRM cards' vendor and device
/// files. It does not compare property values, `/proc` or canned tool output;
/// [`lspci_drift`] covers the `lspci` line shape.
#[must_use]
pub fn bare_metal_layout_drift(real: &Path, simulated: &Path) -> Vec<String> {
    let mut drift = Vec::new();
    for device in ["dev/kfd", "sys/module/amdgpu"] {
        if simulated.join(device).exists() && !real.join(device).exists() {
            drift.push(format!(
                "the simulated machine has /{device}; this kernel does not"
            ));
        }
    }

    let gpu_nodes = |root: &Path| -> Vec<(PathBuf, Vec<(String, String)>)> {
        let Ok(entries) = std::fs::read_dir(root.join(KFD_NODES)) else {
            return Vec::new();
        };
        entries
            .flatten()
            .filter_map(|entry| Some((entry.path(), kfd_properties(&entry.path())?)))
            .filter(|(_, props)| is_nonzero(property(props, "gfx_target_version")))
            .collect::<Vec<_>>()
    };
    // `read_dir` order is the filesystem's, so sort before choosing the
    // simulated node every real one is compared with. Numerically, as the
    // product's `natural_node_order` does: node 10 comes after node 9.
    let sorted = |mut nodes: Vec<(PathBuf, Vec<(String, String)>)>| {
        nodes.sort_by_key(|(path, _)| node_order(path));
        nodes
    };
    let real_gpus = sorted(gpu_nodes(real));
    let simulated_gpus = sorted(gpu_nodes(simulated));
    if real_gpus.is_empty() {
        drift.push(format!(
            "no KFD GPU node on this kernel states gfx_target_version in its properties \
             file under /{KFD_NODES}, which is where the simulated machine puts it"
        ));
    }
    // Compared property by property against the simulated GPU node when there
    // is one; the CPU-node and DRM-card checks below hold whatever was planted.
    let simulated_props = simulated_gpus
        .first()
        .map_or(&[][..], |(_, props)| props.as_slice());
    for (node, real_props) in &real_gpus {
        let name = node.file_name().unwrap_or_default().to_string_lossy();
        for (key, _) in simulated_props {
            if property(real_props, key).is_none() {
                drift.push(format!(
                    "KFD node {name} has no `{key}` property, which the simulated machine states"
                ));
            }
        }
        if !node.join("gpu_id").is_file() {
            drift.push(format!("KFD node {name} has no gpu_id file"));
        }
        if let Some(minor) = property(real_props, "drm_render_minor")
            && !real.join(format!("dev/dri/renderD{minor}")).exists()
        {
            drift.push(format!(
                "KFD node {name} names render minor {minor}, but /dev/dri/renderD{minor} \
                 does not exist"
            ));
        }
    }
    // The simulated CPU node, like a real one, reports a target of 0.
    let cpu_nodes_with_target = std::fs::read_dir(real.join(KFD_NODES))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| kfd_properties(&entry.path()))
        .filter(|props| is_nonzero(property(props, "cpu_cores_count")))
        .filter(|props| is_nonzero(property(props, "gfx_target_version")))
        .count();
    if cpu_nodes_with_target > 0 {
        drift.push(format!(
            "{cpu_nodes_with_target} CPU KFD node(s) report a non-zero gfx_target_version"
        ));
    }

    // Each AMD DRM card exposes the files the simulated one does.
    let amd_cards: Vec<PathBuf> = std::fs::read_dir(real.join("sys/class/drm"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|card| {
            card.file_name().is_some_and(|name| {
                let name = name.to_string_lossy();
                name.starts_with("card") && !name.contains('-')
            }) && std::fs::read_to_string(card.join("device/vendor"))
                .is_ok_and(|vendor| vendor.trim() == "0x1002")
        })
        .collect();
    if amd_cards.is_empty() {
        drift.push("no DRM card under /sys/class/drm reports vendor 0x1002".to_owned());
    }
    for card in &amd_cards {
        let device = std::fs::read_to_string(card.join("device/device")).unwrap_or_default();
        if !device.trim().starts_with("0x") || device.trim().len() != 6 {
            drift.push(format!(
                "{} has device id {:?}, not the 0xNNNN form the simulated machine writes",
                card.display(),
                device.trim()
            ));
        }
    }
    drift
}

/// A KFD node directory's sort key: its number, then its name, so `10` sorts
/// after `9` and a name with no number sorts last.
fn node_order(node: &Path) -> (u64, String) {
    let name = node.file_name().unwrap_or_default().to_string_lossy();
    (name.parse().unwrap_or(u64::MAX), name.into_owned())
}

/// Every way this WSL2 distribution under `real` (normally `/`) departs from
/// what the simulated WSL machine assumes, as human-readable lines.
///
/// The CLI recognises WSL2 by `/dev/dxg` and a `microsoft-standard-WSL2` kernel
/// string, and finds the host runtime through `/usr/lib/wsl/lib/libdxcore.so`;
/// those are the facts the simulated machine plants.
#[must_use]
pub fn wsl_layout_drift(real: &Path) -> Vec<String> {
    let mut drift = Vec::new();
    for path in ["dev/dxg", "usr/lib/wsl/lib/libdxcore.so"] {
        if !real.join(path).exists() {
            drift.push(format!(
                "the simulated WSL machine has /{path}; this one does not"
            ));
        }
    }
    let version = std::fs::read_to_string(real.join("proc/version")).unwrap_or_default();
    if !version.contains("microsoft-standard-WSL2") {
        drift.push(format!(
            "/proc/version does not carry the microsoft-standard-WSL2 kernel string the \
             simulated machine uses: {}",
            version.trim()
        ));
    }
    drift
}

/// Every way an `lspci -nn -D` listing departs from the line shape the
/// simulated machine's stand-in prints for an AMD GPU, as human-readable lines.
///
/// The product parses these lines for the PCI address and marketing name; a
/// stand-in that prints a shape the real tool does not would let the simulated
/// scenarios pass on a parse the product never gets to do on hardware.
#[must_use]
pub fn lspci_drift(real_listing: &str) -> Vec<String> {
    let gpu_classes = [
        "VGA compatible controller",
        "3D controller",
        "Display controller",
        "Processing accelerators",
    ];
    let amd_gpus: Vec<&str> = real_listing
        .lines()
        .filter(|line| line.contains("[1002:") && gpu_classes.iter().any(|c| line.contains(c)))
        .collect();
    if amd_gpus.is_empty() {
        return vec!["lspci -nn -D lists no AMD GPU".to_owned()];
    }
    amd_gpus
        .into_iter()
        .filter(|line| !matches_simulated_lspci_line(line))
        .map(|line| format!("lspci line not in the simulated shape: {line}"))
        .collect()
}

/// `DDDD:BB:DD.F <class> [cccc]: <vendor> <name> [1002:dddd]...` — the shape
/// [`SimulatedHost::lspci`] prints.
fn matches_simulated_lspci_line(line: &str) -> bool {
    let Some((address, rest)) = line.split_once(' ') else {
        return false;
    };
    let address_ok = address.len() == 12
        && address.char_indices().all(|(i, c)| match i {
            4 | 7 => c == ':',
            10 => c == '.',
            _ => c.is_ascii_hexdigit(),
        });
    let class_ok = rest.split_once("]: ").is_some_and(|(class, _)| {
        class
            .rsplit_once(" [")
            .is_some_and(|(_, code)| code.len() == 4)
    });
    let id_ok = rest.find("[1002:").is_some_and(|i| {
        rest[i + 6..].get(..5).is_some_and(|tail| {
            tail.ends_with(']') && tail[..4].chars().all(|c| c.is_ascii_hexdigit())
        })
    });
    address_ok && class_ok && id_ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mi300x_decodes_to_gfx942_at_the_lspci_address() {
        let gpu = SimulatedGpu::mi300x(0x11);
        assert_eq!(gpu.gfx_target(), "gfx942");
        // KFD location_id 4352 is the address `lspci -D` prints for the first
        // GPU of a real eight-GPU MI300X host.
        assert_eq!(gpu.location_id, 4352);
        assert_eq!(gpu.pci_address(), "0000:11:00.0");
    }

    #[test]
    fn strix_halo_decodes_to_gfx1151() {
        assert_eq!(SimulatedGpu::strix_halo().gfx_target(), "gfx1151");
    }

    /// Minor and stepping are hex digits, as the product renders them: decimal
    /// agrees only below ten, so an MI210's `90010` would read `gfx9010`.
    #[test]
    fn components_above_nine_decode_as_hex_digits() {
        let gpu = SimulatedGpu {
            gfx_target_version: 90_010,
            ..SimulatedGpu::mi300x(0x11)
        };
        assert_eq!(gpu.gfx_target(), "gfx90a");
        let gpu = SimulatedGpu {
            gfx_target_version: 101_000,
            ..SimulatedGpu::mi300x(0x11)
        };
        assert_eq!(gpu.gfx_target(), "gfx10a0");
    }

    /// The CLI reads the simulated root from `rocm_core`'s constant; a second
    /// literal here would let the two drift apart with nothing to notice.
    #[test]
    fn the_root_variable_is_the_one_the_cli_reads() {
        assert_eq!(
            TEST_HOST_ROOT_ENV,
            rocm_core::hardware_root::TEST_HOST_ROOT_ENV
        );
    }

    fn planted(host: &SimulatedHost) -> tempfile::TempDir {
        let root = tempfile::tempdir().expect("tempdir");
        let tool = root.path().join("tool");
        std::fs::write(&tool, "").expect("tool");
        host.plant(root.path(), &tool, std::ffi::OsStr::new(""))
            .expect("plant");
        root
    }

    /// The kernel puts `gfx_target_version` inside `properties`; a standalone
    /// file is a layout no kernel has, and the product used to read only that.
    #[test]
    fn the_kfd_target_lives_inside_each_node_properties_file() {
        let root = planted(&SimulatedHost::instinct_mi300x(2));
        let nodes = root.path().join("sys/class/kfd/kfd/topology/nodes");
        for node in ["0", "1", "2"] {
            assert!(!nodes.join(node).join("gfx_target_version").exists());
        }
        let gpu = std::fs::read_to_string(nodes.join("2/properties")).expect("node 2");
        assert!(
            gpu.lines().any(|line| line == "gfx_target_version 90402"),
            "{gpu}"
        );
        let cpu = std::fs::read_to_string(nodes.join("0/properties")).expect("node 0");
        assert!(
            cpu.lines().any(|line| line == "gfx_target_version 0"),
            "{cpu}"
        );
    }

    #[test]
    fn a_bare_metal_gpu_host_has_kfd_and_no_wsl_device() {
        let root = planted(&SimulatedHost::instinct_mi300x(1));
        assert!(root.path().join("dev/kfd").exists());
        assert!(root.path().join("dev/dri/renderD128").exists());
        assert!(!root.path().join("dev/dxg").exists());
        let version = std::fs::read_to_string(root.path().join("proc/version")).expect("version");
        assert!(!version.to_lowercase().contains("microsoft"), "{version}");
    }

    #[test]
    fn a_host_without_a_gpu_has_no_kfd() {
        let root = planted(&SimulatedHost::bare_metal_without_gpu());
        assert!(!root.path().join("dev/kfd").exists());
        // Not even the CPU node: the CLI reads the topology directory alone as
        // the kfd driver being present.
        assert!(!root.path().join("sys/class/kfd/kfd").exists());
    }

    #[test]
    fn a_wsl2_host_has_dxg_and_rocdxg_in_the_linker_cache() {
        let root = planted(&SimulatedHost::wsl2_strix_halo());
        assert!(root.path().join("dev/dxg").exists());
        assert!(root.path().join("usr/lib/wsl/lib/libdxcore.so").exists());
        assert!(!root.path().join("dev/kfd").exists());
        let cache = std::fs::read_to_string(root.path().join(TOOL_OUTPUT_DIR).join("ldconfig -p"))
            .expect("ldconfig");
        assert!(cache.contains("librocdxg.so"), "{cache}");
    }

    /// The `ldconfig -p` header states how many entries follow it, as the real
    /// cache listing does, on every platform the fixture plants.
    #[test]
    fn the_linker_cache_header_counts_the_libraries_it_lists() {
        for host in [
            SimulatedHost::instinct_mi300x(1),
            SimulatedHost::bare_metal_without_gpu(),
            SimulatedHost::wsl2_strix_halo(),
        ] {
            let cache = host.ldconfig_cache();
            let (header, entries) = cache.split_once('\n').expect("a header line");
            let listed = entries.lines().count();
            assert_eq!(
                header,
                format!("{listed} libs found in cache `/etc/ld.so.cache'"),
                "{host:?}:\n{cache}"
            );
        }
    }

    /// A stand-in only answers the command line it was planted for: `lspci`
    /// with flags the fixture never wrote must not get the `-nn -D` listing.
    /// Only an argv-independent tool falls back to its bare name.
    #[test]
    fn a_stand_in_answers_only_the_command_line_it_was_planted_for() {
        let args = |list: &[&str]| list.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>();
        assert_eq!(
            canned_output_names("lspci", &args(&["-nn", "-D"])),
            ["lspci -nn -D"]
        );
        assert_eq!(canned_output_names("lspci", &args(&["-D"])), ["lspci -D"]);
        assert_eq!(canned_output_names("uname", &args(&["-n"])), ["uname -n"]);
        assert_eq!(canned_output_names("mpirun", &[]), ["mpirun"]);
        assert_eq!(
            canned_output_names("powershell.exe", &args(&["-NoLogo", "-Command", "Get-X"])),
            ["powershell.exe -NoLogo -Command Get-X", "powershell.exe"]
        );
    }

    /// Only the tools the simulated machine has are on its `PATH`; the real
    /// machine's hardware tools are filtered out, and everything else it has
    /// stays reachable.
    #[cfg(unix)]
    #[test]
    fn the_path_carries_the_machines_tools_and_hides_the_real_ones() {
        use std::os::unix::fs::PermissionsExt as _;
        let real = tempfile::tempdir().expect("real dir");
        for name in ["lspci", "rocminfo", "powershell.exe", "sh", "tar"] {
            let path = real.path().join(name);
            std::fs::write(&path, "").expect("tool");
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        }
        let root = tempfile::tempdir().expect("root");
        let tool = root.path().join("tool");
        std::fs::write(&tool, "").expect("tool");
        let path = SimulatedHost::instinct_mi300x(1)
            .plant(root.path(), &tool, real.path().as_os_str())
            .expect("plant");
        let on_path = |name: &str| path.iter().find(|dir| dir.join(name).exists());

        // Stand-ins the machine has, answering from canned output.
        for name in ["uname", "ldconfig", "lspci", "mpirun"] {
            assert_eq!(on_path(name), Some(&path[0]), "{name}");
        }
        // Tools the machine does not have are absent, not present-but-failing,
        // and the real machine's copies stay hidden.
        for name in ["rocminfo", "amd-smi", "powershell.exe", "journalctl"] {
            assert_eq!(on_path(name), None, "{name}");
        }
        // The rest of the real machine is still there.
        for name in ["sh", "tar"] {
            assert_eq!(on_path(name), Some(&path[1]), "{name}");
        }
    }

    #[test]
    fn a_wsl2_machine_answers_the_windows_host_query() {
        let host = SimulatedHost::wsl2_strix_halo();
        let root = planted(&host);
        let outputs = root.path().join(TOOL_OUTPUT_DIR);
        assert!(
            outputs
                .join("bin/powershell.exe")
                .symlink_metadata()
                .is_ok()
        );
        assert!(outputs.join("bin/lspci").symlink_metadata().is_ok());
        // Whatever inventory script the CLI sends, the answer names the
        // simulated GPU's own PCI device, one `GPU` line per adapter.
        let script = [
            "-NoProfile".to_owned(),
            "-Command".to_owned(),
            "...".to_owned(),
        ];
        let answer =
            String::from_utf8(canned_answer(&outputs, "powershell.exe", &script).unwrap()).unwrap();
        let lines: Vec<&str> = answer.lines().collect();
        assert_eq!(lines.len(), host.gpus().len(), "{answer}");
        let gpu = &host.gpus()[0];
        let device = format!("VEN_1002&DEV_{:04X}&", gpu.device_id);
        assert!(
            lines[0].starts_with(&format!("GPU\t{}\t", gpu.windows_name)),
            "{answer}"
        );
        assert!(lines[0].contains(&device), "{answer}");
    }

    /// One line per GPU, each naming that GPU's own adapter and device id, the
    /// id in the upper-case hex Windows prints.
    #[test]
    fn the_windows_inventory_names_each_simulated_gpu() {
        let gpus = [SimulatedGpu::strix_halo(), SimulatedGpu::mi300x(0x11)];
        let inventory = windows_gpu_inventory(&gpus);
        let lines: Vec<&str> = inventory.lines().collect();
        assert_eq!(lines.len(), 2, "{inventory}");
        assert!(
            lines[0].starts_with("GPU\tAMD Radeon(TM) 8060S Graphics\t"),
            "{inventory}"
        );
        assert!(lines[0].contains("VEN_1002&DEV_1586&"), "{inventory}");
        assert!(
            lines[1].starts_with("GPU\tAMD Instinct MI300X\t"),
            "{inventory}"
        );
        assert!(lines[1].contains("VEN_1002&DEV_74A1&"), "{inventory}");
    }

    /// The stand-in answers only the command line it was planted for: the CLI
    /// running `lspci` with other flags gets a missing command naming the whole
    /// line, not the canned text for the old flags. `powershell.exe` is the one
    /// tool answered whatever its arguments.
    #[test]
    fn the_stand_in_refuses_a_command_line_nobody_planted() {
        let root = planted(&SimulatedHost::wsl2_strix_halo());
        let outputs = root.path().join(TOOL_OUTPUT_DIR);
        let args = |line: &str| line.split(' ').map(str::to_owned).collect::<Vec<_>>();
        assert!(canned_answer(&outputs, "lspci", &args("-nn -D")).is_ok());
        let err = canned_answer(&outputs, "lspci", &args("-nn")).unwrap_err();
        assert!(err.starts_with("lspci: command not found"), "{err}");
        assert!(err.contains("`lspci -nn`"), "{err}");
        assert!(canned_answer(&outputs, "uname", &args("-n")).is_err());
        assert!(canned_answer(&outputs, "rocminfo", &[]).is_err());
        assert!(canned_answer(&outputs, "powershell.exe", &args("-Command x")).is_ok());
    }

    /// Unix only: a simulated machine is a Linux host, and on Windows a
    /// drive-less `/usr/bin` is not an absolute path at all.
    #[cfg(unix)]
    #[test]
    fn only_absolute_path_entries_outside_mnt_reach_a_simulated_machine() {
        assert!(keep_path_dir(Path::new("/usr/bin")));
        assert!(keep_path_dir(Path::new("/mntx/bin")));
        assert!(!keep_path_dir(Path::new("/mnt/c/Windows/System32")));
        assert!(!keep_path_dir(Path::new("/mnt")));
        assert!(!keep_path_dir(Path::new("bin")));
        assert!(!keep_path_dir(Path::new("./node_modules/.bin")));
    }

    /// The filtered view of the real `PATH` keeps the first executable of each
    /// name, as a lookup would find it, and leaves out non-executables.
    #[cfg(unix)]
    #[test]
    fn the_filtered_path_keeps_the_first_executable_of_each_name() {
        use std::os::unix::fs::PermissionsExt as _;
        let make = |dir: &Path, name: &str, mode: u32| {
            let path = dir.join(name);
            std::fs::write(&path, "").expect("file");
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).expect("chmod");
        };
        let first = tempfile::tempdir().expect("first");
        let second = tempfile::tempdir().expect("second");
        make(first.path(), "tar", 0o755);
        make(first.path(), "notes.txt", 0o644);
        make(second.path(), "tar", 0o755);
        make(second.path(), "sh", 0o755);
        let out = tempfile::tempdir().expect("out");
        let real_path = std::env::join_paths([first.path(), second.path()]).expect("join");
        let dir = filter_real_path(&out.path().join("view"), &real_path).expect("filter");
        assert_eq!(
            std::fs::read_link(dir.join("tar")).expect("tar"),
            first.path().join("tar")
        );
        assert_eq!(
            std::fs::read_link(dir.join("sh")).expect("sh"),
            second.path().join("sh")
        );
        assert!(dir.join("notes.txt").symlink_metadata().is_err());
    }
}

#[cfg(test)]
mod drift_tests {
    use super::*;

    fn planted(host: &SimulatedHost) -> tempfile::TempDir {
        let root = tempfile::tempdir().expect("tempdir");
        let tool = root.path().join("tool");
        std::fs::write(&tool, "").expect("tool");
        host.plant(root.path(), &tool, std::ffi::OsStr::new(""))
            .expect("plant");
        root
    }

    #[test]
    fn a_simulated_machine_does_not_drift_from_itself() {
        let a = planted(&SimulatedHost::instinct_mi300x(2));
        let b = planted(&SimulatedHost::instinct_mi300x(1));
        assert_eq!(
            bare_metal_layout_drift(a.path(), b.path()),
            Vec::<String>::new()
        );
    }

    /// The bug this exists for: a kernel that stated the target somewhere other
    /// than `properties` must be reported, not silently matched.
    #[test]
    fn a_kernel_without_the_target_in_properties_is_drift() {
        let real = planted(&SimulatedHost::instinct_mi300x(1));
        let node = real.path().join(KFD_NODES).join("1");
        let props = std::fs::read_to_string(node.join("properties")).expect("props");
        std::fs::write(
            node.join("properties"),
            props
                .lines()
                .filter(|line| !line.starts_with("gfx_target_version"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("rewrite");
        std::fs::write(node.join("gfx_target_version"), "90402\n").expect("standalone");
        let simulated = planted(&SimulatedHost::instinct_mi300x(1));
        let drift = bare_metal_layout_drift(real.path(), simulated.path());
        assert!(
            drift.iter().any(|line| line.contains("gfx_target_version")),
            "{drift:#?}"
        );
    }

    /// Held against a simulated machine with no GPU, the checks that do not
    /// need a simulated GPU node to compare with still run: a real CPU node
    /// that reports a target, or no AMD DRM card at all, is drift either way.
    #[test]
    fn checks_without_a_simulated_gpu_node_still_run() {
        let real = planted(&SimulatedHost::instinct_mi300x(1));
        let cpu = real.path().join(KFD_NODES).join("0");
        let props = std::fs::read_to_string(cpu.join("properties")).expect("props");
        std::fs::write(
            cpu.join("properties"),
            props.replace("gfx_target_version 0", "gfx_target_version 90402"),
        )
        .expect("rewrite");
        std::fs::remove_dir_all(real.path().join("sys/class/drm")).expect("drop drm");
        let simulated = planted(&SimulatedHost::bare_metal_without_gpu());
        let drift = bare_metal_layout_drift(real.path(), simulated.path());
        assert!(
            drift.iter().any(|line| line.contains("CPU KFD node")),
            "{drift:#?}"
        );
        assert!(
            drift.iter().any(|line| line.contains("vendor 0x1002")),
            "{drift:#?}"
        );
    }

    #[test]
    fn a_missing_property_is_named() {
        let real = planted(&SimulatedHost::instinct_mi300x(1));
        let node = real.path().join(KFD_NODES).join("1");
        let props = std::fs::read_to_string(node.join("properties")).expect("props");
        std::fs::write(node.join("properties"), props.replace("location_id", "loc")).expect("w");
        let simulated = planted(&SimulatedHost::instinct_mi300x(1));
        let drift = bare_metal_layout_drift(real.path(), simulated.path());
        assert!(
            drift.iter().any(|line| line.contains("`location_id`")),
            "{drift:#?}"
        );
    }

    fn properties_of(root: &Path, node: &str) -> PathBuf {
        root.join(KFD_NODES).join(node).join("properties")
    }

    /// A simulated machine that plants `/dev/kfd` and the amdgpu module is
    /// drift on a kernel that has neither.
    #[test]
    fn a_kernel_without_the_kfd_device_or_the_amdgpu_module_is_drift() {
        let real = planted(&SimulatedHost::instinct_mi300x(1));
        std::fs::remove_file(real.path().join("dev/kfd")).expect("drop kfd");
        std::fs::remove_dir_all(real.path().join("sys/module/amdgpu")).expect("drop module");
        let simulated = planted(&SimulatedHost::instinct_mi300x(1));
        let drift = bare_metal_layout_drift(real.path(), simulated.path());
        assert!(drift.iter().any(|l| l.contains("/dev/kfd")), "{drift:#?}");
        assert!(
            drift.iter().any(|l| l.contains("/sys/module/amdgpu")),
            "{drift:#?}"
        );
    }

    #[test]
    fn a_gpu_node_without_a_gpu_id_file_is_drift() {
        let real = planted(&SimulatedHost::instinct_mi300x(1));
        std::fs::remove_file(real.path().join(KFD_NODES).join("1/gpu_id")).expect("drop");
        let simulated = planted(&SimulatedHost::instinct_mi300x(1));
        let drift = bare_metal_layout_drift(real.path(), simulated.path());
        assert_eq!(drift, ["KFD node 1 has no gpu_id file"], "{drift:#?}");
    }

    #[test]
    fn a_render_minor_with_no_render_node_is_drift() {
        let real = planted(&SimulatedHost::instinct_mi300x(1));
        std::fs::remove_file(real.path().join("dev/dri/renderD128")).expect("drop");
        let simulated = planted(&SimulatedHost::instinct_mi300x(1));
        let drift = bare_metal_layout_drift(real.path(), simulated.path());
        assert_eq!(drift.len(), 1, "{drift:#?}");
        assert!(drift[0].contains("render minor 128"), "{drift:#?}");
    }

    #[test]
    fn a_drm_device_id_not_in_the_0xnnnn_form_is_drift() {
        let real = planted(&SimulatedHost::instinct_mi300x(1));
        std::fs::write(
            real.path().join("sys/class/drm/card0/device/device"),
            "74a1\n",
        )
        .expect("rewrite");
        let simulated = planted(&SimulatedHost::instinct_mi300x(1));
        let drift = bare_metal_layout_drift(real.path(), simulated.path());
        assert_eq!(drift.len(), 1, "{drift:#?}");
        assert!(drift[0].contains("\"74a1\""), "{drift:#?}");
    }

    /// Every real node is compared with the lowest-numbered simulated GPU node,
    /// in numeric order: node 10 sorts after node 2, so a property only node 10
    /// states is never demanded of a real kernel.
    #[test]
    fn the_reference_node_is_the_lowest_numbered_one() {
        let real = planted(&SimulatedHost::instinct_mi300x(1));
        let simulated = planted(&SimulatedHost::instinct_mi300x(2));
        let nodes = simulated.path().join(KFD_NODES);
        std::fs::rename(nodes.join("1"), nodes.join("10")).expect("renumber");
        let extra = std::fs::read_to_string(properties_of(simulated.path(), "10")).expect("props")
            + "only_on_node_ten 1\n";
        std::fs::write(properties_of(simulated.path(), "10"), extra).expect("w");
        let drift = bare_metal_layout_drift(real.path(), simulated.path());
        assert_eq!(drift, Vec::<String>::new());
    }

    #[test]
    fn a_listing_with_no_amd_gpu_is_drift() {
        let listing = "0000:00:00.0 Host bridge [0600]: Advanced Micro Devices, Inc. [AMD] \
                       Device [1022:14a4]";
        assert_eq!(lspci_drift(listing), ["lspci -nn -D lists no AMD GPU"]);
    }

    #[test]
    fn a_planted_wsl_machine_does_not_drift_from_itself() {
        let real = planted(&SimulatedHost::wsl2_strix_halo());
        assert_eq!(wsl_layout_drift(real.path()), Vec::<String>::new());
    }

    #[test]
    fn a_wsl_machine_without_dxg_or_dxcore_is_drift() {
        let real = planted(&SimulatedHost::wsl2_strix_halo());
        std::fs::remove_file(real.path().join("dev/dxg")).expect("drop dxg");
        std::fs::remove_file(real.path().join("usr/lib/wsl/lib/libdxcore.so")).expect("drop");
        let drift = wsl_layout_drift(real.path());
        assert_eq!(drift.len(), 2, "{drift:#?}");
        assert!(drift[0].contains("/dev/dxg"), "{drift:#?}");
        assert!(drift[1].contains("libdxcore.so"), "{drift:#?}");
    }

    #[test]
    fn a_wsl_kernel_string_the_cli_does_not_recognise_is_drift() {
        let real = planted(&SimulatedHost::wsl2_strix_halo());
        std::fs::write(
            real.path().join("proc/version"),
            "Linux version 6.6.87.2-microsoft-WSL3 (gcc 13.3.0) #1 SMP\n",
        )
        .expect("rewrite");
        let drift = wsl_layout_drift(real.path());
        assert_eq!(drift.len(), 1, "{drift:#?}");
        assert!(drift[0].contains("microsoft-standard-WSL2"), "{drift:#?}");
    }

    #[test]
    fn the_stand_ins_lspci_shape_matches_its_own_grammar() {
        let host = SimulatedHost::instinct_mi300x(8);
        assert_eq!(lspci_drift(&host.lspci()), Vec::<String>::new());
    }

    #[test]
    fn a_real_lspci_line_in_another_shape_is_drift() {
        // `lspci` without `-D` drops the domain; the product's address match
        // would then never line up with the KFD-derived one.
        let listing = "11:00.0 Processing accelerators [1200]: Advanced Micro Devices, Inc. \
                       [AMD/ATI] Aqua Vanjaram [Instinct MI300X] [1002:74a1]";
        assert_eq!(lspci_drift(listing).len(), 1);
        // A real line with a trailing revision is still the same shape.
        let ok = "0000:c5:00.0 Display controller [0380]: Advanced Micro Devices, Inc. \
                  [AMD/ATI] Strix Halo [Radeon Graphics] [1002:1586] (rev c1)";
        assert_eq!(lspci_drift(ok), Vec::<String>::new());
    }
}
